"""Build candidates on the training partition. Never uses evaluation tensors."""

import argparse
from pathlib import Path
from time import perf_counter
from collections import Counter
import onnx
import torch
import yaml
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from ai_model_testbench.io_utils import digest, dump
from testbench_vision.runtime import CACHE, engine_file
from testbench_vision.dataset import SPLIT, splits, image
from testbench_vision.artifacts import VisionRegistry
from testbench_vision.detection import ObjectDetectionTask


class Calibration(CalibrationDataReader):
    def __init__(self):
        self.rows = splits()["train2017"]
        self.set_range(0, len(self))

    def __len__(self) -> int:
        return len(self.rows)

    def set_range(self, start_index: int, end_index: int) -> None:
        self.items = iter(self.rows[start_index:end_index])

    def get_next(self) -> dict | None:
        row = next(self.items, None)
        return None if row is None else ObjectDetectionTask.preprocess(image(row))


def quantize(reg: VisionRegistry, mode: str) -> Path:
    model = reg.path("ort")
    path = CACHE / f"{mode}.onnx"
    if path.exists():
        return path
    selected = None
    if mode == "neck":
        selected = [
            node.name
            for node in onnx.load(model).graph.node
            if node.op_type == "Conv"
            and node.name.startswith("/backbone/")
            and not node.name.startswith("/backbone/backbone/")
            and "/dconv/" not in node.name
        ]
        if not selected:
            raise ValueError("no eligible neck layers")
    reader = Calibration()
    start = perf_counter()
    quantize_static(
        model,
        path,
        reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=["Conv"],
        nodes_to_quantize=selected,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method={
            "neck": CalibrationMethod.MinMax,
            "minmax": CalibrationMethod.MinMax,
            "entropy": CalibrationMethod.Entropy,
        }[mode],
        calibration_providers=["CPUExecutionProvider"],
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "QuantizeBias": False,
            "CalibStridedMinMax": 4,
            "OpTypesToExcludeOutputQuantization": ["Conv"],
        },
    )
    onnx.checker.check_model(str(path), full_check=True)
    graph = onnx.load(path).graph
    ops = Counter(n.op_type for n in graph.node)
    if not ops["QuantizeLinear"] or not ops["DequantizeLinear"]:
        raise RuntimeError("no QDQ")
    dump(
        path.with_suffix(".json"),
        dict(
            method=mode,
            selected=selected,
            calibration=len(reader),
            seconds=perf_counter() - start,
            source=digest(model.read_bytes()),
            split=digest(SPLIT.read_bytes()),
            ops=ops,
            sha256=digest(path.read_bytes()),
            bytes=path.stat().st_size,
        ),
    )
    return path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fp32", "fp16", "minmax", "entropy", "neck", "export"])
    mode = p.parse_args().mode
    reg = VisionRegistry(yaml.safe_load(Path("configs/yolox.yaml").read_text()))
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    if mode == "export":
        path = CACHE / "export.onnx"
        if path.exists():
            raise FileExistsError(path)
        torch.onnx.export(
            reg.model(),
            torch.zeros(1, 3, 416, 416),
            str(path),
            input_names=["images"],
            output_names=["predictions"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(path), full_check=True)
        print(digest(path.read_bytes()), reg.metadata()["onnx"])
        if path.read_bytes() != reg.path("ort").read_bytes():
            raise ValueError("export differs from verified V1 graph")
        return
    qdq = quantize(reg, mode) if mode in ("minmax", "entropy", "neck") else None
    print(engine_file(reg, "int8" if qdq else mode, qdq))


if __name__ == "__main__":
    main()
