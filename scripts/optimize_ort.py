"""EXP10. CPU graph settings and static QDQ. Never overwrite the reference."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from ai_model_testbench.backends import ONNXRuntimeBackend
from ai_model_testbench.benchmark import measure
from ai_model_testbench.compare import compare
from ai_model_testbench.config import load_config
from ai_model_testbench.io_utils import dump, read
from ai_model_testbench.registry import Registry
from ai_model_testbench.report import environment
from ai_model_testbench.tasks import AnomalyDetectionTask


class Calibration(CalibrationDataReader):
    def __init__(self, windows: np.ndarray):
        self.windows = windows
        self.rewind()

    def rewind(self):
        self.data = iter({"kpi": self.windows[i : i + 32]} for i in range(0, len(self.windows), 32))

    def get_next(self):
        return next(self.data, None)


class Variant(ONNXRuntimeBackend):
    def __init__(self, registry, threads, graph=True, profile=None):
        super().__init__(registry, threads)
        self.graph = graph
        self.profile = profile

    def options(self):
        opts = super().options()
        opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.graph
            else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        )
        if self.profile:
            opts.enable_profiling = True
            opts.profile_file_prefix = str(self.profile)
        return opts


def profile(reg: Registry, folder: Path, tag: str, x: dict) -> dict:
    with Variant(reg, 1, profile=folder / tag) as s:
        s.warmup(x, 25)
        path = Path(s.session.end_profiling())
    totals = Counter()
    for event in read(path):
        if event["cat"] == "Node":
            totals[event["args"]["op_name"]] += event["dur"]
    return dict(totals.most_common())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/runs") / datetime.now().strftime("ort-%Y%m%d-%H%M%S"),
    )
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False, parents=True)
    cfg = load_config(Path("configs/eon.yaml"))
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    parts = task.load_dataset()
    raw, y, _ = task.generate_test_inputs(parts)
    x = task.preprocess(raw)
    sample = task.preprocess(raw[: task.w])
    train = task.preprocess(parts[0][task.k].to_numpy())["kpi"]
    profiles = {"fp32": profile(reg, folder, "fp32", sample)}
    with Variant(reg, 1) as s:
        reference = s.infer(x)
    ref_pred = task.postprocess(x, reference)[1]
    with tempfile.TemporaryDirectory() as tmp:
        q = Registry(cfg, Path(tmp))
        q.root.mkdir(parents=True)
        path = q.root / "qdq.onnx"
        quantize_static(
            reg.path("ort"),
            path,
            Calibration(train),
            quant_format=QuantFormat.QDQ,
            op_types_to_quantize=["Conv", "Gemm"],
            per_channel=True,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
        )
        onnx.checker.check_model(str(path))
        q.record(reg.metadata(), "ort", path)
        profiles["qdq"] = profile(q, folder, "qdq", sample)
        if not any("QLinear" in k or "QGemm" in k for k in profiles["qdq"]):
            raise RuntimeError("no quantized operator observed")
        dump(
            folder / "metadata.json",
            dict(
                environment=environment(),
                config=cfg,
                fp32=reg.metadata(),
                qdq=q.metadata(),
                calibration_windows=len(train),
                profile_us=profiles,
            ),
        )
        results = []
        variants = [
            ("fp32-off", reg, 1, False),
            ("fp32", reg, 1, True),
            ("fp32-2t", reg, 2, True),
            ("qdq", q, 1, True),
        ]
        for i in range(cfg["benchmark"]["repeats"]):
            for label, model, threads, graph in variants[:: (-1 if i % 2 else 1)]:

                def make():
                    return Variant(model, threads, graph)

                r = measure(make, task, raw[: task.w], cfg["benchmark"])
                r["precision"] = "int8 QDQ Conv/Gemm + fp32" if model is q else "fp32"
                with make() as s:
                    out = s.infer(x)
                decision = task.postprocess(x, out)
                row = dict(
                    variant=label,
                    repeat=i,
                    bytes=model.path("ort").stat().st_size,
                    p95_ms=r["latency_ms"]["e2e"]["p95"],
                    throughput=r["throughput"],
                    rss_mb=r["rss_mb"],
                    agreement=float((ref_pred == decision[1]).mean()),
                    **task.evaluate(y, decision),
                    **compare(reference, out, cfg["policy"]),
                )
                dump(folder / f"{label}-{i}.json", dict(summary=row, measure=r))
                results.append(row)
        df = pd.DataFrame(results)
        df.to_csv(folder / "results.csv", index=False)
        print(profiles)
        print(df.groupby("variant").median().to_string())


if __name__ == "__main__":
    main()
