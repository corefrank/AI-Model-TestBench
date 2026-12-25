"""Probe first comparable Conv divergences, using only training images."""

from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from ai_model_testbench.io_utils import dump
from testbench_vision.evidence import begin
from testbench_vision.dataset import splits, image
from testbench_vision.detection import ObjectDetectionTask
from testbench_vision.runtime import CACHE


def instrument(model: Path, names: list[str]) -> ort.InferenceSession:
    graph = onnx.load(model)
    for name in names:
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None)
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(graph.SerializeToString(), opts, providers=["CPUExecutionProvider"])


def main() -> None:
    out, reg, _ = begin("activations")
    source = reg.path("ort")
    names = [n.output[0] for n in onnx.load(source).graph.node if n.op_type == "Conv"]
    base = instrument(source, names)
    for method in ("minmax", "entropy", "neck"):
        path = CACHE / f"{method}.onnx"
        if not path.exists():
            continue
        q = instrument(path, names)
        scales = {
            t.name: float(onnx.numpy_helper.to_array(t))
            for t in onnx.load(path).graph.initializer
            if not t.dims and t.name.endswith("_scale")
        }
        rows = []
        for row in splits()["train2017"][:8]:
            x = ObjectDetectionTask.preprocess(image(row))
            a, b = base.run(None, x), q.run(None, x)
            errors = []
            for u, v in zip(a, b, strict=True):
                rel = float(np.sqrt(np.sum(np.square(u - v)) / max(np.sum(np.square(u)), 1e-10)))
                errors.append(rel)
            rows.append(dict(id=row["id"], relative_l2=errors))
        avg = np.mean([r["relative_l2"] for r in rows], axis=0)
        labels = ["predictions", *names]
        dump(
            out / f"{method}.json",
            dict(rows=rows, activation_scale=scales, means=dict(zip(labels, avg.tolist()))),
        )
        print(
            method,
            list(zip(labels, avg))[:6],
            next(((k, v) for k, v in zip(names, avg[1:]) if v > 0.1), None),
            flush=True,
        )


if __name__ == "__main__":
    main()
