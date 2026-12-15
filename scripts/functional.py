"""B1 functional baseline."""

from pathlib import Path
import numpy as np
from ai_model_testbench.cli import config
from ai_model_testbench.registry import Registry
from ai_model_testbench.backends import backend
from ai_model_testbench.tasks import AnomalyDetectionTask
from ai_model_testbench.compare import compare
from ai_model_testbench.io_utils import dump


def main() -> None:
    cfg = config()
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    raw, y, ts = task.generate_test_inputs(task.load_dataset())
    x = task.preprocess(raw)
    outputs = {}
    results = {}
    for name in cfg["backends"]:
        with backend(name, reg) as runner:
            out = runner.infer(x)
            outputs[name] = out
            results[name] = task.evaluate(y, task.postprocess(x, out))
            results[name]["provider"] = runner.provider
    results["parity"] = compare(outputs["torch"], outputs["ort"], cfg["policy"])
    a, b = [task.postprocess(x, outputs[k])[1] for k in ("torch", "ort")]
    results.update(agreement=float(np.mean(a == b)), start=str(ts[0]), end=str(ts[-1]))
    print(results)
    dump(Path("reports/functional.json"), results)
    assert results["parity"]["allclose"]


if __name__ == "__main__":
    main()
