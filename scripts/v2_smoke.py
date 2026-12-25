"""Build one local plan, check one image and collect placement evidence separately."""

from pathlib import Path
from collections import Counter
from time import perf_counter
from uuid import uuid4
import torch
import cv2
import yaml
from ai_model_testbench.compare import compare
from ai_model_testbench.io_utils import dump, read
from testbench_vision.runtime import Target, runner
from testbench_vision.detection import ObjectDetectionTask
from testbench_vision.artifacts import VisionRegistry


def main() -> None:
    out = Path("reports/v2") / ("smoke-" + uuid4().hex)
    out.mkdir(parents=True)
    print(out, flush=True)
    cfg = yaml.safe_load(Path("configs/yolox.yaml").read_text())
    reg = VisionRegistry(cfg)
    task = ObjectDetectionTask(cfg)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    x = task.preprocess(task.images[139])
    results = {}
    ref = None
    for t in [
        Target("torch", "cpu"),
        Target("ort", "cpu"),
        Target("torch"),
        Target("ort"),
        Target("trt"),
    ]:
        print(t, flush=True)
        with runner(reg, t) as s:
            y = s.infer(x)
            if ref is None:
                ref = y
            s.warmup(x, 5)
            start = perf_counter()
            for _ in range(20):
                s.infer(x)
            row = compare(ref, y, cfg["policy"]) | dict(mean_ms=(perf_counter() - start) * 50)
            print(row, flush=True)
            results[str(t)] = row
            dump(out / "smoke.json", results)
    with runner(reg, Target("ort"), profile=out) as s:
        s.infer(x)
    events = read(next(out.glob("ort*.json")))
    counts = Counter(e["args"]["provider"] for e in events if e.get("args", {}).get("provider"))
    print(counts)
    if set(counts) != {"CUDAExecutionProvider"}:
        raise RuntimeError(counts)
    if not all(r["allclose"] for r in results.values()):
        raise ValueError(results)


if __name__ == "__main__":
    main()
