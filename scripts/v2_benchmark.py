"""EXP11–14, 16–21. Each round has its own session or native process."""

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns as clock
import cv2
import numpy as np
import psutil
import torch
from ai_model_testbench.io_utils import dump, read
from testbench_vision.artifacts import VisionRegistry
from testbench_vision.detection import ObjectDetectionTask
from testbench_vision.runtime import engine_file
from testbench_vision.validation import candidate, targets
from testbench_vision.evidence import FIXED, begin, native, summary, sample, listing


def resident(session, frame: dict, n: int, warm: int) -> dict:
    """Explicitly separate device-only work from application timings."""
    expected = session.infer(frame)["predictions"]
    session.x.copy_(torch.from_numpy(frame["images"]))
    session.stream.synchronize()
    rows = []
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for i in range(n + warm):
        t = clock()
        a.record()
        result = session.enqueue()
        b.record()
        b.synchronize()
        end = clock()
        if i >= warm:
            rows.append([a.elapsed_time(b), (end - t) / 1e6])
    np.testing.assert_allclose(result.cpu().numpy(), expected, rtol=0.001, atol=0.001)
    # A GPU consumer reads objectness without copying predictions back.
    score = result[:, :, 4].amax().item()
    if score != float(expected[:, :, 4].max()):
        raise RuntimeError("resident reduction mismatch")
    return dict(
        raw_gpu_wall_ms=rows,
        gpu=summary([r[0] for r in rows]),
        wall=summary([r[1] for r in rows]),
        max_objectness=score,
    )


def python_round(
    out: Path, reg: VisionRegistry, task: ObjectDetectionTask, name: str, cfg: dict
) -> None:
    p = psutil.Process()
    image = task.images[139]
    data = task.preprocess(image)
    backend_name = "fp32" if name == "default-stream" else name
    t = targets()[backend_name]
    gpu = t.device == "cuda"
    n, w = cfg["iterations"], cfg["warmup"]
    path = out / f"{name}.json"
    info = dict(
        language="python",
        target=asdict(t),
        warmup=w,
        image=139,
        n=n,
        h2d_bytes=data["images"].nbytes if gpu else 0,
        d2h_bytes=3549 * 85 * 4 if gpu else 0,
        rows=[],
        memory=[],
    )

    def record() -> None:
        info["memory"].append(
            sample(p)
            | dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved())
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    record()
    # TRT warns that the legacy default stream inserts extra synchronizations.
    explicit = t.backend == "trt" and name != "default-stream"
    stream = torch.cuda.Stream() if explicit else torch.cuda.current_stream()
    info["stream"] = "explicit" if explicit else "default" if gpu else None
    try:
        before = clock()
        with torch.cuda.stream(stream), candidate(reg, backend_name) as s:
            loaded = clock()
            info.update(
                load_ms=(loaded - before) / 1e6,
                deserialize_ms=getattr(s, "deserialize_ms", None),
                provider=s.provider,
            )
            if t.backend == "trt":
                info["engine"] = read(s.path.with_suffix(".json"))
            start = clock()
            task.postprocess(data, s.infer(data))
            cold = clock()
            info["cold_ms"] = (cold - start) / 1e6
            s.warmup(data, w)
            info["warm_ms"] = (clock() - cold) / 1e6
            record()
            begin_wall = clock()
            for i in range(n):
                a = clock()
                x = task.preprocess(image)
                b = clock()
                y = s.run(x)
                c = clock()
                task.postprocess(x, y)
                d = clock()
                info["rows"].append([(b - a) / 1e6, (c - b) / 1e6, (d - c) / 1e6, (d - a) / 1e6])
                if i % 25 == 24:
                    record()
            info["fps"] = 1e9 * n / (clock() - begin_wall)
            info["times"] = {
                k: summary(v) for k, v in zip(["pre", "host", "post", "total"], zip(*info["rows"]))
            }
            info.update(
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            if t.backend == "trt" or t.binding == "reuse":
                info["resident"] = resident(s, data, n, w)
            print(name, info["times"]["total"]["p95"], info["fps"], flush=True)
    finally:
        dump(path, info)


def compare_runs(base: Path, out: Path) -> None:
    a, b = read(base / "run.json"), read(out / "run.json")
    for k in (
        "model",
        "device",
        "cpu",
        "config",
        "torch",
        "trt",
        "cuda",
        "driver",
        "ort",
        "vision",
        "opencv",
    ):
        if a[k] != b[k]:
            raise ValueError(f"incompatible {k}")

    def p95(root: Path, i: int, name: str) -> float:
        r = root / str(i)
        return read(r / (f"{name}.json" if not name.startswith("cpp-") else f"{name}/result.json"))[
            "times"
        ]["total"]["p95"]

    cfg = a["config"]
    rows = {}
    for key in [
        *targets(),
        "default-stream",
        "cpp-pinned",
        "cpp-sync",
        "cpp-pageable",
        "cpp-allocate",
    ]:
        ratios = [p95(out, i, key) / p95(base, i, key) - 1 for i in range(cfg["repeats"])]
        budget = cfg["max_p95_growth"]
        rows[key] = dict(
            growth=ratios,
            median=float(np.median(ratios)),
            state="FAIL"
            if np.median(ratios) > budget
            else ("INCONCLUSIVE" if max(ratios) > budget else "PASS"),
        )
    dump(out / "gate.json", dict(baseline=str(base), rows=rows))
    if any(v["state"] == "FAIL" for v in rows.values()):
        raise RuntimeError("P95 gate failed")


def benchmark(base: Path | None) -> None:
    out, reg, cfg = begin("bench")
    task = ObjectDetectionTask(reg.cfg)
    plan, _ = engine_file(reg, "fp32")
    names = (
        list(targets())
        + ["default-stream"]
        + ["cpp-" + m for m in ("pinned", "sync", "pageable", "allocate")]
    )
    for i in range(cfg["repeats"]):
        folder = out / str(i)
        folder.mkdir()
        for name in names if i % 2 == 0 else reversed(names):
            if name.startswith("cpp-"):
                native(folder / name, plan, FIXED, cfg["iterations"], cfg["warmup"], name[4:])
            else:
                python_round(folder, reg, task, name, cfg)
    if base:
        compare_runs(base, out)


def pipeline() -> None:
    out, reg, cfg = begin("pipeline")
    plan, _ = engine_file(reg, "fp32")
    images = listing(out)
    warm = cfg["warmup"]
    # Serial and workers do exactly the same reads, resize, inference and decode.
    for i in range(3):
        for workers in [0, 1, 2] if i % 2 == 0 else [2, 1, 0]:
            native(out / f"offline-{workers}-{i}", plan, images, 400, warm, workers=workers)
    for fps in (15, 30, 60):
        native(out / f"pace-{fps}", plan, images, 120, warm, workers=1, policy="reject", fps=fps)
    for cap in (1, 4, 12):
        for policy in ("block", "reject"):
            native(
                out / f"stress-{cap}-{policy}",
                plan,
                images,
                180,
                warm,
                workers=1,
                capacity=cap,
                policy=policy,
                fps=100,
                delay=15,
            )
    # Reproducible local video to exercise the decoder, no camera claim.
    video = out / "replay.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("MJPG unavailable")
    try:
        for path in images.read_text().splitlines() * 6:
            writer.write(cv2.resize(cv2.imread(path), (640, 480)))
    finally:
        writer.release()
    native(
        out / "video", plan, "video:" + str(video), 120, warm, workers=1, policy="reject", fps=30
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["bench", "pipeline"])
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    if args.stage == "bench":
        benchmark(args.baseline)
    else:
        pipeline()
