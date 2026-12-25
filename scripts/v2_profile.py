"""Collect graph and timeline evidence outside all benchmark rounds."""

from pathlib import Path
from collections import Counter
import subprocess
import sqlite3
import shutil
import sys
import psutil
import onnx
import torch
from ai_model_testbench.io_utils import read, dump
from testbench_vision.runtime import engine_file, CACHE
from testbench_vision.validation import candidate
from testbench_vision.evidence import begin, FIXED, EXE
from testbench_vision.detection import ObjectDetectionTask


def graph(path: Path) -> dict:
    model = onnx.load(path)
    nodes = model.graph.node
    return dict(
        nodes=len(nodes),
        ops=Counter(n.op_type for n in nodes),
        size=path.stat().st_size,
        io=[
            dict(name=v.name, shape=[s.dim_value for s in v.type.tensor_type.shape.dim])
            for v in [*model.graph.input, *model.graph.output]
        ],
    )


def timeline(path: Path) -> dict:
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        kernels = db.execute(
            "SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ).fetchall()
        copies = db.execute(
            "SELECT start,end,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start"
        ).fetchall()
        calls_per_thread = db.execute(
            "SELECT a.globalTid, count(*), sum(a.end-a.start)/1e6 "
            "FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s on a.nameId=s.id "
            "WHERE s.value LIKE 'cudaLaunchKernel%' GROUP BY 1"
        ).fetchall()
        api = db.execute(
            "SELECT s.value,count(*),sum(a.end-a.start)/1e6 FROM CUPTI_ACTIVITY_KIND_RUNTIME a JOIN StringIds s on a.nameId=s.id GROUP BY a.nameId ORDER BY 3 DESC LIMIT 15"
        ).fetchall()
    # The sweep counts union lengths, even when multiple kernels overlap a copy.
    events = []
    for kind, spans in enumerate([kernels, copies]):
        for start, end, _ in spans:
            events.extend([(start, kind, 1), (end, kind, -1)])
    events.sort()
    if not kernels or not copies or not calls_per_thread:
        raise ValueError("incomplete Nsight CUDA trace")
    prev = events[0][0]
    active = [0, 0]
    totals = Counter()
    for ts, k, delta in events:
        dt = (ts - prev) / 1e6
        if not any(active):
            totals["gap_ms"] += dt
        if all(active):
            totals["copy_compute_overlap_ms"] += dt
        if active[0] > 1:
            totals["concurrent_kernel_ms"] += dt
        if active[0]:
            totals["kernel_union_ms"] += dt
        if active[1]:
            totals["copy_union_ms"] += dt
        active[k] += delta
        prev = ts
    return dict(
        window_ms=(prev - events[0][0]) / 1e6,
        kernels=len(kernels),
        copies=len(copies),
        streams=sorted({k[2] for k in kernels}),
        launch_by_thread=calls_per_thread,
        api=api,
        **totals,
    )


def execute(out: Path, label: str, argv: list, timeout: float = 90) -> int:
    """Bound the profiler and its own descendants. A timeout always fails the run."""
    record = out / f"{label}-cmd.json"
    meta = dict(command=list(map(str, argv)), timeout=timeout, code=None)
    dump(record, meta)
    with (out / (label + ".log")).open("x") as log:
        with subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT) as child:
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                code = 124
                meta["timed_out"] = True
                # Windows does not automatically reap the instrumented executable.
                try:
                    descendants = psutil.Process(child.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    descendants = []
                for proc in reversed(descendants):
                    try:
                        proc.kill()
                    except psutil.NoSuchProcess:
                        pass
                child.kill()
                child.wait(timeout=10)
                _, live = psutil.wait_procs(descendants, timeout=5)
                meta["still_alive"] = [p.pid for p in live]
    dump(record, meta | {"code": code})
    print(label, code, flush=True)
    return code


def main() -> None:
    out, reg, _ = begin("profile")
    task = ObjectDetectionTask(reg.cfg)
    x = task.preprocess(task.images[139])
    with candidate(reg, "ort", out) as s:
        s.warmup(x, 10)
    events = read(next(out.glob("ort*.json")))
    nodes = [r for r in events if r.get("args", {}).get("provider")]
    providers = Counter(r["args"]["provider"] for r in nodes)
    ops = Counter()
    for r in nodes:
        ops[r["args"]["op_name"]] += r["dur"]
    data = dict(
        providers=providers,
        ort_trace_us=ops,
        source=graph(reg.path("ort")),
        optimized=graph(out / "optimized.onnx"),
    )
    for k in ("minmax", "neck", "entropy"):
        data[k] = graph(CACHE / f"{k}.onnx")
    dump(out / "graph.json", data)
    if set(providers) != {"CUDAExecutionProvider"}:
        raise RuntimeError(providers)
    with candidate(reg, "torch") as s:
        s.warmup(x, 8)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            for _ in range(5):
                s.infer(x)
        prof.export_chrome_trace(str(out / "torch.json"))
        (out / "torch.txt").write_text(
            prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), encoding="utf8"
        )
    plan, _ = engine_file(reg, "fp32")
    manifest = read(plan.with_suffix(".json"))

    failed = execute(
        out,
        "trtexec",
        [
            "trtexec",
            f"--loadEngine={plan}",
            "--warmUp=500",
            "--duration=2",
            "--iterations=200",
            "--separateProfileRun",
            f"--exportProfile={out}/layers.json",
            f"--exportTimes={out}/times.json",
            "--dumpProfile",
        ],
    )
    nsys = shutil.which("nsys")
    if not nsys and sys.platform == "win32":
        nsys = str(
            next(
                Path("C:/Program Files/NVIDIA Corporation").glob(
                    "Nsight Systems */target-windows-x64/nsys.exe"
                )
            )
        )
    for mode, threads in (("pinned", 0), ("pageable", 0), ("sync", 0), ("pinned", 2)):
        name = f"trace{threads}" if mode == "pinned" else mode
        code = execute(
            out,
            name,
            [
                nsys or "nsys",
                "profile",
                "--sample=none",
                "--cpuctxsw=none",
                "--trace=cuda",
                "--cuda-flush-interval=100",
                "--export=sqlite",
                "-o",
                str(out / name),
                EXE,
                plan,
                manifest["sha256"],
                FIXED,
                out / name,
                "60",
                "10",
                mode,
                str(threads),
                "2",
                "block",
                "0",
                "0",
            ],
        )
        failed = failed or code
        if not code:
            try:
                if "TargetProfilingFailed" in (out / (name + ".log")).read_text(errors="replace"):
                    raise ValueError("Nsight importer reported TargetProfilingFailed")
                stats = timeline(out / (name + ".sqlite"))
            except (sqlite3.Error, ValueError) as e:
                dump(out / (name + "-error.json"), {"error": str(e)})
                failed = 1
            else:
                dump(out / (name + "-stats.json"), stats)
    if failed:
        raise RuntimeError("profiler failed, see logs")


if __name__ == "__main__":
    main()
