import csv
from pathlib import Path
import sys
import subprocess
from time import perf_counter
from datetime import datetime
from uuid import uuid4
import cv2
import numpy as np
import psutil
import pynvml as nv
import torch
import yaml
from ai_model_testbench.io_utils import dump, read, digest
from ai_model_testbench.report import environment
from ai_model_testbench.benchmark import stats
from .artifacts import VisionRegistry, DATA
from .runtime import engine_file, require_cuda

EXE = Path("build/v2/Release/vision.exe" if sys.platform == "win32" else "build/v2/vision")
FIXED = "image:data/coco20/000000000139.jpg"


def begin(stage: str) -> tuple[Path, VisionRegistry, dict]:
    import tensorrt

    out = Path("reports/v2") / (
        datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + stage + "-" + uuid4().hex[:6]
    )
    out.mkdir(parents=True)
    print(out, flush=True)
    cfg = read(Path("configs/v2.json"))
    reg = VisionRegistry(yaml.safe_load(Path("configs/yolox.yaml").read_text()))
    meta = environment()
    require_cuda()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    nv.nvmlInit()
    meta.update(
        command=sys.orig_argv,
        device=torch.cuda.get_device_name(),
        gpu_used=None,
        precision="per target",
        trt=tensorrt.__version__,
        driver=nv.nvmlSystemGetDriverVersion(),
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        opencv=cv2.__version__,
        model=reg.metadata(),
        config=cfg,
        vision=reg.cfg,
        split=digest(Path("configs/coco_v2.json").read_bytes()),
        dirty=subprocess.check_output(["git", "status", "--short"], text=True).splitlines(),
    )
    dump(out / "run.json", meta)
    (out / "requirements.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
    return out, reg, cfg


def sample(proc: psutil.Process) -> dict:
    h = nv.nvmlDeviceGetHandleByIndex(0)
    return dict(
        rss=proc.memory_info().rss / 2**20,
        cpu=proc.cpu_percent(),
        gpu=nv.nvmlDeviceGetUtilizationRates(h).gpu,
        device_mib=nv.nvmlDeviceGetMemoryInfo(h).used / 2**20,
        temp=nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU),
    )


def summary(x) -> dict:
    return stats(x) | dict(std=float(np.std(x)), min=float(np.min(x)), max=float(np.max(x)))


def listing(out: Path) -> Path:
    path = out / "images.txt"
    path.write_text(
        "".join(str(DATA / k) + "\n" for k in sorted(read(Path("configs/coco20.json"))))
    )
    return path


def native(
    out: Path,
    plan: Path,
    source: str | Path,
    n: int,
    warm: int,
    mode: str = "pinned",
    workers: int = 0,
    capacity: int = 2,
    policy: str = "block",
    fps: int = 0,
    delay: int = 0,
) -> dict:
    target = out / "csv"
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(plan.with_suffix(".json"))
    args = [
        str(v)
        for v in [
            EXE,
            plan,
            manifest["sha256"],
            source,
            target,
            n,
            warm,
            mode,
            workers,
            capacity,
            policy,
            fps,
            delay,
        ]
    ]
    dump(out / "command.json", dict(argv=args, engine=manifest, exe=digest(EXE.read_bytes())))
    start = perf_counter()
    with (
        (out / "stdout.txt").open("w") as log,
        (out / "stderr.txt").open("w") as err,
        (out / "memory.csv").open("w", newline="") as mem,
    ):
        with subprocess.Popen(args, stdout=log, stderr=err) as p:
            proc = psutil.Process(p.pid)
            writer = None
            try:
                while p.poll() is None:
                    try:
                        row = dict(seconds=perf_counter() - start, **sample(proc))
                    except psutil.NoSuchProcess:
                        break
                    if writer is None:
                        writer = csv.DictWriter(mem, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    mem.flush()
                    if row["seconds"] > max(120, n / max(1, fps or 5) * 2 + 30):
                        raise TimeoutError(args)
                    try:
                        p.wait(timeout=1 if n > 5000 else 0.1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if p.poll() is None:
                    p.kill()
                dump(out / "exit.json", dict(code=p.wait(), seconds=perf_counter() - start))
            if p.returncode:
                raise RuntimeError((out / "stderr.txt").read_text(errors="replace"))
    result = read(out / "stdout.txt")
    frames = np.genfromtxt(target / "frames.csv", delimiter=",", names=True, ndmin=1)
    q = np.genfromtxt(target / "queue.csv", delimiter=",", names=True, ndmin=1)
    if (
        len(q) != n
        or not np.array_equal(q["id"][q["dropped"] == 0], frames["id"])
        or len(frames) != result["frames"]
        or max(q["depth"]) > capacity
    ):
        raise RuntimeError("frame accounting")
    due = frames["total"] + q["lag_ms"][frames["id"].astype(int)]
    deadline = read(Path("configs/v2.json"))["deadline_ms"]
    memory = np.genfromtxt(out / "memory.csv", delimiter=",", names=True, ndmin=1)
    result.update(
        input_fps=1000 * n / result["wall_ms"],
        offered=fps,
        drop_rate=float(q["dropped"].mean()),
        dropped=int(q["dropped"].sum()),
        peak_depth=int(q["depth"].max()),
        miss_rate=float(np.mean(frames["total"] > deadline)),
        scheduled_miss=float(np.mean(due > deadline)),
        scheduled=summary(due),
        times={k: summary(frames[k]) for k in frames.dtype.names if k != "id"},
        memory={k: summary(memory[k]) for k in memory.dtype.names if k != "seconds"},
        allocations_per_kind=2
        * (max(workers, 1) if mode != "allocate" else n + warm * max(workers, 1)),
        h2d_bytes=3 * 416 * 416 * 4,
        d2h_bytes=3549 * 85 * 4,
    )
    dump(out / "result.json", result)
    print(out.name, result["frames"], result["fps"], result["times"]["total"]["p95"], flush=True)
    return result


def soak() -> None:
    out, reg, cfg = begin("soak")
    plan, _ = engine_file(reg, "fp32")
    native(
        out / "replay",
        plan,
        listing(out),
        27030,
        cfg["warmup"],
        workers=1,
        capacity=2,
        policy="reject",
        fps=30,
    )


if __name__ == "__main__":
    soak()
