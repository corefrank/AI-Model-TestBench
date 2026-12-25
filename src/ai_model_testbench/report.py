import os
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
import psutil
import torch
import onnxruntime as ort
from .io_utils import dump


def environment() -> dict:
    try:
        dirty = subprocess.check_output(
            ["git", "status", "--short"], text=True, stderr=subprocess.DEVNULL
        ).splitlines()
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        dirty = None
        commit = None
    cpu = platform.processor()
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as k:
            cpu = winreg.QueryValueEx(k, "ProcessorNameString")[0]
    return dict(
        os=platform.platform(),
        cpu=cpu,
        python=platform.python_version(),
        torch=str(torch.__version__),
        ort=ort.__version__,
        providers=ort.get_available_providers(),
        commit=commit,
        working_tree=dirty,
        device="cpu",
        precision="fp32",
        gpu_used=False,
    )


def write_report(
    path: Path, rows: list, counters: dict, env: dict, cfg: dict, elapsed: float
) -> None:
    statuses = Counter(row["status"] for row in rows)
    info = psutil.Process(os.getpid()).memory_info()
    dump(
        path,
        dict(
            summary={k: statuses[k] for k in ["PASS", "FAIL", "SKIP", "ERROR", "XFAIL", "XPASS"]},
            counters=counters,
            environment=env,
            configuration=cfg,
            elapsed_s=elapsed,
            peak_rss_mb=getattr(info, "peak_wset", info.rss) / 2**20,
            tests=rows,
        ),
    )
