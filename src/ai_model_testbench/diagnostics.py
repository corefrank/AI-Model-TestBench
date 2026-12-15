from pathlib import Path
import time
import tempfile
import numpy as np
from .io_utils import read, digest
from .registry import Registry


def classify(stage: str | None, error: str | None) -> str:
    if not error:
        return "clean"
    rules = {
        "data": {
            "schema": "schema",
            "nonfinite": "finite",
            "duplicate": "duplicate",
            "timestamp": "order",
            "scaler": "scaler",
            "split": "split",
            "threshold": "threshold",
        },
        "checkpoint": {"SHA256": "integrity", "size mismatch": "structure"},
        "inference": {"dtype": "dtype", "shape": "shape", "rank": "shape"},
    }
    for pattern, label in rules.get(stage, {}).items():
        if pattern in error:
            return label
    return stage or "unknown"


def capture(s, folder: Path) -> str:
    if s.inputs is not None:
        values = s.inputs
    else:
        values = {
            "timestamps": s.frame.Timestamp.to_numpy(),
            "data": s.frame.iloc[:, 1:].to_numpy(),
            "fit": s.parts[0].index.to_numpy(),
            "cal": s.parts[1].index.to_numpy(),
        }
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(folder / "input.npz", **values)
    return digest((folder / "input.npz").read_bytes())


def replay(bundle: Path) -> dict:
    from .faults import trial

    start = time.perf_counter()
    event = read(bundle / "failure.json")
    cfg = event["config"]
    if Registry(cfg).metadata() != event["manifest"]:
        raise ValueError("changed manifest")
    if digest((bundle / "input.npz").read_bytes()) != event["input_sha"]:
        raise ValueError("changed failure input")
    with tempfile.TemporaryDirectory() as tmp:
        result = trial(event["case"], cfg, Path(tmp) / "work", True, Path(tmp) / "new")
    match = all(
        event.get(k) == result.get(k)
        for k in ("stage", "exception", "classification", "input_sha", "config_hash")
    )
    return dict(
        case=event["case"],
        reproduced=bool(match and result["detected"]),
        classification=result["classification"],
        seconds=time.perf_counter() - start,
        command=event["command"],
    )
