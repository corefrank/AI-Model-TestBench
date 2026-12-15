import math
from pathlib import Path
from .io_utils import read


class GateError(AssertionError):
    pass


def limit(name: str, value: float, bound: float, minimum: bool = False) -> None:
    if (
        not math.isfinite(value)
        or not math.isfinite(bound)
        or (value < bound if minimum else value > bound)
    ):
        raise GateError(f"{name}: {value} outside {'min' if minimum else 'max'} {bound}")


def accuracy(result: dict, p: dict) -> None:
    for k in ("f1", "recall"):
        limit(k, result[k], p["min_" + k], True)


def parity(result: dict, p: dict) -> None:
    limit("max_abs", result["max_abs"], p["max_abs"])
    limit("agreement", result["agreement"], p["min_agreement"], True)
    if not result["allclose"]:
        raise GateError("tensor tolerance exceeded")


def baseline(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"required baseline {path}")
    return read(path)


def regression(cur: dict, old: dict, p: dict, performance: bool = True) -> dict:
    accuracy(cur, p)
    changes = {k: cur[k] - old[k] for k in ("f1", "robust_f1", "rss_mb", "p95_ms")}
    limit("F1 drop", -changes["f1"], p["max_f1_drop"])
    limit("robust F1 drop", -changes["robust_f1"], p["max_robust_drop"])
    limit("rss_mb", cur["rss_mb"], p["max_rss_mb"])
    limit("max_abs", cur["max_abs"], p["max_abs"])
    if performance:
        if old["p95_ms"] <= 0 or cur["p95_ms"] <= 0:
            raise GateError("invalid performance baseline or measurement")
        limit("p95_ms", cur["p95_ms"], old["p95_ms"] * (1 + p["max_p95_growth"]))
    return changes
