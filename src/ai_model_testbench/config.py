from pathlib import Path
import math
import yaml

SUITES = {"smoke", "accuracy", "parity", "performance", "regression", "robustness"}
POLICIES = {
    "min_f1",
    "min_recall",
    "max_f1_drop",
    "max_abs",
    "atol",
    "rtol",
    "min_agreement",
    "max_p95_growth",
    "max_rss_mb",
    "max_robust_drop",
}


def validate(c: dict) -> dict:
    if not isinstance(c, dict) or set(c) != {
        "task",
        "dataset",
        "model",
        "version",
        "device",
        "backends",
        "suites",
        "batch_sizes",
        "training",
        "perturbations",
        "policy",
        "benchmark",
        "baseline",
    }:
        raise ValueError("invalid configuration keys")
    if (c["task"], c["dataset"], c["model"], c["device"]) != (
        "anomaly",
        "EON1-Cell-U",
        "conv1d",
        "cpu",
    ):
        raise ValueError("unsupported task/dataset/model/device")
    for key, valid in (("backends", {"torch", "ort"}), ("suites", SUITES)):
        vals = c[key]
        if (
            not isinstance(vals, list)
            or not vals
            or len(set(vals)) != len(vals)
            or not set(vals) <= valid
        ):
            raise ValueError(f"invalid {key}")
    if "parity" in c["suites"] and len(c["backends"]) != 2:
        raise ValueError("parity requires torch and ort")
    p, t, b = c["policy"], c["training"], c["benchmark"]
    if (
        set(p) != POLICIES
        or any(not math.isfinite(v) or v < 0 for v in p.values())
        or not p["atol"]
    ):
        raise ValueError("invalid policy")
    if any(
        p[k] > 1
        for k in ("min_f1", "min_recall", "min_agreement", "max_f1_drop", "max_robust_drop")
    ):
        raise ValueError("rate outside [0,1]")
    if (
        not c["batch_sizes"]
        or not b["threads"]
        or any(
            type(v) is not int or v <= 0
            for v in [
                *c["batch_sizes"],
                *b["threads"],
                b["warmup"],
                b["iterations"],
                b["repeats"],
                t["epochs"],
                t["batch"],
            ]
        )
    ):
        raise ValueError("invalid count")
    if (
        t["kpi"] not in list("ABCDEFGHIJ")
        or not 0 < t["quantile"] < 1
        or not 0 < t["lr"] < 1
        or t["window"] % 4
        or not 12 <= t["window"] <= 336
        or not 0 <= t["seed"] < 2**32
        or max(c["batch_sizes"]) > 2881 - t["window"]
    ):
        raise ValueError("invalid training or batch")
    for name, levels in c["perturbations"].items():
        if name not in {"missing", "block", "noise", "drift", "extreme", "length"} or not levels:
            raise ValueError("invalid perturbation")
        for v in levels:
            if (
                not math.isfinite(v)
                or v < 0
                or (name == "missing" and v > 1)
                or (name == "length" and not 0 < v <= 1)
                or (name == "block" and (type(v) is not int or v > 2880))
            ):
                raise ValueError("invalid strength")
    return c


def load_config(path: Path) -> dict:
    return validate(yaml.safe_load(path.read_text(encoding="utf8")))
