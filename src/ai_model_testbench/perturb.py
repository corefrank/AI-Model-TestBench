import numpy as np


def perturb(raw: np.ndarray, kind: str, level: float, meta: dict) -> np.ndarray:
    """Perturb before windowing. Missing samples use last known value or training mean."""
    rng = np.random.default_rng(meta["training"]["seed"])
    x = raw.copy()
    n = len(x)
    if kind == "missing":
        x[rng.choice(n, round(level * n), replace=False)] = np.nan
    elif kind == "block":
        i = int(rng.integers(0, n - int(level) + 1))
        x[i : i + int(level)] = np.nan
    elif kind == "noise":
        x += rng.normal(0, level * meta["std"], n)
    elif kind == "drift":
        x += level * meta["std"]
    elif kind == "extreme":
        x[rng.choice(n, round(n * 0.01), replace=False)] += level * meta["std"]
    elif kind == "length":
        return x[: int(n * level)]
    else:
        raise ValueError(kind)
    if np.isnan(x).any():
        valid = np.where(np.isnan(x), 0, np.arange(1, n + 1))
        x = np.r_[meta["mean"], x][np.maximum.accumulate(valid)]
    return x
