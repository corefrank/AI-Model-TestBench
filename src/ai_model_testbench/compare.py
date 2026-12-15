import numpy as np
from .backends import TensorDict


def compare(ref: TensorDict, candidate: TensorDict, policy: dict) -> dict:
    if ref.keys() != candidate.keys() or any(ref[k].shape != candidate[k].shape for k in ref):
        raise ValueError("incompatible outputs")
    a, b = [np.concatenate([out[k].ravel() for k in ref]) for out in (ref, candidate)]
    d = np.abs(a - b)
    return dict(
        max_abs=float(d.max()),
        mean_abs=float(d.mean()),
        max_relative=float((d / np.maximum(np.abs(a), policy["atol"])).max()),
        allclose=bool(np.allclose(b, a, rtol=policy["rtol"], atol=policy["atol"])),
    )
