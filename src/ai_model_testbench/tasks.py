from typing import Protocol
import numpy as np
from .backends import TensorDict
from . import eon


class Task(Protocol):
    def preprocess(self, raw: np.ndarray) -> TensorDict: ...
    def postprocess(self, x: TensorDict, out: TensorDict) -> tuple: ...
    def evaluate(self, y: np.ndarray, result: tuple) -> dict: ...


class AnomalyDetectionTask:
    def __init__(self, meta: dict):
        self.meta = meta
        self.k = meta["training"]["kpi"]
        self.w = meta["training"]["window"]

    def load_dataset(self) -> tuple:
        return eon.split(eon.load())

    def validate_dataset(self, parts: tuple) -> None:
        eon.check_split(*parts)
        for key, value in eon.scaler(parts[0], self.k).items():
            if value != self.meta[key]:
                raise ValueError("scaler mismatch")
        if not np.isfinite(self.meta["threshold"]) or self.meta["threshold"] <= 0:
            raise ValueError("invalid threshold")

    def generate_test_inputs(self, parts: tuple) -> tuple:
        self.validate_dataset(parts)
        test = parts[2]
        return (
            test[self.k].to_numpy(copy=True),
            (test["Anomaly_" + self.k].to_numpy()[self.w - 1 :] != 0).astype(int),
            test.Timestamp.to_numpy()[self.w - 1 :],
        )

    def preprocess(self, raw: np.ndarray) -> TensorDict:
        return {"kpi": eon.windows(raw, self.meta)}

    def postprocess(self, x: TensorDict, out: TensorDict) -> tuple:
        score = eon.scores(x["kpi"], out["reconstruction"])
        return score, score > self.meta["threshold"]

    def evaluate(self, y: np.ndarray, result: tuple) -> dict:
        return eon.metrics(y, result[0], self.meta["threshold"])
