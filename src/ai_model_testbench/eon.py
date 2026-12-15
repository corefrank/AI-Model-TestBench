"""Chronological split and pointwise metrics for Ericsson synthetic KPIs."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
from ai_model_testbench.io_utils import DATA, SHA, verify


def validate(df: pd.DataFrame) -> None:
    expected = ["Timestamp", *[s for k in "ABCDEFGHIJ" for s in (k, f"Anomaly_{k}")]]
    if list(df) != expected:
        raise ValueError("schema mismatch")
    t = df.Timestamp
    if not pd.api.types.is_datetime64_any_dtype(t) or t.isna().any():
        raise ValueError("timestamp type")
    if t.duplicated().any():
        raise ValueError("duplicate timestamp")
    if not t.equals(pd.Series(pd.date_range("2023-02-01", periods=8544, freq="15min"))):
        raise ValueError("timestamp grid or order")
    if not all(pd.api.types.is_numeric_dtype(d) for d in df.dtypes.iloc[1:]):
        raise ValueError("non-numeric column")
    if not np.isfinite(df.iloc[:, 1:].to_numpy()).all():
        raise ValueError("nonfinite data")
    if (df.A < 0).any():
        raise ValueError("KPI A outside nonnegative policy")
    labels = df.iloc[:, 2::2]
    if not labels.isin([-1, 0, 1]).all().all() or labels.iloc[:2688].any().any():
        raise ValueError("label range or training contamination")


def load() -> pd.DataFrame:
    verify(DATA, SHA)
    frame = pd.read_csv(DATA, parse_dates=["Timestamp"])
    validate(frame)
    return frame


def split(df: pd.DataFrame) -> tuple:
    parts = (df.iloc[:2016], df.iloc[2016:2688], df.iloc[5664:])
    check_split(*parts)
    return parts


def check_split(fit: pd.DataFrame, cal: pd.DataFrame, test: pd.DataFrame) -> None:
    if not (
        fit.Timestamp.max()
        < cal.Timestamp.min()
        <= cal.Timestamp.max()
        < pd.Timestamp("2023-03-01")
        and test.Timestamp.min() >= pd.Timestamp("2023-04-01")
    ):
        raise ValueError("split leakage")


def scaler(fit: pd.DataFrame, k: str) -> dict:
    return dict(mean=float(fit[k].mean()), std=float(fit[k].std(ddof=0)))


def windows(series: np.ndarray, meta: dict) -> np.ndarray:
    w = meta["training"]["window"]
    if series.ndim != 1 or len(series) < w or not np.isfinite(series).all():
        raise ValueError("invalid series")
    a = ((series - meta["mean"]) / meta["std"]).astype("float32")
    return np.lib.stride_tricks.sliding_window_view(a, w)[:, None, :].copy()


def scores(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    return np.square(x[:, 0, -1] - out[:, 0, -1])


def metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    p = score > threshold
    return dict(
        n=len(y),
        positives=int(y.sum()),
        precision=float(precision_score(y, p, zero_division=0)),
        recall=float(recall_score(y, p, zero_division=0)),
        f1=float(f1_score(y, p, zero_division=0)),
        ap=float(average_precision_score(y, score)),
        fpr=float(p[y == 0].mean()),
    )
