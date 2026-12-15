"""Controlled perturbations. Detector never receives fault labels."""

from dataclasses import dataclass
from pathlib import Path
import shutil
import time
import traceback
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np
import torch
import yaml
from . import eon, quality
from .diagnostics import classify, capture
from .backends import backend
from .compare import compare
from .config import load_config
from .io_utils import dump, digest
from .registry import Registry
from .tasks import AnomalyDetectionTask

CASES = {
    "F01": ("missing KPI column", "schema"),
    "F02": ("insert NaN", "finite"),
    "F03": ("swap timestamps", "order"),
    "F04": ("duplicate record", "duplicate"),
    "F05": ("offset mean", "scaler"),
    "F06": ("overlap fit/cal", "split"),
    "F07": ("truncate local weights", "integrity"),
    "F08": ("wrong layer size", "structure"),
    "F09": ("float64 ORT input", "dtype"),
    "F10": ("short window", "shape"),
    "F11": ("offset ORT output", "parity"),
    "F12": ("zero threshold", "threshold"),
    "F13": ("delay ORT by 10 ms", "latency"),
    "F14": ("hide provider", "provider"),
    "F15": ("missing baseline", "baseline"),
    "F16": ("broken YAML", "config"),
    "F17": ("raise on execution", "inference"),
    "F18": ("file as parent", "report"),
}
CONTROLS = {"C01": 1, "C02": 8, "C03": 32}


@dataclass
class Scenario:
    cfg: dict
    reg: Registry
    meta: dict
    parts: tuple
    frame: object
    folder: Path
    batch: int
    mode: str
    baseline: Path
    destination: Path
    stage: str = "prepare"
    inputs: dict | None = None


def inject(case: str, cfg: dict, folder: Path) -> Scenario:
    if case not in CASES and case not in CONTROLS:
        raise ValueError(case)
    folder.mkdir(exist_ok=True, parents=True)
    source = Registry(cfg)
    reg = Registry(cfg, folder / "models")
    shutil.copytree(source.root, reg.root)
    meta = reg.metadata()
    k = meta["training"]["kpi"]
    frame = eon.load()
    if case == "F01":
        frame = frame.drop(columns=k)
    elif case == "F02":
        frame.loc[6000, k] = np.nan
    elif case == "F03":
        frame.loc[[6000, 6001], "Timestamp"] = frame.loc[[6001, 6000], "Timestamp"].to_numpy()
    elif case == "F04":
        frame.loc[6001] = frame.loc[6000]
    elif case == "F05":
        meta["mean"] += meta["std"] * 0.05
    elif case == "F07":
        reg.path("torch").write_bytes(b"truncated")
    elif case == "F08":
        path = reg.path("torch")
        state = torch.load(path, weights_only=True, map_location="cpu")
        state["encoder.0.weight"] = state["encoder.0.weight"][:1]
        torch.save(state, path)
        reg.record(meta, "torch", path)
    elif case == "F12":
        meta["threshold"] = 0.0
    fit, cal, test = eon.split(frame)
    if case == "F06":
        cal = frame.iloc[1900:2688]
    config = folder / "case.yaml"
    config.write_text("task: [" if case == "F16" else yaml.safe_dump(cfg), encoding="utf8")
    destination = folder / "output" / "metrics.json"
    if case == "F18":
        destination.parent.touch()
    modes = {
        "F09": "cast",
        "F10": "slice",
        "F11": "offset",
        "F13": "sleep",
        "F14": "unavailable",
        "F17": "raise",
    }
    return Scenario(
        cfg,
        reg,
        meta,
        (fit, cal, test),
        frame,
        folder,
        CONTROLS.get(case, 1),
        modes.get(case, "clean"),
        folder / "absent.json" if case == "F15" else Path(cfg["baseline"]),
        destination,
    )


def exercise(s: Scenario, full: bool) -> dict:
    s.stage = "config"
    cfg = load_config(s.folder / "case.yaml")
    task = AnomalyDetectionTask(s.meta)
    s.stage = "data"
    if full:
        eon.validate(s.frame)
        task.validate_dataset(s.parts)
    test = s.parts[-1]
    raw = test[task.k].to_numpy()
    y = (test["Anomaly_" + task.k].to_numpy()[task.w - 1 :] != 0).astype(int)
    s.stage = "preprocess"
    x = task.preprocess(raw)
    if s.mode == "cast":
        x["kpi"] = x["kpi"].astype("float64")
    elif s.mode == "slice":
        x["kpi"] = x["kpi"][:, :, :-1]
    s.inputs = x
    with ExitStack() as stack:
        s.stage = "checkpoint"
        ref = stack.enter_context(backend("torch", s.reg))
        s.stage = "provider"
        if s.mode == "unavailable":
            stack.enter_context(patch("onnxruntime.get_available_providers", return_value=[]))
        candidate = stack.enter_context(backend("ort", s.reg))
        original = candidate.run

        def mutated(feed):
            if s.mode == "sleep":
                time.sleep(0.01)
            if s.mode == "raise":
                raise RuntimeError("execution aborted")
            outputs = original(feed)
            if s.mode == "offset":
                outputs["reconstruction"] += 0.01
            return outputs

        stack.enter_context(patch.object(candidate, "run", side_effect=mutated))
        s.stage = "inference"
        probe = {k: v[: s.batch] for k, v in x.items()}
        candidate.infer(probe)
        out = candidate.infer(x)
        result = task.evaluate(y, task.postprocess(x, out))
        if full:
            s.stage = "parity"
            other = ref.infer(x)
            a, b = [task.postprocess(x, v)[1] for v in (other, out)]
            quality.parity(
                compare(other, out, cfg["policy"]) | dict(agreement=float(np.mean(a == b))),
                cfg["policy"],
            )
        s.stage = "accuracy"
        quality.accuracy(result, cfg["policy"])
        if full:
            s.stage = "baseline"
            base = quality.baseline(s.baseline)["results"]["ort"]
            s.stage = "latency"
            times = []
            one = {k: v[:1] for k, v in x.items()}
            for _ in range(12):
                start = time.perf_counter_ns()
                candidate.infer(one)
                times.append((time.perf_counter_ns() - start) / 1e6)
            result["median_ms"] = float(np.median(times))
            quality.limit(
                "latency",
                result["median_ms"],
                max(1.0, base["p95_ms"] * (1 + cfg["policy"]["max_p95_growth"])),
            )
            s.stage = "report"
            dump(s.destination, result)
        return result


def trial(case: str, cfg: dict, folder: Path, full: bool, bundle: Path | None = None) -> dict:
    start = time.perf_counter()
    s = inject(case, cfg, folder)
    result = dict(
        case=case,
        injected=case in CASES,
        mode="full" if full else "basic",
        expected=CASES.get(case, ("control", "clean"))[1],
        definition=CASES.get(case, ("control", "clean"))[0],
        detected=False,
        stage=None,
        error=None,
        trace=None,
        config_hash=digest((folder / "case.yaml").read_bytes()),
    )
    try:
        result["metrics"] = exercise(s, full)
    except Exception as exc:
        result.update(
            detected=True,
            stage=s.stage,
            error=str(exc),
            exception=type(exc).__name__,
            trace=traceback.format_exc(),
        )
    analyze = time.perf_counter_ns()
    label = classify(result["stage"], result["error"])
    result["analysis_ms"] = (time.perf_counter_ns() - analyze) / 1e6
    result.update(
        classification=label,
        located=label == result["expected"],
        missed=bool(result["injected"] and not result["detected"]),
        command=f"python scripts/reproduce_failure.py --case {case}",
    )
    if bundle and result["detected"]:
        result["input_sha"] = capture(s, bundle)
        dump(bundle / "failure.json", result | dict(config=cfg, manifest=Registry(cfg).metadata()))
    result["seconds"] = time.perf_counter() - start
    return result
