from pathlib import Path
import numpy as np
from .backends import backend
from .benchmark import measure
from .compare import compare
from .io_utils import dump, digest
from .perturb import perturb
from .quality import baseline, regression
from .registry import Registry
from .tasks import AnomalyDetectionTask


def performance(
    reg: Registry, task: AnomalyDetectionTask, raw: np.ndarray, name: str, threads: int, batch: int
) -> list:
    settings = reg.cfg["benchmark"]
    return [
        measure(lambda: backend(name, reg, threads), task, raw[: task.w + batch - 1], settings)
        for _ in range(settings["repeats"])
    ]


def snapshot(cfg: dict, name: str) -> tuple:
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    raw, y, _ = task.generate_test_inputs(task.load_dataset())

    def evaluate(session, series):
        x = task.preprocess(series)
        out = session.infer(x)
        return task.evaluate(y, task.postprocess(x, out)), out

    with backend(name, reg) as runner:
        result, outputs = evaluate(runner, raw)
        robust, _ = evaluate(runner, perturb(raw, "missing", 0.1, task.meta))
    runs = performance(reg, task, raw, name, 1, 1)
    result.update(
        robust_f1=robust["f1"],
        rss_mb=max(r["rss_mb"] for r in runs),
        p95_ms=float(np.median([r["latency_ms"]["e2e"]["p95"] for r in runs])),
    )
    return result, outputs, runs


def freeze(cfg: dict, path: Path) -> None:
    if path.exists():
        raise FileExistsError("choose a new baseline path")
    info = Registry(cfg).metadata()
    base = dict(manifest=info, benchmark=cfg["benchmark"], results={})
    for name in cfg["backends"]:
        result, out, runs = snapshot(cfg, name)
        target = path.with_suffix(f".{name}.npz")
        target.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(target, **out)
        result["sha"] = digest(target.read_bytes())
        base["results"][name] = result
        dump(path.with_suffix(f".{name}.json"), runs)
    dump(path, base)


def check_version(cfg: dict, name: str, timing: bool, record=None) -> dict:
    path = Path(cfg["baseline"])
    base = baseline(path)
    old = base["results"][name]
    meta = Registry(cfg).metadata()
    if (
        any(meta[k] != base["manifest"][k] for k in ("data_sha", "inputs", "outputs", "dataset"))
        or meta["training"]["kpi"] != base["manifest"]["training"]["kpi"]
        or cfg["benchmark"] != base["benchmark"]
    ):
        raise ValueError("incompatible baseline")
    target = path.with_suffix(f".{name}.npz")
    if digest(target.read_bytes()) != old["sha"]:
        raise ValueError("baseline SHA256")
    cur, out, runs = snapshot(cfg, name)
    with np.load(target, allow_pickle=False) as ref:
        cur.update(compare(dict(ref), out, cfg["policy"]))
    if record is not None:
        record(current=cur, runs=runs, timing_gate=timing, reference=base["manifest"]["version"])
    changes = regression(cur, old, cfg["policy"], timing)
    return dict(
        reference=base["manifest"]["version"],
        current=cur,
        changes=changes,
        timing_gate=timing,
        runs=runs,
    )
