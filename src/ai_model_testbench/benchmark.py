"""Synchronous CPU application timings, all durations in milliseconds."""

from time import perf_counter_ns as clock
from collections.abc import Callable
import numpy as np
import psutil
from .backends import Backend
from .tasks import Task


def stats(series: list) -> dict:
    return {f"p{q}": float(np.percentile(series, q)) for q in [50, 95, 99]} | {
        "mean": float(np.mean(series))
    }


def measure(make: Callable[[], Backend], task: Task, raw: np.ndarray, settings: dict) -> dict:
    proc = psutil.Process()
    rss = [proc.memory_info().rss]
    start = clock()
    with make() as session:
        loaded = clock()
        sample = task.preprocess(raw)
        batch = len(next(iter(sample.values())))
        task.postprocess(sample, session.infer(sample))
        cold = clock()
        session.warmup(sample, settings["warmup"])
        warmed = clock()
        rows = []
        for _ in range(settings["iterations"]):
            a = clock()
            x = task.preprocess(raw)
            b = clock()
            out = session.infer(x)
            c = clock()
            task.postprocess(x, out)
            d = clock()
            rows.append([(b - a) / 1e6, (c - b) / 1e6, (d - c) / 1e6, (d - a) / 1e6])
            rss.append(proc.memory_info().rss)
        times = {
            name: stats(values) for name, values in zip(["pre", "core", "post", "e2e"], zip(*rows))
        }
        return dict(
            provider=session.provider,
            threads=session.threads,
            device=session.device,
            batch=batch,
            inputs={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in sample.items()},
            precision="fp32",
            warmup=settings["warmup"],
            iterations=len(rows),
            load_ms=(loaded - start) / 1e6,
            cold_ms=(cold - start) / 1e6,
            warmup_ms=(warmed - cold) / 1e6,
            rss_mb=max(rss) / 2**20,
            delta_mb=(max(rss) - rss[0]) / 2**20,
            latency_ms=times,
            throughput=batch * 1000 / times["e2e"]["mean"],
            raw_ms=rows,
        )
