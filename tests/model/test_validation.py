import numpy as np
import pytest
from ai_model_testbench import quality
from ai_model_testbench.compare import compare
from ai_model_testbench.perturb import perturb
from ai_model_testbench.evaluation import performance, check_version
from ai_model_testbench.registry import Registry
from ai_model_testbench.tasks import AnomalyDetectionTask


@pytest.mark.smoke
def test_data_quality(bench, record):
    """Official chronology, split isolation and label alignment."""
    a, b, c = bench.parts
    assert (len(a), len(b), len(c)) == (2016, 672, 2880)
    assert len(bench.ts) == len(bench.y) == len(bench.x["kpi"])
    assert bench.ts[0] == c.Timestamp.iloc[bench.task.w - 1]
    assert bench.ts[-1] == c.Timestamp.iloc[-1]
    record(windows=len(bench.y), positive=int(bench.y.sum()))


@pytest.mark.smoke
def test_contract(bench, engine, batch, record):
    """Finite, deterministic and batch-invariant output."""
    s = bench.session(engine)
    x = {k: v[:batch] for k, v in bench.x.items()}
    out = s.infer(x)
    again = s.infer(x)
    single = s.infer({k: v[:1] for k, v in x.items()})
    for k in out:
        np.testing.assert_array_equal(out[k], again[k])
        np.testing.assert_allclose(out[k][:1], single[k], atol=1e-5, rtol=1e-4)
    record(shape=list(next(iter(out.values())).shape), provider=s.provider)


@pytest.mark.smoke
@pytest.mark.parametrize("bad", ["nan", "empty", "name", "rank", "dtype"])
def test_invalid(bench, engine, bad):
    x = bench.x["kpi"][:1].copy()
    variants = {
        "nan": {"kpi": x * np.nan},
        "empty": {"kpi": x[:0]},
        "name": {"other": x},
        "rank": {"kpi": x[0]},
        "dtype": {"kpi": x.astype("float64")},
    }
    with pytest.raises((ValueError, TypeError)):
        bench.session(engine).infer(variants[bad])


@pytest.mark.accuracy
def test_accuracy(bench, engine, record):
    """Point F1 and recall exceed policy floors."""
    m, _, _ = bench.evaluate(engine)
    record(**m)
    quality.accuracy(m, bench.cfg["policy"])


@pytest.mark.parity
def test_parity(bench, pair, record):
    """Common FP32 inputs meet tensor and prediction budgets."""
    a, x, p = bench.evaluate(pair[0])
    b, y, q = bench.evaluate(pair[1])
    policy = bench.cfg["policy"]
    result = compare(x, y, policy) | dict(
        agreement=float((p == q).mean()),
        n=len(p),
        f1_delta=b["f1"] - a["f1"],
        recall_delta=b["recall"] - a["recall"],
    )
    record(**result)
    quality.parity(result, policy)


@pytest.mark.robustness
def test_robustness(bench, engine, change, record):
    """Measure degradation, require valid scores and aligned population."""
    kind, level = change
    raw = perturb(bench.raw, kind, level, bench.task.meta)
    base, _, _ = bench.evaluate(engine, bench.raw[: len(raw)] if kind == "length" else None)
    result, _, _ = bench.evaluate(engine, raw)
    record(kind=kind, level=level, clean=base, changed=result, drop=base["f1"] - result["f1"])
    assert base["n"] == result["n"] and 0 <= result["f1"] <= 1
    if level == 0:
        assert base == result


@pytest.mark.performance
def test_performance(cfg, engine, batch, threads, record):
    """Verify actual batch, throughput and sampled RSS."""
    reg = Registry(cfg)
    task = AnomalyDetectionTask(reg.metadata())
    raw, _, _ = task.generate_test_inputs(task.load_dataset())
    runs = performance(reg, task, raw, engine, threads, batch)
    record(runs=runs)
    for r in runs:
        assert r["batch"] == batch and r["throughput"] > 0
        quality.limit("rss", r["rss_mb"], cfg["policy"]["max_rss_mb"])


@pytest.mark.regression
def test_regression(cfg, engine, record, pytestconfig):
    """Require compatible frozen baseline, metrics, RSS and raw output agreement."""
    record(**check_version(cfg, engine, pytestconfig.getoption("--timing-gate"), record))
