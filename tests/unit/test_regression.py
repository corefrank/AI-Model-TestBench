import pytest
from ai_model_testbench.quality import regression, GateError


@pytest.mark.parametrize(
    ("k", "v"),
    [("p95_ms", 3), ("rss_mb", 2048), ("robust_f1", 0.2), ("f1", 0.4), ("max_abs", 0.01)],
)
def test_regressions(cfg, k, v):
    old = dict(p95_ms=1, rss_mb=512, robust_f1=0.45, f1=0.5, recall=0.6, max_abs=0)
    with pytest.raises(GateError):
        regression(old | {k: v}, old, cfg["policy"])


def test_equivalent(cfg):
    old = dict(p95_ms=1, rss_mb=512, robust_f1=0.45, f1=0.5, recall=0.6, max_abs=0)
    assert not any(regression(old, old, cfg["policy"]).values())
