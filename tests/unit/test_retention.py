import pytest
from ai_model_testbench.evaluation import check_version
from ai_model_testbench.quality import GateError
from ai_model_testbench.registry import Autoencoder


def test_window_guard():
    for size in (4, 9):
        with pytest.raises(ValueError, match="window"):
            Autoencoder(size)


def test_failure_retains_samples(cfg, monkeypatch):
    def reject(*args):
        raise GateError("injected")

    monkeypatch.setattr("ai_model_testbench.evaluation.regression", reject)
    saved = {}
    with pytest.raises(GateError, match="injected"):
        check_version(cfg, "ort", True, saved.update)
    assert len(saved["runs"]) == 3
    assert all(len(r["raw_ms"]) == 150 for r in saved["runs"])
