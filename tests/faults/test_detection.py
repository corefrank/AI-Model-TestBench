from pathlib import Path
import pytest
from ai_model_testbench.faults import CASES, CONTROLS, trial
from ai_model_testbench.registry import Registry


@pytest.mark.fault
@pytest.mark.parametrize("case", [*CASES, *CONTROLS])
def test_detection(case, cfg, tmp_path, record, pytestconfig):
    reg = Registry(cfg)
    before = reg.metadata()
    basic = trial(case, cfg, tmp_path / "basic", False)
    full = trial(
        case, cfg, tmp_path / "full", True, Path(pytestconfig.getoption("--failure-dir")) / case
    )
    record(basic=basic, full=full)
    assert full["detected"] == (case in CASES), full
    assert full["located"], full
    if case in CONTROLS:
        assert not basic["detected"]
    assert reg.metadata() == before
    reg.path("torch")
    reg.path("ort")
