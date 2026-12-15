import pytest
from ai_model_testbench.faults import CASES, trial
from ai_model_testbench.diagnostics import replay


@pytest.mark.fault
@pytest.mark.parametrize("case", list(CASES))
def test_replay(case, cfg, tmp_path, record):
    bundle = tmp_path / "saved"
    trial(case, cfg, tmp_path / "work", True, bundle)
    result = replay(bundle)
    record(**result)
    assert result["reproduced"]


def test_changed_input(tmp_path, cfg):
    bundle = tmp_path / "saved"
    trial("F11", cfg, tmp_path / "work", True, bundle)
    (bundle / "input.npz").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="changed failure input"):
        replay(bundle)
