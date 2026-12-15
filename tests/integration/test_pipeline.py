import pytest
from ai_model_testbench.registry import Registry
from ai_model_testbench.backends import backend
from ai_model_testbench.eon import validate, load


@pytest.mark.parametrize("name", ["torch", "ort"])
def test_lifecycle(cfg, name):
    s = backend(name, Registry(cfg))
    with s:
        assert s.input_metadata()["kpi"]["shape"][0] == "batch"
        assert "reconstruction" in s.output_metadata()
    with pytest.raises(RuntimeError):
        s.infer({})


def test_bad_label():
    df = load()
    df.loc[0, "Anomaly_A"] = 1
    with pytest.raises(ValueError, match="label"):
        validate(df)
