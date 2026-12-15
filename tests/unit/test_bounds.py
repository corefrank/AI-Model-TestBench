from copy import deepcopy
import pytest
from ai_model_testbench.config import validate
from ai_model_testbench import eon
from ai_model_testbench.compare import compare
from ai_model_testbench.quality import parity, GateError


@pytest.mark.parametrize(
    ("key", "field", "v"),
    [
        ("policy", "atol", 0),
        ("policy", "min_f1", 2),
        ("training", "window", 7),
        ("perturbations", "missing", [2]),
        ("perturbations", "other", [1]),
    ],
)
def test_nested(cfg, key, field, v):
    c = deepcopy(cfg)
    c[key][field] = v
    with pytest.raises(ValueError):
        validate(c)


@pytest.mark.parametrize("column", ["Timestamp", "A", "C"])
def test_invalid_frame(column):
    d = eon.load()
    if column == "A":
        d.iloc[0, 1] = -1
    else:
        d[column] = d[column].astype(str)
    with pytest.raises(ValueError):
        eon.validate(d)


def test_tensor_gate(cfg):
    with pytest.raises(ValueError):
        compare({}, {"z": None}, cfg["policy"])
    with pytest.raises(GateError):
        parity(dict(max_abs=0, agreement=1, allclose=False), cfg["policy"])
