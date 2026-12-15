from unittest.mock import Mock
import numpy as np
import pytest
from ai_model_testbench import quality
from ai_model_testbench.config import validate
from ai_model_testbench.backends import backend, check
from ai_model_testbench.registry import Registry
from ai_model_testbench.report import write_report
from ai_model_testbench.io_utils import read


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("device", "cuda"),
        ("task", "bad"),
        ("batch_sizes", [0]),
        ("backends", ["ort"]),
        ("suites", ["unknown"]),
    ],
)
def test_bad_config(cfg, key, value):
    with pytest.raises(ValueError):
        validate(cfg | {key: value})


def test_multi_input():
    spec = {"a": dict(shape=["B", 2], dtype="float32"), "b": dict(shape=["B", 1], dtype="int64")}
    inputs = {"a": np.zeros((3, 2), np.float32), "b": np.zeros((3, 1), np.int64)}
    check(inputs, spec, {})
    with pytest.raises(ValueError, match="shape"):
        check(inputs | {"b": inputs["b"][:1]}, spec, {})


def test_factory(cfg):
    with pytest.raises(ValueError):
        backend("other", Registry(cfg))


def test_missing(cfg, tmp_path):
    reg = Registry(cfg, tmp_path)
    with pytest.raises(FileNotFoundError):
        reg.model()
    with pytest.raises(FileNotFoundError):
        quality.baseline(tmp_path / "none.json")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.1])
def test_gate(cfg, value):
    with pytest.raises(quality.GateError):
        quality.accuracy(dict(f1=value, recall=1), cfg["policy"])


def test_report(tmp_path):
    path = tmp_path / "results.json"
    write_report(path, [dict(status=s) for s in ("PASS", "FAIL", "SKIP", "ERROR")], {}, {}, {}, 1)
    assert read(path)["summary"]["ERROR"] == 1


def test_context_cleanup(cfg):
    reg = Mock(cfg=cfg)
    reg.metadata.return_value = dict(inputs={}, outputs={})
    obj = backend("torch", reg)
    with pytest.raises(RuntimeError):
        with obj:
            raise RuntimeError("inference")
    assert obj.session is None
