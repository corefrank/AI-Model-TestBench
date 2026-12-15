"""End-to-end release process with a deliberately undertrained candidate."""

import shutil
import sys
from pathlib import Path
import pytest
import torch
import yaml
from ai_model_testbench import cli, training
from ai_model_testbench.evaluation import freeze, snapshot, check_version
from ai_model_testbench.quality import GateError, regression
from ai_model_testbench.registry import Registry
from ai_model_testbench.io_utils import DATA, read
from ai_model_testbench.compare import compare
import numpy as np


def test_release_guard(cfg, tmp_path, monkeypatch, record):
    """Rebuild baseline in sandbox, train one epoch, reject non-equivalent release."""
    source = Registry(cfg)
    shutil.copytree(source.root, tmp_path / source.root)
    (tmp_path / DATA.parent).mkdir()
    shutil.copyfile(DATA, tmp_path / DATA)
    monkeypatch.chdir(tmp_path)
    cfg["baseline"] = "sandbox/ref.json"
    base = Path(cfg["baseline"])
    freeze(cfg, base)
    with pytest.raises(FileExistsError):
        freeze(cfg, base)
    cfg["version"] = "candidate"
    cfg["training"]["epochs"] = 1
    Path("candidate.yaml").write_text(yaml.safe_dump(cfg), encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["train", "--config", "candidate.yaml"])
    candidate = cli.config()
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    try:
        with torch.random.fork_rng(devices=[]):
            training.train(candidate)
            reg = Registry(candidate)
            reg.export()
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)
    cur, out, runs = snapshot(candidate, "ort")
    old = read(base)["results"]["ort"]
    with np.load(base.with_suffix(".ort.npz"), allow_pickle=False) as ref:
        cur.update(compare(dict(ref), out, candidate["policy"]))
    assert cur["max_abs"] > candidate["policy"]["max_abs"]
    with pytest.raises(GateError) as exc:
        regression(cur, old, cfg["policy"])
    with pytest.raises(GateError):
        check_version(candidate, "ort", False)
    record(reference=old, candidate=cur, runs=runs, gate=str(exc.value), manifest=reg.metadata())


def test_missing_and_invalid_registry(cfg, tmp_path):
    with pytest.raises(ValueError):
        Registry(cfg | {"version": "../bad"})
    reg = Registry(cfg, tmp_path)
    reg.root.mkdir(parents=True)
    reg.manifest.write_text('{"model":"bad"}')
    with pytest.raises(ValueError, match="manifest"):
        reg.metadata()
