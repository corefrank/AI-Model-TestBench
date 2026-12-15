from collections import Counter
import pytest
import torch
from ai_model_testbench.cache import Pool, fingerprint


def test_cache_isolation(cfg):
    counts = Counter()
    pool = Pool(counts)
    try:
        with pool.use(cfg, True) as r:
            a = r.session("ort")
            net = r.session("torch")
            with pytest.raises(ValueError):
                r.raw[0] = 1
            r.parts[0].iloc[0, 1] = -999
            r.task.meta["mean"] = 0
        with pool.use(cfg, True) as r:
            assert r.session("ort") is a
            assert r.parts[0].iloc[0, 1] != -999 and r.task.meta["mean"] != 0
            with torch.no_grad():
                next(net.session.parameters()).add_(1)
        with pool.use(cfg, True) as r:
            assert r.session("ort") is not a
        assert counts["data_loads"] == 2
        assert fingerprint(cfg) != fingerprint(cfg | {"batch_sizes": [8]})
    finally:
        pool.close()
    assert a.session is None


def test_file_change(cfg, monkeypatch, tmp_path):
    from ai_model_testbench import cache

    data = tmp_path / "data"
    monkeypatch.setattr(cache, "DATA", data)
    data.write_bytes(b"old")
    key = fingerprint(cfg)
    data.write_bytes(b"new")
    assert key != fingerprint(cfg)
