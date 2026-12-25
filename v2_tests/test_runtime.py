"""Actual device checks are opt-in by test directory. Missing providers must fail."""

from pathlib import Path
import subprocess
import numpy as np
import onnxruntime as ort
import torch
import pytest
from ai_model_testbench.io_utils import read, dump, digest
from ai_model_testbench.compare import compare
from testbench_vision.artifacts import VisionRegistry
from testbench_vision.detection import ObjectDetectionTask
from testbench_vision.runtime import Target, GPU, verified_engine, engine_file, require_cuda
from testbench_vision.validation import candidate, targets, decision, difference
from testbench_vision.evidence import EXE
from testbench_vision.dataset import splits


@pytest.fixture(scope="session")
def setup(pytestconfig):
    require_cuda()
    machine = pytestconfig.machine
    machine.update(device=torch.cuda.get_device_name(), gpu_used=True, precision="mixed, see tests")
    cfg = pytestconfig.bench
    reg = VisionRegistry(cfg)
    task = ObjectDetectionTask(cfg)
    x = task.preprocess(task.images[139])
    with candidate(reg, "torch-cpu") as s:
        ref = s.infer(x)
    return task, reg, x, ref


@pytest.mark.parametrize("target", list(targets()))
def test_pair(setup, target, record):
    task, reg, x, ref = setup
    with candidate(reg, target) as s:
        out = s.infer(x)
        original = out["predictions"].copy()
        s.infer(task.preprocess(task.images[285]))
        np.testing.assert_array_equal(out["predictions"], original)
        np.testing.assert_allclose(s.infer(x)["predictions"], original, atol=0.001, rtol=0.001)
        result = compare(ref, out, reg.cfg["policy"])
        record(**result, provider=s.provider, precision=targets()[target].precision)
        if targets()[target].precision == "fp32":
            assert result["allclose"]
    assert s.session is None
    with pytest.raises(RuntimeError, match="inactive"):
        s.infer(x)


def test_provider_trace(setup, tmp_path, record):
    _, reg, x, _ = setup
    with candidate(reg, "ort", tmp_path) as s:
        s.infer(x)
    nodes = [
        e["args"]
        for e in read(next(tmp_path.glob("ort*.json")))
        if e.get("args", {}).get("provider")
    ]
    record(count=len(nodes), providers=sorted({n["provider"] for n in nodes}))
    assert nodes and all(n["provider"] == "CUDAExecutionProvider" for n in nodes)


def test_unsupported():
    for args in [
        ("trt", "cpu"),
        ("ort", "cuda", "int8"),
        ("trt", "cuda", "fp8"),
        ("torch", "cuda", "fp32", "reuse"),
    ]:
        with pytest.raises(ValueError):
            Target(*args)


def test_missing_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        require_cuda()


def test_missing_provider(setup, monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="provider"):
        GPU(setup[1], Target("ort")).load()


def test_io_rejected(setup):
    _, reg, x, _ = setup
    a = x["images"]
    with candidate(reg, "fp32") as s:
        for item in [
            {"other": a},
            {"images": a.astype(np.float16)},
            {"images": a[:, :, :10]},
            {"images": a * np.nan},
        ]:
            with pytest.raises((ValueError, TypeError)):
                s.infer(item)
        with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
            s.enqueue()
    with pytest.raises(RuntimeError, match="inactive"):
        s.enqueue()


def test_cache_corruption_and_mismatch(tmp_path):
    plan = tmp_path / "copy.plan"
    with pytest.raises(FileNotFoundError):
        verified_engine(plan, {})
    plan.write_bytes(b"fixture")
    dump(
        plan.with_suffix(".json"), dict(key={"precision": "fp32"}, sha256=digest(plan.read_bytes()))
    )
    with pytest.raises(ValueError, match="configuration"):
        verified_engine(plan, {"precision": "fp16"})
    plan.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA256"):
        verified_engine(plan, {"precision": "fp32"})


def test_cache_identity(setup):
    reg = setup[1]
    path, key = engine_file(reg, "fp32")
    for attr in (
        "version",
        "onnx",
        "workspace_mib",
        "profile",
        "gpu",
        "trt",
        "tf32",
        "driver",
        "sm",
        "uuid",
    ):
        with pytest.raises(ValueError, match="configuration"):
            verified_engine(path, key | {attr: "changed"})


def test_native_unsafe_input(setup, tmp_path):
    plan, _ = engine_file(setup[1], "fp32")
    for j, (p, sha, msg) in enumerate(
        [(plan, "0" * 64, b"SHA256"), (tmp_path / "missing", "", b"missing")]
    ):
        r = subprocess.run(
            [
                EXE,
                p,
                sha,
                "image:data/coco20/000000000139.jpg",
                tmp_path / str(j),
                "1",
                "0",
                "pinned",
            ],
            capture_output=True,
            timeout=30,
        )
        assert r.returncode and msg in r.stderr


def test_worker_shutdown():
    r = subprocess.run(
        [EXE.with_name("worker_test" + EXE.suffix)], timeout=30, check=True, capture_output=True
    )
    assert b"25 cycles OK" in r.stdout


def test_split():
    data = splits()
    assert len(data["train2017"]) == 64 and len(data["val2017"]) == 80
    assert not {i["id"] for i in data["train2017"]}.intersection(i["id"] for i in data["val2017"])


def test_precision_budget():
    cfg = read(Path("configs/v2.json"))
    ref = {n: dict(map=0.4, ap50=0.6) for n in ("20", "100")}
    drift = ref | {"100": dict(map=0.35, ap50=0.6)}
    assert not decision(ref, drift, "int8", cfg, False)["passed"]
    assert not decision(ref, ref, "fp32", cfg, False)["passed"]
    assert decision(ref, ref, "fp16", cfg, False)["passed"]


@pytest.mark.fault
@pytest.mark.parametrize("fault", ["clean", "color", "ratio", "offset", "stale", "nms"])
def test_injection(setup, fault, record):
    task, reg, x, _ = setup
    observations = []
    with candidate(reg, "fp32") as s:
        y = s.infer(x)
        base = task.detections(139, task.postprocess(x, y))
        for _ in range(2):
            frame = task.preprocess(task.images[139])
            if fault == "color":
                frame["images"] = frame["images"][:, ::-1].copy()
            if fault == "ratio":
                frame.ratio *= 2
            out = s.infer(task.preprocess(task.images[285]) if fault == "stale" else frame)
            if fault == "offset":
                out["predictions"][:, :, 0] += 0.1
            from copy import copy

            local = copy(task)
            if fault == "nms":
                local.policy = task.policy | {"nms": 1.0}
            det = local.detections(139, local.postprocess(frame, out))
            d = difference(base, det)
            detected = (
                not compare(y, out, task.policy)["allclose"]
                or max(d[k] for k in ("missing", "extra", "classes", "max_box", "max_score"))
                > 0.001
            )
            observations.append(dict(detected=detected, **d))
    record(fault=fault, runs=observations)
    assert observations[0] == observations[1]
    assert observations[0]["detected"] == (fault != "clean")


@pytest.mark.parametrize("target", ["fp32", "fp16", "minmax", "entropy", "neck", "reuse"])
def test_explicit_stream(setup, target):
    _, reg, x, _ = setup
    with candidate(reg, target) as baseline:
        ref = baseline.infer(x)["predictions"]
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream), candidate(reg, target) as s:
        assert s.stream.cuda_stream != 0
        result = s.infer(x)
        s.synchronize()
        np.testing.assert_allclose(result["predictions"], ref, atol=0.001, rtol=0.001)


def test_worker_recovery_and_modes(setup, tmp_path):
    plan, _ = engine_file(setup[1], "fp32")
    sha = read(plan.with_suffix(".json"))["sha256"]
    paths = tmp_path / "paths.txt"
    paths.write_text("data/coco20/000000000139.jpg\ndata/coco20/000000000285.jpg\n")
    results = []
    for mode, workers in [
        ("pinned", 0),
        ("pageable", 0),
        ("sync", 0),
        ("allocate", 0),
        ("pinned", 1),
        ("pinned", 2),
    ]:
        out = tmp_path / (mode + str(workers))
        subprocess.run(
            [EXE, plan, sha, paths, out, "20", "3", mode, str(workers), "2", "block", "0", "0"],
            check=True,
            timeout=60,
        )
        results.append(np.loadtxt(out / "boxes.csv", skiprows=1, delimiter=","))
    for res in results[1:]:
        np.testing.assert_allclose(res, results[0], atol=0.001, rtol=0.001)
    assert len(np.unique(results[0][:, 0])) == 20
