from pathlib import Path
import subprocess
import numpy as np
import pytest
from ai_model_testbench.compare import compare
from ai_model_testbench.quality import parity
from ai_model_testbench.io_utils import digest

EXE = Path("build/Release/eon_runner.exe")


@pytest.mark.parity
@pytest.mark.parametrize("n", [1, 32, None])
def test_cpp_ort(bench, tmp_path, record, n):
    x = {"kpi": bench.x["kpi"][:n]}
    src, dst = tmp_path / "in.f32", tmp_path / "out.f32"
    x["kpi"].tofile(src)
    info = subprocess.check_output([EXE, bench.reg.path("ort"), src, dst], text=True).strip()
    candidate = {"reconstruction": np.fromfile(dst, dtype=np.float32).reshape(x["kpi"].shape)}
    ref = bench.session("ort").infer(x)
    policy = bench.cfg["policy"]
    p, q = [bench.task.postprocess(x, out)[1] for out in (ref, candidate)]
    result = compare(ref, candidate, policy) | dict(agreement=float((p == q).mean()))
    record(
        **result,
        runner=info,
        exe_sha=digest(EXE.read_bytes()),
        input_sha=digest(src.read_bytes()),
        output_sha=digest(dst.read_bytes()),
        model=bench.reg.metadata()["files"]["ort"],
    )
    parity(result, policy)


def test_cpp_rejects_partial(bench, tmp_path):
    src = tmp_path / "in.f32"
    src.write_bytes(b"abc")
    result = subprocess.run(
        [EXE, bench.reg.path("ort"), src, tmp_path / "out.f32"], capture_output=True
    )
    assert result.returncode != 0 and b"incomplete" in result.stderr
