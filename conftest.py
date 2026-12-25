"""Register test options before pytest interprets existing YAML paths."""

from collections import Counter
from uuid import uuid4
from pathlib import Path
from time import perf_counter
import pytest
from ai_model_testbench.config import load_config, SUITES
from ai_model_testbench.io_utils import digest, REV
from ai_model_testbench.report import write_report, environment
from ai_model_testbench.cache import Pool
from ai_model_testbench.io_utils import dump
import numpy as np
from copy import deepcopy


def pytest_addoption(parser):
    run = Path("reports") / uuid4().hex
    parser.addoption("--isolated", action="store_true")
    parser.addoption("--failure-dir", default=str(run / "failures"))
    parser.addoption("--config", default="configs/eon.yaml")
    parser.addoption("--results", default=str(run / "results.json"))
    parser.addoption(
        "--timing-gate", action="store_true", help="Enable local relative latency checks"
    )


def pytest_configure(config):
    config.started = perf_counter()
    path = Path(config.getoption("--config"))
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf8"))
    if isinstance(raw, dict) and raw.get("task") == "detection":
        if (raw["model"], raw["version"], raw["device"], raw["dataset"], raw["backends"]) != (
            "yolox-nano",
            "0.1.1rc0",
            "cpu",
            "COCO-val2017-first20",
            ["torch", "ort"],
        ):
            raise pytest.UsageError("unsupported detection matrix")
        config.bench = raw
    else:
        config.bench = load_config(path)
    config.checksum = digest(path.read_bytes())
    config.rows = {}
    config.counts = Counter()
    config.machine = environment()


def pytest_generate_tests(metafunc):
    c = metafunc.config.bench
    names = metafunc.fixturenames
    if "engine" in names:
        metafunc.parametrize("engine", c["backends"])
    if "batch" in names:
        metafunc.parametrize("batch", c["batch_sizes"])
    if "threads" in names:
        metafunc.parametrize("threads", c["benchmark"]["threads"])
    if "change" in names:
        cases = [(k, v) for k, levels in c["perturbations"].items() for v in levels]
        metafunc.parametrize("change", cases, ids=[f"{k}-{v}" for k, v in cases])
    if "pair" in names:
        metafunc.parametrize("pair", [("torch", "ort")], ids=["torch-to-ort"])


def pytest_collection_modifyitems(config, items):
    for item in items:
        marks = {m.name for m in item.iter_markers()}
        if bool({"vision_tests", "v2_tests"}.intersection(item.path.parts)) != (
            config.bench["task"] == "detection"
        ):
            raise pytest.UsageError(
                "use vision_tests --config configs/yolox.yaml for detection, tests --config configs/eon.yaml for EON"
            )
        if "model" in item.path.parts:
            item.add_marker(pytest.mark.full)
            if marks & SUITES and not marks.intersection(config.bench["suites"]):
                item.add_marker(pytest.mark.skip(reason="suite disabled by YAML"))


@pytest.fixture
def cfg(pytestconfig):
    return deepcopy(pytestconfig.bench)


@pytest.fixture(scope="session")
def pool(pytestconfig):
    resource_pool = Pool(pytestconfig.counts)
    yield resource_pool
    resource_pool.close()


@pytest.fixture
def bench(cfg, pytestconfig, pool):
    with pool.use(cfg, not pytestconfig.getoption("--isolated")) as resource:
        yield resource


@pytest.fixture
def record(request):
    def attach(**values):
        request.node.details = values

    return attach


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    config = item.config
    c = config.bench
    params = getattr(getattr(item, "callspec", None), "params", {})
    group = item.path.parent.name
    status = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[report.outcome]
    if hasattr(report, "wasxfail"):
        status = "XFAIL" if report.skipped else "XPASS"
    elif report.failed and report.when != "call":
        status = "ERROR"
    current = config.rows.get(item.nodeid)
    if current:
        current["seconds"] += report.duration
    if report.when == "call" or report.failed or report.skipped:
        category = next((m.name for m in item.iter_markers() if m.name in SUITES), group)
        config.rows[item.nodeid] = dict(
            test_id=item.nodeid,
            category=category,
            group=group,
            requirement={
                "performance": "R04",
                "parity": "R04",
                "faults": "R05",
                "unit": "R02",
                "integration": "R02",
            }.get(category, "R03"),
            model=c["model"],
            version=c["version"],
            backend=params.get("target", params.get("engine", params.get("pair"))),
            data_version=REV if c["task"] == "anomaly" else c["dataset"],
            config_sha=config.checksum,
            expected=item.obj.__doc__ or item.name,
            actual=getattr(item, "details", {}),
            thresholds=c["policy"],
            status=status,
            seconds=getattr(item, "setup_s", 0) + report.duration,
            stage=report.when if report.failed else None,
            reason=str(call.excinfo.value) if call.excinfo else None,
            traceback=report.longreprtext if report.failed else None,
            seed=c.get("training", c)["seed"],
            parametrized=hasattr(item, "callspec"),
            reproduce=f'python -m pytest --config "{config.getoption("--config")}" "{item.nodeid}"',
        )
    if report.failed:
        folder = Path(config.getoption("--failure-dir")) / digest(item.nodeid.encode())[:16]
        row = config.rows[item.nodeid]
        folder.mkdir(parents=True, exist_ok=True)
        resource = item.funcargs.get("bench")
        if resource:
            np.savez_compressed(folder / "clean.npz", **resource.x)
            row["clean_input"] = str(folder / "clean.npz")
        if config.getoption("--timing-gate"):
            row["reproduce"] += " --timing-gate"
        dump(folder / "failure.json", dict(event=row, configuration=c, environment=config.machine))
    if report.when == "setup":
        item.setup_s = report.duration


def pytest_sessionfinish(session, exitstatus):
    c = session.config
    write_report(
        Path(c.getoption("--results")),
        list(c.rows.values()),
        dict(c.counts),
        c.machine,
        c.bench,
        perf_counter() - c.started,
    )
