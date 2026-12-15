"""Run reproducible EXP01–08, abort on unequal populations or failed subprocesses."""

import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from ai_model_testbench.io_utils import dump, read

SUITES = ["smoke", "accuracy", "parity", "robustness"]


def execute(root: Path, name: str, options: list) -> dict:
    target = root / (name + ".json")
    args = ["-m", "pytest", "-q", "--tb=short", "--results", target.as_posix(), *options]
    print(name, flush=True)
    start = perf_counter()
    with (root / (name + ".log")).open("w", encoding="utf8") as log:
        proc = subprocess.run([sys.executable, *args], stdout=log, stderr=subprocess.STDOUT)
    duration = perf_counter() - start
    dump(
        root / (name + ".command.json"),
        dict(argv=["python", *args], wall_s=duration, code=proc.returncode),
    )
    proc.check_returncode()
    result = read(target)
    if any(row["status"] != "PASS" for row in result["tests"]):
        raise RuntimeError(f"non-passing results in {name}")
    return result | dict(wall_s=duration)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/runs") / datetime.now().strftime("%Y%m%d-%H%M%S"),
    )
    parser.add_argument("--timing-gate", action="store_true")
    args = parser.parse_args()
    root = args.out / "raw_results"
    root.mkdir(parents=True, exist_ok=False)
    Path("reports").mkdir(exist_ok=True)
    shutil.copyfile("configs/eon.yaml", root / "config.yaml")
    shutil.copyfile("artifacts/models/conv1d/v1/manifest.json", root / "manifest.json")
    modes = []
    signatures = []

    def collect(name, items):
        from collections import Counter

        counters = Counter()
        sig = {}
        for run in items:
            counters.update(run["counters"])
            for row in run["tests"]:
                assert row["test_id"] not in sig
                sig[row["test_id"]] = (row["status"], row["actual"])
        signatures.append(sig)
        modes.append(
            dict(
                mode=name,
                steps=len(items),
                cases=len(sig),
                **counters,
                wall_s=sum(r["wall_s"] for r in items),
                pytest_s=sum(r["elapsed_s"] for r in items),
                peak_rss_mb=max(r["peak_rss_mb"] for r in items),
            )
        )
        dump(root / "efficiency.json", modes)
        if not sig or sig != signatures[0] or counters["windows"] != modes[0]["windows"]:
            raise ValueError("execution populations or metrics differ")

    collect("split", [execute(root, "split-" + k, ["tests/model", "-m", k]) for k in SUITES])
    for i in range(3):
        for name in ["isolated", "shared"] if i % 2 == 0 else ["shared", "isolated"]:
            options = ["tests/model", "-m", " or ".join(SUITES)]
            if name == "isolated":
                options += ["--isolated"]
            collect(name, [execute(root, f"{name}-{i}", options)])
    execute(
        root,
        "full",
        [
            "--html=reports/eon.html",
            "--self-contained-html",
            "--junitxml=reports/eon.xml",
            "--cov=ai_model_testbench",
            "--cov-branch",
            "--cov-report=html:reports/coverage",
            "--cov-report=json:reports/coverage.json",
            "--cov-report=term-missing",
        ],
    )
    shutil.copyfile(root / "full.json", "reports/results.json")
    shutil.copyfile("reports/coverage.json", root / "coverage.json")
    execute(
        root,
        "timing",
        ["tests/model", "-m", "performance or regression"]
        + (["--timing-gate"] if args.timing_gate else []),
    )
    from summarize import summarize

    summarize(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
