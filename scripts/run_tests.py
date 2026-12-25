"""Bootstrap missing default artifacts on first use, then run validation."""

from pathlib import Path
import os
from uuid import uuid4
import argparse
import subprocess
import sys
from ai_model_testbench.config import load_config
from ai_model_testbench.io_utils import dump, read


def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Create missing data/model/baseline for a fresh checkout",
    )
    parser.add_argument("--out", type=Path, default=Path("reports") / uuid4().hex)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(Path("configs/eon.yaml"))
    if args.prepare:
        run("scripts/download_data.py")
        manifest = Path("artifacts/models") / cfg["model"] / cfg["version"] / "manifest.json"
        if not manifest.exists():
            run("scripts/train_autoencoder.py")
        if "ort" not in read(manifest)["files"]:
            run("scripts/export_models.py")
        if not Path(cfg["baseline"]).exists():
            run("scripts/freeze_baseline.py")
    target = args.out
    target.mkdir(parents=True, exist_ok=False)
    os.environ["COVERAGE_FILE"] = str(target / ".coverage")
    options = [
        "-m",
        "pytest",
        "-q",
        "--config",
        "configs/eon.yaml",
        "--failure-dir",
        str(target / "failures"),
        "--results",
        str(target / "results.json"),
        f"--html={target / 'eon.html'}",
        "--self-contained-html",
        f"--junitxml={target / 'eon.xml'}",
    ]
    if args.smoke:
        options += ["-m", "smoke"]
    else:
        options += [
            "--cov=ai_model_testbench",
            "--cov-branch",
            f"--cov-report=html:{target / 'coverage'}",
            f"--cov-report=json:{target / 'coverage.json'}",
            "--cov-report=term",
        ]
    dump(target / "command.json", ["python", *options])
    run(*options)
    if not args.smoke:
        report = read(target / "results.json")
        cov = read(target / "coverage.json")["totals"]
        from collections import Counter

        dump(
            target / "summary.json",
            dict(
                statuses=report["summary"],
                groups=dict(Counter(r["group"] for r in report["tests"])),
                parametrized=sum(r["parametrized"] for r in report["tests"]),
                lines=cov["covered_lines"] / cov["num_statements"],
                branches=cov["covered_branches"] / cov["num_branches"],
                commit=report["environment"]["commit"],
            ),
        )


if __name__ == "__main__":
    main()
