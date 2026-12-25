"""Bootstrap missing default artifacts on first use, then run validation."""

# run_tests.py：自动化测试的总入口
from pathlib import Path
import argparse  # 理解用户输入的命令
import subprocess  # 启动其他程序
import sys  # 获取当前 Python 运行环境的信息
from ai_model_testbench.config import load_config  # 读取并校验 YAML 配置
from ai_model_testbench.io_utils import dump, read  # dump写入 JSON 文件 ,read 读取 JSON 文件


def run(*args: str) -> None:
    print("python", *args, flush=True)
    subprocess.run([sys.executable, *args], check=True)


# 问题是：Python 如何知道用户输入了 --prepare 或者 --smoke 呢？这就是 argparse 的作用。


def main() -> None:
    parser = argparse.ArgumentParser()  # 创建一个参数解析器对象。
    # parser 理解成一个负责理解命令行的工具。不过，现在它还不知道你的项目允许用户输入哪些参数。
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Create missing data/model/baseline for a fresh checkout",
    )  # 第一个参数：--prepare; action="store_true" 表示这是一个布尔开关。
    # 用户输入 --prepare，它就是 True；用户不输入，它就是 False。
    # help 只是这个参数的文字说明。当用户输入 --help 时，Python 会显示它。
    parser.add_argument("--out", type=Path, default=Path("reports"))
    # 第二个参数：--out,这个参数不是一个开关，而是需要接收一个具体的值。
    # 例如python scripts/run_tests.py --out reports/debug
    # - type=Path：将用户输入的字符串转换成 Path 路径对象。
    # - default=Path("reports")：如果用户没有指定路径，就默认使用 reports 文件夹
    parser.add_argument("--smoke", action="store_true")
    # 第三个参数：--smoke，同样是一个布尔开关，用来决定是否仅执行 Smoke Test（冒烟测试）。
    # 冒烟测试就是先执行少量关键测试，快速判断系统的基本功能是否正常，而不是立刻执行所有测试。

    args = parser.parse_args()  # 执行解析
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
    target.mkdir(parents=True, exist_ok=True)
    options = [
        "-m",
        "pytest",
        "-q",
        "--config",
        "configs/eon.yaml",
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
