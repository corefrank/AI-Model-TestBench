# 2026-12-15 开发记录
初始空目录，无 Git/AGENTS。Windows 11 26300，系统 Python 3.12.4，uv venv --python 3.12 --seed .venv 得 3.12.16。i7-14700HX 20C/28T，约 16 GiB RAM，RTX 4070 Laptop 8GB，驱动 566.24 报 CUDA 12.7，nvcc 12.4。D 盘余 104 GiB。GitHub/API/PyPI HEAD 200，可本地安装。git init -b main。

B0 见 78e1e93 和 source_review.md。B1 uv pip install --no-build-isolation -e ".[dev]"，pip check 正常。python scripts/download_data.py，python -m pytest -q 3 passed。依次 python scripts/train_autoencoder.py、python scripts/export_models.py、python scripts/functional.py。experiments/raw_results/b1 保留日志、manifest 和 2785 点结果。PowerShell 对 stderr 的 NativeCommandError 包装包含 INFO 与旧导出器警告，导出及 checker 实际通过。F1 0.42735，召回 25/33，误报 59。锁定参数，不根据 04 调参。

B2 先 python scripts/freeze_baseline.py 固定 v1 的模型输出与性能，python -m pytest -q --timing-gate 首轮 83 passed。加入隔离故障后 104 passed（experiments/raw_results/b2/check.json）。功能 fixture 54 次数据加载与预处理，54 次会话加载，evaluate 处理 203020 个窗口（含重复）。B2 不复用。

B3 复用与诊断首轮 125 passed，python scripts/reproduce_failure.py --case F11 成功。补充回归边界、缓存首次使用保护后 python -m pytest tests/unit tests/integration -q 得 27 passed。正式实验使用 python scripts/run_experiments.py --out experiments/p0 --timing-gate。

EXP01–08 全部完成。B3 131 passed，独立计时进程另 10 passed，初始报告在 experiments/p0。加入真实候选发布检查。显式 --config 的已有路径触发 pytest 早期参数错误，已将 tests/conftest.py 移至根并复跑。bbce116 的 python scripts/run_tests.py --prepare 得 142 passed，2 条 legacy ONNX 弃用警告，行覆盖 97.82%，分支 93.69%。确认 XML、JSON 计数与 HTML 文件。git archive bbce116 解包到 .research/repro，新建独立 .venv，uv pip install --offline -r requirements.txt 后安装 editable，pip check 正常，python scripts/run_tests.py --prepare --smoke 从头下载重训，15 passed，manifest 与两模型 SHA 完全一致。ruff check / format 检查通过。GitHub Actions 仅配置，本地未 push。

P1/P2 · e22f5cb 运行 python scripts/optimize_ort.py --out experiments/ort。保留 ORT profile、三轮全数据与未通过 FP32 等价检查的 QDQ 结果。视觉数据直连域名证书错误，使用官方 S3 路径且保持 TLS 校验，按 ZIP 目录仅读取所需区间。官方 release 经 urllib 取得，weights_only + strict。uv pip install --offline --no-build-isolation -e ".[dev,vision]"，python scripts/prepare_vision.py，fc20306 的 vision_tests 14 passed；EON 复跑 142 passed。0a89360 对应 MSVC 19.40 和 ORT SDK，python scripts/build_cpp.py 编译，cpp_tests 4 passed。完整命令与数据见 extensions.md。Docker 守护进程管道不存在，Dockerfile 未构建。未执行远程 Actions、TensorRT、GPU 优化或板卡测试。
