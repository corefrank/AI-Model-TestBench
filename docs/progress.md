# 2026-12-15 开发记录
初始空目录，无 Git/AGENTS。Windows 11 26300，系统 Python 3.12.4，uv venv --python 3.12 --seed .venv 得 3.12.16。i7-14700HX 20C/28T，约 16 GiB RAM，RTX 4070 Laptop 8GB，驱动 566.24 报 CUDA 12.7，nvcc 12.4。D 盘余 104 GiB。GitHub/API/PyPI HEAD 200，可本地安装。git init -b main。

B0 见 78e1e93 和 source_review.md。B1 uv pip install --no-build-isolation -e ".[dev]"，pip check 正常。python scripts/download_data.py，python -m pytest -q 3 passed。依次 python scripts/train_autoencoder.py、python scripts/export_models.py、python scripts/functional.py。experiments/raw_results/b1 保留日志、manifest 和 2785 点结果。PowerShell 对 stderr 的 NativeCommandError 包装包含 INFO 与旧导出器警告，导出及 checker 实际通过。F1 0.42735，召回 25/33，误报 59。锁定参数，不根据 04 调参。

B2 先 python scripts/freeze_baseline.py 固定 v1 的模型输出与性能，python -m pytest -q --timing-gate 首轮 83 passed。加入隔离故障后 104 passed（experiments/raw_results/b2/check.json）。功能 fixture 54 次数据加载与预处理，54 次会话加载，evaluate 处理 203020 个窗口（含重复）。B2 不复用。

B3 复用与诊断首轮 125 passed，python scripts/reproduce_failure.py --case F11 成功。补充回归边界、缓存首次使用保护后 python -m pytest tests/unit tests/integration -q 得 27 passed。正式实验使用 python scripts/run_experiments.py --out experiments/p0 --timing-gate。

EXP01–08 全部完成。B3 131 passed，独立计时进程另 10 passed，初始报告在 experiments/p0。加入真实候选发布检查。显式 --config 的已有路径触发 pytest 早期参数错误，已将 tests/conftest.py 移至根并复跑。bbce116 的 python scripts/run_tests.py --prepare 得 142 passed，2 条 legacy ONNX 弃用警告，行覆盖 97.82%，分支 93.69%。确认 XML、JSON 计数与 HTML 文件。git archive bbce116 解包到 .research/repro，新建独立 .venv，uv pip install --offline -r requirements.txt 后安装 editable，pip check 正常，python scripts/run_tests.py --prepare --smoke 从头下载重训，15 passed，manifest 与两模型 SHA 完全一致。ruff check / format 检查通过。GitHub Actions 仅配置，本地未 push。

P1/P2 · e22f5cb 运行 python scripts/optimize_ort.py --out experiments/ort。保留 ORT profile、三轮全数据与未通过 FP32 等价检查的 QDQ 结果。视觉数据直连域名证书错误，使用官方 S3 路径且保持 TLS 校验，按 ZIP 目录仅读取所需区间。官方 release 经 urllib 取得，weights_only + strict。uv pip install --offline --no-build-isolation -e ".[dev,vision]"，python scripts/prepare_vision.py，fc20306 的 vision_tests 14 passed；EON 复跑 142 passed。0a89360 对应 MSVC 19.40 和 ORT SDK，python scripts/build_cpp.py 编译，cpp_tests 4 passed。完整命令与数据见 extensions.md。Docker 守护进程管道不存在，Dockerfile 未构建。未执行远程 Actions、TensorRT、GPU 优化或板卡测试。

## 2026-12-25 第一阶段交接

已补充[第一阶段交接文档](v1_handoff.md)，记录源码调用、学习注释、历史证据、环境、复现命令、许可和本地制品。上文 Git 与工具检查结论对应 12 月 15 日。交接开始时 `v1-stud` 工作区干净，HEAD 为 `917a20a`，比 `v1.0`（`148e887`）多一个学习提交，包含窗口参数校验和本机 CMake 路径设置。保留原有注释与修改。

- 本机 `reports/review-20261225-105907/` 的记录均标记 `148e887`。常规 EON 142 项通过，严格性能门禁三轮依次为 9 通过 1 失败、8 通过 2 失败、10 通过。前两轮有 P95 超限，原因未确定。原始文件留在本机，未替换 12 月 15 日归档或冻结基线。
- 本次核对 EON 数据、两后端模型、基线 JSON 与 NPZ、视觉权重及 ONNX 摘要，均与对应记录一致。`pip check` 和 `ruff check --no-cache` 通过。`ruff format --check --no-cache` 提示 6 个学习注释文件需要格式化，未改写。
- 本次只新建交接文档并追加本节。未重训、运行 pytest、重做实验或构建，未对 `917a20a` 作新的全套验收。未提交或推送，第二阶段等待新任务书。

## 2026-12-25 第二阶段本机验收

在独立 v2-dev 分支完成 YOLOX-Nano GPU 多后端、量化、C++ 异步回放及 EXP11–23。本次全套 EON 144、CPU 视觉 17、ORT C++ 4、V2 36 项通过。独立精度门禁拒绝两种全卷积 INT8，性能复测保留 1 项失败、5 项不确定。V1 冻结基线与学习分支保留。详见[第二阶段进度](v2_progress.md)和[验收表](v2_experimental_results.md)。
