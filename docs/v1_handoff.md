# AI Model TestBench 第一阶段交接

交接日为 2026-12-25（上海时间），工作目录为 `D:\1_An_NOTE_selftraining\AI_Model_TestBench`。从当前 `v1-stud` 分支接续，先读 [AGENTS.md](../AGENTS.md)、本页和[开发记录](progress.md)。第二阶段范围等新任务书确定。

**接手结论**　CPU 主流程已验收，视觉、ORT 优化实验和 Windows C++ 对照均有独立证据。本机 EON 数据、模型和冻结基线仍可配套使用。近期严格延迟门禁三次有两次失败。正式验收、近期复测和当前学习提交是三个不同的时间点，不能互相代替。

## 1. 原目标与完成范围

围绕 Ericsson 791136 的 AI 模型测试平台需求，验证一个模型从训练、导出到替换推理后端或版本后，数据、数值、业务决策、性能和失败诊断是否可重复检查。范围依据[开发计划](development_plan.md)和[需求追踪](requirements_traceability.md)。

| 范围 | 第一阶段实际交付 | 证据边界 |
|---|---|---|
| P0 必交 | Ericsson EON 时序任务、自训 1D CNN、PyTorch 与 ONNX Runtime（ORT）CPU 推理、YAML 驱动 pytest、回归门禁、故障注入与重放、分组实验和报告 | 完成 B0–B3 与 EXP01–08。只覆盖指定合成数据和受控缺陷 |
| P1 扩展 | YOLOX-Nano 检测任务、两后端对照、图优化与线程实验、静态 QDQ 量化验证 | EXP09–10 有记录。量化候选未达到 FP32 等价要求 |
| 条件扩展 | Windows C++17 调用 ORT，核对 EON 输出 | 通过文件交换张量。GPU、TensorRT、板卡、远端部署没有验收 |

## 2. 工作树与学习注释

交接前 `git status --short --branch --untracked-files=all` 仅显示 `## v1-stud...origin/v1-stud`，无暂存、未暂存或非忽略的未跟踪文件。按本地远端引用，`HEAD...origin/v1-stud` 左右计数均为 0，未执行 fetch 或 push。

- 当前 HEAD 为 `917a20a40cc23b5ff61ed42f448ce6e8faac9e12`（2026-12-25，添加源码学习注释）。`main`、本地 `origin/main` 和 `v1.0` 均指向 `148e887d0cb90854e63e8dfa02ea55f6dbcefe0e`，落后学习分支一个提交。
- 本次交接仅追加 `docs/progress.md`、新建 `docs/v1_handoff.md`，两份文档留在工作区，未暂存、未提交。后续会话请重新检查状态，保留已有文件、忽略目录和修改。
- 本地标签按里程碑排列如下。`baseline-upstream` 标记本仓库保存的原版复现实验，第三方版本另见第 10 节。

| 标签 | 提交 | 标签 | 提交 |
|---|---|---|---|
| `baseline-upstream` | `78e1e93` | `baseline-functional` | `d050180` |
| `test-platform-v1` | `e8f1255` | `optimized-test-platform-v1` | `15d8365` |
| `ericsson-p0` | `6004aae` | `vision-extension-v1` | `fc20306` |
| `inference-optimization-v1` | `bf619e9` | `v1.0` | `148e887` |

`git diff --stat v1.0..HEAD` 涉及 7 个文件，增加 406 行、删除 74 行。学习内容已提交，保留中文行注释、文档字符串和多行学习笔记，避免批量格式化。阅读顺序建议如下。

| 文件 | 学习内容及需留意的行为 |
|---|---|
| [run_tests.py](../scripts/run_tests.py)、[export_models.py](../scripts/export_models.py) | argparse、子进程、准备制品和导出入口 |
| [eon.py](../src/ai_model_testbench/eon.py)、[training.py](../src/ai_model_testbench/training.py) | pandas 时间与标签、分区、标准化、误报率、确定性训练、Adam 和末段损失加权 |
| [registry.py](../src/ai_model_testbench/registry.py) | mask buffer、权重安全加载与导出。此提交还新增了构造器检查，窗口小于 8 或非 4 的倍数会抛错。YAML 校验更严，要求 12–336 且为 4 的倍数 |
| [backends.py](../src/ai_model_testbench/backends.py) | 抽象基类、命名张量、上下文管理、只读数组拷贝和执行提供程序。笔记中的设备举例不代表实际启用 |
| [.vscode/settings.json](../.vscode/settings.json) | CMake 源目录为当前机器的绝对路径，迁移时需留意 |

## 3. 目录和核心调用关系

| 位置 | 职责 |
|---|---|
| [pyproject.toml](../pyproject.toml)、[requirements.txt](../requirements.txt)、[configs/](../configs/) | 包与依赖、pytest 标记、`eon.yaml`、`yolox.yaml`、`coco20.json` |
| [scripts/](../scripts/)、[src/ai_model_testbench/](../src/ai_model_testbench/) | 命令入口和核心 Python 包，采用 src 布局 |
| [conftest.py](../conftest.py)、[tests/](../tests/) | 仓库根级 pytest 钩子，以及 unit、integration、model、faults 四组 |
| [src/testbench_vision/](../src/testbench_vision/)、[vision_tests/](../vision_tests/) | 视觉制品、检测任务、改编网络和独立测试 |
| [cpp/](../cpp/)、[cpp_tests/](../cpp_tests/) | CMakeLists.txt、main.cpp 和跨语言对照 |
| [experiments/](../experiments/)、[docs/](./) | 已跟踪原始结果、汇总、图、设计与复现说明。运行所需的本机文件另见第 11 节 |
| [.github/workflows/ci.yml](../.github/workflows/ci.yml)、[Dockerfile](../Dockerfile) | 持续集成和容器定义，实际执行范围见第 7 节 |

**从入口跟到结果**

1. `scripts/download_data.py` 校验数据。`scripts/train_autoencoder.py → cli.config → config.load_config → training.train`，调用 `eon.py` 切分和构窗，`registry.Autoencoder → Registry.save` 写权重和清单。`scripts/export_models.py → Registry.export` 从核验后的权重导出 ONNX 并检查模型。
2. `scripts/functional.py` 或 pytest 的模型用例从 `Registry.metadata` 取得参数。`tasks.AnomalyDetectionTask` 加载数据、生成测试输入、预处理，`backends.backend` 创建会话执行推理，任务层后处理并评估，`compare.py` 对照张量与决策。视觉用 `VisionRegistry` 和 `ObjectDetectionTask` 接入同一后端接口。
3. `scripts/run_tests.py` 启动 pytest。根 `conftest.py` 注册配置和输出选项，按套件、后端、批量、线程、扰动和后端对参数化。`cache.Pool.use` 复用会话资源，`resources.py` 提供用例视图。`pytest_runtest_makereport` 和 `pytest_sessionfinish` 汇集结果，`report.py` 写 JSON，插件生成 HTML、JUnit XML 和覆盖率。
4. `scripts/freeze_baseline.py → evaluation.freeze → snapshot` 保存各后端参考输出、指标与计时。`tests/model/test_validation.py → evaluation.check_version → compare.py / quality.regression` 核对兼容性、摘要和门限。`benchmark.measure` 分段计时。`perturb.py` 生成扰动。
5. `tests/faults → faults.py → diagnostics.py` 隔离注入、记录输入摘要、阶段、异常和分类。`scripts/reproduce_failure.py → diagnostics.replay` 按配置与种子重新生成受控故障并核对记录。`scripts/run_experiments.py` 编排多进程对照并调用 `summarize.py` 汇总。

## 4. 模型、后端和测试契约

- **EON**　`EON1-Cell-U.csv` 为 15 分钟粒度合成序列，8544 行、21 列，A–J 中本版只用 KPI A，标签 ±1 均计异常。2023 年 2 月前 21 天训练（2016 点、1921 窗），后 7 天校准（672 点、577 窗）。3 月与 4 月存在重复子序列，排除 3 月。4 月独立测试（2880 点、2785 窗），用窗口末点标签。
- **conv1d/v1**　窗口 96，掩蔽末 8 点，卷积编码至 12 维，转置卷积重建。末段在基础损失上额外加权。种子 791136，Adam，24 轮，训练批量 64，学习率 0.003。冻结训练均值 3399.156746、标准差 2176.618789，标准化后末点残差平方超过校准 P98（1.4281003475）判异常。`kpi → reconstruction` 均为 FP32 `[B,1,96]`，ONNX opset 17，动态批量。
- **后端**　`PyTorchBackend` 和 `ONNXRuntimeBackend` 共用 `dict[str, np.ndarray]`，检查名称、类型、形状和有限值，管理加载、预热、推理、关闭。只用 CPU，ORT 指定 `CPUExecutionProvider` 并禁用回退。两个实际模型各有一个输入和一个输出。
- **YOLOX-Nano**　官方 `0.1.1rc0` 权重。BGR 图像等比例缩放至 416，右侧和下方填 114。`images [1,3,416,416] → predictions [1,3549,85]`。步长 8/16/32，分数阈值 0.1，类别无关 NMS 0.45，COCOeval bbox 评估。固定批量 1、串行处理。
- **pytest**　默认收集 `tests/`。EON 包含 smoke、accuracy、parity、robustness、performance、regression，另有单元、集成与故障测试。缺失、连续缺口、噪声、漂移、极值和长度共 18 档，双后端分别验证。`tests/integration/test_release.py` 验证门禁拒绝真实训练一轮的临时候选。视觉和 C++ 需单独指定目录。

## 5. 已验证结果与原始证据

以下均为历史记录。先查各轮命令、日志和逐用例 JSON，再看 [P0 结果解读](experimental_results.md)、[缺陷清单](defect_reports.md)和[扩展实验](extensions.md)。不同时间、进程、机器负载下的绝对耗时分开报告。

### 2026-12-15 已纳入 Git 的实验

| 阶段 | 观察结果 | 可追溯文件 |
|---|---|---|
| B0 原版对照 | 原版 synthetic 23 项通过，缺失基线仍返回 0，记录为后续门禁设计的依据 | [b0.log](../experiments/raw_results/b0/b0.log)、[bench.json](../experiments/raw_results/b0/bench.json) |
| B1 / B2 | 自训和导出后完成 2785 点推理。冻结 v1 参考，B2 加入隔离故障后 104 项通过 | [训练](../experiments/raw_results/b1/train.log)、[导出](../experiments/raw_results/b1/export.log)、[功能](../experiments/raw_results/b1/functional.json)、[检查](../experiments/raw_results/b2/check.json)、[参考](../experiments/raw_results/b2/v1.json) |
| B3 初次正式实验 | `15d8365` 的全套 131 项通过，独立计时进程另跑 10 项，计时用例与全套有重合 | [full.json](../experiments/p0/raw_results/full.json)、[timing.json](../experiments/p0/raw_results/timing.json)、[当时配置](../experiments/p0/raw_results/config.yaml) |
| EXP01 / 02 | 四进程分套件共 18.863 s（一次）。同一组 54 项、累计 203020 个含重复评估窗口，逐例隔离与会话复用配对 3 轮。模型加载 54→2，基础数据读取和建窗各 54→1，另有 40 次扰动或前缀处理。pytest 中位 2.946→1.839 s（下降 37.57%），进程中位 7.230→6.211 s（下降 14.10%） | [原始目录](../experiments/p0/raw_results/) 的 `split-*`、`isolated-*`、`shared-*`、`*.command.json` 和日志，[逐轮效率](../experiments/p0/summaries/efficiency.csv) |
| EXP03 / 07 | 同一批受控单故障，基础检查检出 10/18，平台 18/18，增加 44.44 个百分点。分类和重放均 18/18，正常对照误拦 0/3。只说明这批注入的覆盖情况 | [逐例记录](../experiments/p0/raw_results/full.json)、[故障](../experiments/p0/summaries/faults.csv)、[重放](../experiments/p0/summaries/replay.csv) |
| EXP04 | 33 个异常，TP 25、FP 59、FN 8。Precision 0.29762，Recall 0.75758，F1 0.42735，AP 0.48203，FPR 0.02144。两后端最大绝对误差 1.19209e-6，判决一致 2785/2785 | [准确性](../experiments/p0/summaries/accuracy.csv)、[一致性](../experiments/p0/summaries/parity.csv) |
| EXP05 / 06 | FP32、批量 1、单线程，端到端 P95 三轮中位 PyTorch 0.216505 ms、ORT 0.064915 ms。随机缺失 30% 时 F1 为 0.31579，漂移 1 个标准差时为 0.03714 | [逐轮计时](../experiments/p0/summaries/benchmark.csv)、[扰动](../experiments/p0/summaries/robustness.csv) |
| EXP08 最终 P0 验收 | `bbce116` 共 142 项通过（单元 31、集成 7、模型 64、故障 40，其中参数化 127）。仅 `ai_model_testbench` 行覆盖 762/779（97.82%），分支 193/206（93.69%）。独立解包重训后冒烟 15 项通过，两个制品摘要一致 | [命令](../experiments/acceptance/command.json)、[日志](../experiments/acceptance/pytest.log)、[汇总](../experiments/acceptance/summary.json)、[明细](../experiments/acceptance/results.json)、[覆盖率](../experiments/acceptance/coverage.json)、[重训清单](../experiments/acceptance/clean-manifest.json)、[冒烟](../experiments/acceptance/clean-smoke.json) |
| EXP09 视觉 | 14 项通过，另复验 EON 142 项。COCO val2017 按 ID 排序前 20 张，两端 mAP 0.371818，AP50 0.58003。图 139 单图重复，预热 5、采样 30、重复 3 轮，P95 中位依次为 41.03 和 22.11 ms | [视觉明细](../experiments/vision/results.json)、[精度](../experiments/vision/accuracy.csv)、[计时](../experiments/vision/timing.csv)、[EON 复验](../experiments/vision/eon-regression.json) |
| EXP10 ORT | 图优化、线程和 FP32 对照。仅用训练区 1921 窗定标 Conv/Gemm 的混合 INT8 QDQ。文件 16636→19728 字节，最大绝对误差 0.1291，4 点判决变化。F1 相同，张量等价未通过，未观察到稳定提速，保留 FP32 | [环境及 profile](../experiments/ort/metadata.json)、[结果](../experiments/ort/results.csv)、[日志](../experiments/ort/run.log) 和同目录逐轮 JSON |
| C++ | Python ORT 与 C++ ORT 在批量 1、32、2785 下最大绝对误差均为 0。含残缺输入拒绝，共 4 项通过 | [构建日志](../experiments/cpp/build.log)、[明细](../experiments/cpp/results.json) |

142、14、4 为独立套件的历史通过数。重复跑的回归、冒烟和独立计时不能累加成新增用例。初期命令行解析问题保留在 [initial-cli-error.log](../experiments/acceptance/initial-cli-error.log)，已通过将 conftest 放在仓库根目录解决。

### 2026-12-25 本机复测，未纳入 Git

目录为 `reports/review-20261225-105907/`。四份 JSON 的 `environment.commit` 均为 `148e887`，早于学习提交。`eon.json` 为常规 EON 142 项通过，另有 `eon.html`、`eon.xml`。这次未测覆盖率，不能据此证明 `917a20a` 的完整验收状态。

严格门禁用 `-m "performance or regression" --timing-gate`。冻结值来自 [B2 v1.json](../experiments/raw_results/b2/v1.json)，单线程、批量 1 的端到端 P95 中位，允许相对增长 100%。此处与 EXP05 分属不同采样。

| 记录 | PyTorch P95（ms） | ORT P95（ms） | 结果 |
|---|---:|---:|---|
| 冻结值 / 上限 | 0.326985 / 0.653970 | 0.075610 / 0.151220 | 分后端判断 |
| `timing.json` | 1.117500 | 0.094340 | 9 通过，PyTorch 超限 |
| `timing-2.json` | 1.446865 | 0.370180 | 8 通过，两端超限 |
| `timing-3.json` | 0.282360 | 0.070720 | 10 通过 |

失败记录另见同目录 `timing-failures/` 和 `timing-failures-2/`。波动原因未确定，保留三轮，不以最后一轮代替整个结果。`reports/results.json` 当前没有测试条目，引用验收请用上表的归档文件。

## 6. 本机环境快照

2026-12-25 在本工作目录检查。解释器以 `.venv\Scripts\python.exe` 为准，安装声明见 `pyproject.toml`（项目 1.0.0，Python ≥3.11 且 <3.14）。以下是本机实测版本，不能直接外推到其他平台。

| 项目 | 版本与可用性 |
|---|---|
| 平台 | Windows 11 x64，build 26300，Intel Core i7-14700HX，20 核 28 线程，内存约 16 GiB |
| 工具 | 系统 Python 3.12.4，项目 CPython 3.12.16 x64，pip 26.3.1，uv 0.13.7，Git 2.46.2.windows.1。虚拟环境 `pip check` 通过 |
| 模型 | PyTorch 2.8.0+cpu，torchvision 0.23.0，ONNX 1.19.1，onnxruntime 1.23.2。可枚举 AzureExecutionProvider、CPUExecutionProvider，项目只选 CPU |
| 数值与视觉 | NumPy 2.2.6，pandas 2.3.3，scikit-learn 1.7.2，PyYAML 6.0.3，psutil 7.1.3，matplotlib 3.10.7，opencv-python-headless 4.12.0.88，pycocotools 2.0.10 |
| 测试 | pytest 8.4.2，pytest-html 4.1.1，pytest-cov 7.0.0，coverage 7.18.0，Ruff 0.14.5 |
| GPU / CUDA | RTX 4070 Laptop GPU，8188 MiB，驱动 566.24。`nvidia-smi` 显示驱动支持 CUDA 12.7，`nvcc` 工具包 V12.4.99。`torch.version.cuda` 为 None，`torch.cuda.is_available()` 为 False，ORT 未列出 CUDA 提供程序，当前环境未安装 TensorRT |
| C++ | Visual Studio 2022，C++17，MSVC cl 19.40.33812.0，工具集 14.40.33807，Windows SDK 10.0.22621，ORT Windows x64 SDK 1.23.2 |
| CMake | 3.28.3-msvc11，未加入当前 PATH。`scripts/build_cpp.py` 可经 vswhere 定位 `D:\visual studio\visual studio\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe` |
| 容器 | Docker 客户端 27.3.1，检查时无法连接 dockerDesktopLinuxEngine |

## 7. 已知问题与验证边界

- **性能门禁有波动。** 常规回归仍采集延迟，只有显式 `--timing-gate` 才强制相对 P95 上限。失败时 `quality.regression` 在返回逐轮数据前抛错，报告可能只保留异常中的超限值。不能据现有记录归因于某项代码或硬件，也不能据此调宽门限。
- **模型适用范围有限。** 单个合成 KPI 误报较多，对漂移敏感。视觉样本只有 20 张，单图计时不代表整个数据集。检测任务保存最近一次缩放比例，未验证并发。C++ 仅验证预处理后的 EON 张量，未测跨进程性能。
- **回归与扩展边界。** 版本比较还要求满足逐元素最大误差，独立重训即使业务指标合格也可能被拒绝。现有分派显式识别 EON 和视觉，未验证任意多输入模型、pytest-xdist 或通用线上故障重放。受控故障检出率不能外推到未知故障。
- **工具链。** 历史验收有两条旧版 ONNX 导出器弃用警告。交接时 Ruff 静态检查通过，`ruff format --check` 报第 2 节六个 Python 文件需要格式化，已原样保留。视觉下载依赖官方归档的偏移与摘要，重新打包后需要复核。
- **验证缺口。** 本次只读审查和整理文档，未在学习提交上重新训练、跑 pytest、构建或测速。CI 配置会在本地生成基线并排除性能和回归组，未核验远端运行。Docker 镜像未构建，CUDA 推理、TensorRT 和板卡未验证。

## 8. 可复用的命令

以下是按第一阶段执行记录和现有 CLI 核对的 PowerShell 命令。本次交接没有执行训练、测试或实验。均从对应仓库根目录启动，检查每条命令的退出码，失败时先保留日志。重新运行请生成新的输出目录。

### 本工作目录已有制品

先检查解释器和工作树。以下 pytest 命令把主要报告和故障记录分开保存。每次复跑先重新设置 `$out`，避免重用旧路径。

```powershell
git status --short --branch
git log -1 --oneline
$py = '.\.venv\Scripts\python.exe'
& $py -m pip check
$out = 'reports/review-' + [guid]::NewGuid().ToString('N')
New-Item -ItemType Directory -Path $out | Out-Null

# 冒烟、两后端推理对照、常规全套
& $py -m pytest tests -q -m smoke --config configs/eon.yaml --results "$out/smoke.json" --failure-dir "$out/smoke-failures"
& $py -m pytest tests/model -q -m parity --config configs/eon.yaml --results "$out/parity.json" --failure-dir "$out/parity-failures"
& $py -m pytest tests -q --config configs/eon.yaml --results "$out/eon.json" --failure-dir "$out/failures" --html="$out/eon.html" --self-contained-html --junitxml="$out/eon.xml"

# 上面的全套会生成 F11 记录，重放在该案例目录新增 replay.json
& $py scripts/reproduce_failure.py --case F11 --root "$out/failures"

# 严格 P95 单独执行，可能触发第 5 节中的超限
& $py -m pytest tests/model -q -m "performance or regression" --timing-gate --results "$out/timing.json" --failure-dir "$out/timing-failures"

# 需要视觉依赖、数据与权重，或已编译的 Windows Release 程序
& $py -m pytest vision_tests -q --config configs/yolox.yaml --results "$out/vision.json" --failure-dir "$out/vision-failures"
& $py -m pytest cpp_tests -q --results "$out/cpp.json" --failure-dir "$out/cpp-failures"
```

### 从零训练、导出和复现实验

**使用独立的新目录，保留本机 v1。** 下列步骤会写入模型、基线、构建目录或默认报告。新副本按顺序安装，先选自动准备或手动准备其中一种。自动准备依据文件是否存在来决定补齐步骤，不能修复所有制品损坏。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -m pip install -e ".[dev]"
& $py -m pip check
```

自动准备并冒烟用 `& $py scripts/run_tests.py --prepare --smoke --out reports/bootstrap`。如需完整覆盖率报告，去掉 `--smoke` 并另选输出目录。手动准备可逐步检查训练、导出、双后端推理及冻结结果。

```powershell
& $py scripts/download_data.py
& $py scripts/train_autoencoder.py
& $py scripts/export_models.py
& $py scripts/functional.py
& $py scripts/freeze_baseline.py
& $py scripts/run_tests.py --out reports/acceptance-local
```

下载脚本支持 `--source` 指定已取得的原始 CSV，仍会校验 SHA。`functional.py` 写 `reports/functional.json`。训练和导出使用默认版本目录，冻结脚本拒绝已有基线 JSON。新生成的计时基线只代表该次本机测量，不能替代历史参考。

在已完成准备的独立副本中按需执行。完整实验自动汇总，严格计时失败会使脚本中止，原始日志留在对应结果目录。

```powershell
& $py scripts/run_experiments.py
# 如需强制性能门禁，另一次运行使用下行
& $py scripts/run_experiments.py --timing-gate
& $py scripts/optimize_ort.py
& $py -m pip install -e ".[dev,vision]"
& $py scripts/prepare_vision.py
& $py scripts/build_cpp.py
```

`run_experiments.py` 和 `optimize_ort.py` 默认在 `experiments/runs/` 新建时间戳目录。前者即使传 `--out` 仍写 `reports/eon.html`、`eon.xml`、`results.json`、覆盖率和故障目录。`run_tests.py --out` 也不隔离默认故障目录和根目录 `.coverage`。不要把输出指向已归档的 `experiments/p0`、`experiments/ort` 等目录。`summarize_extensions.py` 会重新生成固定路径的图表。

## 9. 后续必须保留的约束

1. 任务层拥有数据和业务语义，后端只消费、返回命名张量，pytest 负责生命周期、参数化与报告。保留 src 布局、类型注解、显式错误及根级 conftest。兼容默认 CPU、两套 YAML、已有标记、命令行参数及独立扩展套件。
2. 训练、校准、测试隔离。不得使用 4 月数据调参，不能用测试集拟合标准化参数或量化参数。保留切分、标签、种子、输入输出名、维度、数据类型和阈值来源。任务或数据契约变化时另建版本和可追踪基线。
3. 制品缺失、损坏、来源不明、设备不可用或参考不兼容时显式失败。EON 加载已核验自训模型，视觉只用固定来源且核验通过的权重。保持 `weights_only=True`、严格加载、SHA-256、ONNX 检查，不得随机补权重或静默降级。
4. 以 [eon.yaml](../configs/eon.yaml) 和 [quality.py](../src/ai_model_testbench/quality.py) 为准。F1 ≥0.20、Recall ≥0.15，后端一致率 ≥0.999，最大绝对误差 ≤1e-5，allclose 的 atol/rtol 为 1e-5/1e-4。回归 F1 最多下降 0.03，10% 缺失时 F1 最多下降 0.05，RSS 上限 1536 MiB。保留第 5 节的相对计时门禁及失败记录，不删除失败用例或放宽门限。
5. 会话缓存键包含配置及数据、清单、模型的文件内容摘要。保持数组只读和用例隔离，保留 `--isolated` 对照，故障与临时训练不得污染正式制品。避免全局可变状态。
6. 性能记录保留设备、线程、批量、加载、冷启动、预热、前处理、核心推理、后处理、端到端、RSS 和原始采样。EON 批量 1/32、线程 1/2、预热 20、每轮 150 次、重复 3 轮，吞吐为批量 × 1000 ÷ 端到端均值（毫秒）。
7. 每次修改验证相关测试，里程碑跑全套并追加 `docs/progress.md`。记录命令、提交、环境、版本、原始数值和局限，区分本人学习、工具协助与上游工作。保留历史基线、学习注释和失败证据。未经授权不推送。

## 10. 借鉴来源和复用边界

依据仓库内的[上游审阅记录](source_review.md)、[第三方声明](../THIRD_PARTY_NOTICES.md)和[贡献说明](contributions.md)。本项目自有部分采用 [MIT](../LICENSE)。表内为固定版本简写，完整提交和链接见上述记录。项目许可证不改变第三方代码、数据、权重或图片的条件。

| 来源 | 版本与许可证 | 实际用途和边界 |
|---|---|---|
| JafarBanar/mini-ai-deploy-pipeline | `2e1cec15`，MIT | 原版单独复现 B0。借鉴后端工厂、双层比较和分段计时，P0 独立实现 |
| AKJ7/pytest-torch | `83ec4273`，MIT | 静态阅读 pytest 集成思路，未作为运行依赖或复制整套插件 |
| NVIDIA/TensorRT 的 Polygraphy | `4546aa6e`，Apache-2.0 | 参考 runner 生命周期与输出对照，未集成 TRT 或复制其源码 |
| EricssonResearch/eon | `f8a8b418`，README 和标题写 CC BY-ND 4.0，正文为 BY-NC-ND 4.0 | 沿用项目保守范围，仅限私人非商业学习，保留出处，不分发修改数据，商用或再分发前需澄清 |
| Megvii-BaseDetection/YOLOX | `6ddff482`，Apache-2.0 | `src/testbench_vision/nano/` 实际改编网络组件和推理头，保留文件头与[许可证](../src/testbench_vision/nano/LICENSE.txt)。官方 `0.1.1rc0` 权重另行下载 |
| COCO val2017 | 图像各有许可和署名 | [固定样本摘要](../configs/coco20.json)用于校验。原图和标注不入库，使用前核对官方条款及各图元数据 |
| Microsoft ONNX Runtime | SDK 1.23.2，`a83fc4d5`，MIT | Windows C++ 链接官方 SDK，二进制分发需保留 LICENSE 和 ThirdPartyNotices.txt |

## 11. 仅存在于本机的文件

`git status` 干净并不代表下列文件已备份。按 [.gitignore](../.gitignore) 和本机目录核对，克隆仓库无法恢复它们。尤其要保留当前 `artifacts/baselines/` 整套文件和 12 月 25 日的本机复测。

| 本机路径 | 内容与恢复条件 |
|---|---|
| `.venv/` | Python 解释器、editable 安装、测试和视觉依赖。仓库保存安装声明及依赖版本 |
| `.research/` | mini、pt、trt、eon、yolox 第三方工作树、下载缓存、`repro/` 独立复现目录、`ort.zip`、`onnxruntime-win-x64-1.23.2/`。不提交第三方工作树、原数据或密钥 |
| `data/EON1-Cell-U.csv`、`data/coco20/` | EON 原始文件、COCO 20 张 JPG 和 `instances_val2017.json`。按来源和摘要重新获取 |
| `artifacts/models/conv1d/v1/` | `weights.pt`、`model.onnx`、`manifest.json`。Git 只保留实验清单副本和结果 |
| `artifacts/models/yolox-nano/0.1.1rc0/` | `nano.pth`、`nano.onnx`、`manifest.json`。官方权重与导出模型均需本机准备 |
| `artifacts/baselines/` | `v1.json`、`v1.torch.json`、`v1.ort.json` 和两个 `v1.{torch,ort}.npz` 参考张量。Git 的 B2 目录仅有 JSON 等记录，缺少 NPZ 时不能直接运行原基线回归 |
| `build/Release/` | `eon_runner.exe`、`onnxruntime.dll` 及本机构建输出。迁移后按第 8 节重新构建 |
| `reports/`、`.coverage`、各类缓存 | HTML、XML、JSON、覆盖率、学习输出、`failures/F11/input.npz` 和 `failure.json`、`review-20261225-105907/`。默认 `experiments/runs/` 下的新实验也被忽略。已归档的 `experiments/` 证据另计 |

**交接时只读核验**　EON CSV、`weights.pt`、`model.onnx` 的 SHA-256 与本机清单一致，清单内容与[独立重训清单](../experiments/acceptance/clean-manifest.json)及冻结基线中的 manifest 一致。三个基线 JSON 与 Git 工作树中的 B2 对应文件逐字节一致，两个 NPZ 摘要与 `v1.json` 对应字段一致。视觉 `nano.pth`、`nano.onnx` 摘要与本机视觉清单一致。文件一致性检查不能代替重新执行测试。
