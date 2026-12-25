# AI Model TestBench V2 · 多后端模型部署、推理优化与实时验证

[English](README.md) · [20 项验收与 EXP11–23](docs/v2_experimental_results.md) · [原始记录](experiments/v2/20261225-124016-bench-43d92e/measurements.zip) · [测试报告](experiments/v2/20261225-124016-bench-43d92e/tests.zip) · [60 小时路线](docs/v2_learning_plan.md) · [简历](docs/v2_resume.md) · [面试](docs/v2_interview.md)

**模型计算加快后，应用能否更早拿到正确的检测框？** 用同一份 YOLOX-Nano、相同输入输出和检测规则，在 CPU 与笔记本 GPU 上分别测量数值、精度、整帧延迟、过载和连续运行。保留 V1 的 EON 回归平台。

[架构](docs/v2_architecture.md)以每帧独立几何信息连接预处理和解码。Python 后端只收发命名张量。C++17 主线程取图并预处理，通过有界队列和 future 交给工作线程。每个槽独占执行上下文、CUDA 流、事件和缓冲。pytest 编排用例，独立脚本记录精度、性能和失败证据。

实测 Windows 11、i7-14700HX、RTX 4070 Laptop 8 GiB、驱动 566.24、PyTorch 2.8 cu126、ORT GPU 1.23.2、TensorRT 10.8.0.43、OpenCV 4.12、MSVC 19.40。WSL2 验证 C++ 队列。

|同机实测|结论|
|---|---|
|C++ FP32 逐帧申请 → 常驻缓冲|P95 从 8.34 降至 6.76 ms，吞吐从 137.50 升至 167.73 FPS|
|C++ JPEG 串行 → 双线程双槽|无丢帧吞吐 114.98 → 224.55 FPS，P95 从 10.99 增至 11.88 ms|
|FP32 → 混合 FP16|C++ P95 从 6.70 降至 5.90 ms，独立 Python 对照从 10.07 增至 18.80 ms|
|100 张 COCO 子集|FP32、FP16、颈部 QDQ 的 mAP 为 .3454、.3455、.3419。两种全 Conv INT8 均未通过|
|15 分钟定速回放|27,030 帧中完成 26,969 帧，已完成帧有 6.42% 超过 33.33 ms|

![三轮应用延迟与吞吐，黑点为各轮值](experiments/v2/20261225-124016-bench-43d92e/bench.png)

## Windows GPU 复现

先看[第三方与数据条款](THIRD_PARTY_NOTICES.md)和[安装与版本](docs/v2_environment.md)。准备 Python 3.12 x64、VS 2022 C++、CUDA Toolkit 12.4 和 Nsight Systems，按说明将 TensorRT、OpenCV SDK 放在 `.research/v2`。在根目录执行。CPU ORT 和 GPU ORT 分开安装。已有 GPU 环境的终端只需重新执行 `. ./scripts/gpu-env.ps1`。独立导出已存在时跳过 export。

```powershell
python -m venv .venv-gpu
. ./scripts/gpu-env.ps1
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -e ".[gpu,vision,test]" "$trt/python/tensorrt-10.8.0.43-cp312-none-win_amd64.whl"
& $py -m pip check
& $py scripts/prepare_vision.py
& $py -m testbench_vision.dataset
& $py scripts/v2_build.py export
& $py scripts/v2_smoke.py
foreach ($mode in "fp16","minmax","entropy","neck") { & $py scripts/v2_build.py $mode }
```

prepare_vision 获取官方权重、标注、COCO20 并核验摘要，缺少基图时导出 opset 17。dataset 补齐 64 张训练校准图、80 张验证图。export 单独复核 ONNX 字节。smoke 构建本机 FP32 引擎并跑 CPU、CUDA、Python TensorRT 单图。只加载可信本机 plan 及其清单，换设备重建。

### C++ 构建与独立推理

```powershell
& $cm -S cpp/vision -B build/v2 -G "Visual Studio 17 2022" -A x64 "-DTRT_ROOT=$trt" "-DOpenCV_DIR=$cv"
& $cm --build build/v2 --config Debug
& $cm --build build/v2 --config Release
& (Join-Path (Split-Path $cm) ctest.exe) --test-dir build/v2 -C Release --output-on-failure

$engines = @(Get-ChildItem artifacts/v2/fp32-*.plan)
if ($engines.Count -ne 1) { throw 'Select one verified local FP32 engine for this GPU' }
$plan = $engines[0].FullName
$sha = (Get-Content ([IO.Path]::ChangeExtension($plan,'json')) -Raw | ConvertFrom-Json).sha256
$run = "reports/v2/cli-$([guid]::NewGuid().ToString('N'))"
& ./build/v2/Release/vision.exe $plan $sha image:data/coco20/000000000139.jpg $run 200 30 pinned 2 2 block 0 0
```

末行使用预解码图像，测 200 帧，每槽预热 30 次，两线程、容量 2、满队列等待、无定速和额外延时。输入还可以是每行一条路径的清单或 `video:clip.avi`。固定 30 FPS 可用 `pinned 1 2 reject 30 0`。输出目录必须新建，内含 boxes.csv、frames.csv、queue.csv。

### 测试和实验

逐条运行并检查退出码。精度命令遇到被拒绝的候选会返回 1，结果在本次目录下的 quality.json。最后一条约耗时 15 分钟。配对性能回归、生成报告与图表见[方法和命令](docs/v2_benchmark_methodology.md)。

```powershell
$r = "reports/v2/gpu-$([guid]::NewGuid().ToString('N'))"
& $py -m pytest v2_tests -q --config configs/yolox.yaml --results "$r/results.json" --failure-dir "$r/failures" --html="$r/tests.html" --self-contained-html --junitxml="$r/tests.xml"
& $py -m testbench_vision.validation
& $py scripts/v2_diagnose.py
& $py scripts/v2_profile.py
& $py scripts/v2_benchmark.py bench
& $py scripts/v2_native.py
& $py scripts/v2_benchmark.py pipeline
& $py -m testbench_vision.evidence
```

固定输入为 B1、416×416、BGR。COCO100 含原来的 20 张。剖析和长测期间有并行负载。视频由图像生成 MJPG，未接摄像头、机器人或板卡。不能外推到完整 COCO 或生产实时性。Entropy INT8 的性能复测也被拒绝。详见[量化](docs/v2_quantization.md)、[剖析](docs/v2_profiling.md)、[源码调研](docs/v2_source_review.md)、[开发进度](docs/v2_progress.md)、[贡献边界](docs/contributions.md)。

## V1 · CPU 发布归档

以下保留原发布数字，本次复测另见[验收表](docs/v2_experimental_results.md)。

[English](README.md) · [实验与局限](docs/experimental_results.md) · [岗位矩阵](docs/requirements_traceability.md) · [简历草稿](docs/resume.md) · [源码面试走读](docs/interview.md)

面向 Ericsson 791136 的个人学习项目。通过一份 YAML 和原生 pytest 管理合成通信 KPI 分类判决、模型转换、故障注入与性能回归。核心选择是把数据语义放在 Task、张量契约放在 Backend、编排和资源生命周期放在 pytest。

|已验证结果|可追溯证据|
|---|---|
|142 项通过，行覆盖 97.82%，分支 93.69%|[验收](experiments/acceptance/summary.json)|
|相同 54 项功能测试，模型加载 54→2，三轮进程耗时中位数下降 14.10%|[效率](experiments/p0/summaries/efficiency.csv)|
|受控故障检出 10/18→18/18，正常对照误拦 0/3，重放匹配 18/18|[故障表](docs/defect_reports.md)|
|2785 个时间点预测一致，最大绝对误差 1.1921e-6，F1 0.4274|[精度](experiments/p0/summaries/accuracy.csv)|

![缺陷](experiments/p0/figures/detection.png)
![效率](experiments/p0/figures/efficiency.png)

## 首次使用

在根目录用 Python 3.12。当前工作区已有 .venv 和冻结制品，可跳过安装。新检出使用 README.md 的 Windows 命令。以下命令均假设已激活环境，PowerShell 也可把 python 替换为 .\.venv\Scripts\python.exe。首次下载前阅读 [数据条款](THIRD_PARTY_NOTICES.md)。仓库不分发数据、输入包或权重。

```powershell
python scripts/run_tests.py --prepare
```

首次准备顺序如下。已有制品时直接运行普通测试，避免重训和误更新基线。离线可用 python scripts/download_data.py --source 跟本地官方 CSV 路径。下载和本地来源均核对固定 SHA。

```powershell
python scripts/download_data.py
python scripts/train_autoencoder.py
python scripts/export_models.py
python scripts/functional.py
python scripts/freeze_baseline.py
```

## 日常验证

```powershell
python scripts/run_tests.py
python -m pytest --config configs/eon.yaml -m smoke -v
python -m pytest tests/model -m "accuracy or parity or robustness"
python -m pytest tests/model -m "performance or regression" --timing-gate
python -m pytest tests/faults -v --failure-dir reports/replay-F11-NEW
python scripts/reproduce_failure.py --root reports/replay-F11-NEW --case F11
python scripts/run_experiments.py --timing-gate
ruff check conftest.py src tests scripts
```

run_tests.py 在每次新建的 `reports/<run-id>/` 中生成 eon.html、eon.xml、results.json、coverage/index.html。直接 pytest 默认也按 UUID 隔离 results.json 与失败包。每次重放时将上面两处 replay-F11-NEW 换为同一个新目录。--isolated 切换逐例构造。--timing-gate 仅用于相近硬件和负载的本地环境。scripts/run_experiments.py 以默认配置执行 EXP01–08，写入 experiments/runs/时间戳，按轮保存命令、日志和计时。scripts/summarize.py 后跟本次实验目录可单独重建图表。

## 回归规则

默认读取 artifacts/models/conv1d/v1/manifest.json 和 artifacts/baselines/v1.json 及同名 npz。正式回归不加 --prepare。新版本需复制 configs/eon.yaml 并修改 version，保留 baseline。对新配置依次用训练、导出脚本的 --config 参数，再 python -m pytest tests/model --config 新配置路径 -m regression。冻结脚本拒绝覆盖已有基线。模型缺失、制品哈希异常、错误设备和基线缺失均不能静默放行。

[架构](docs/architecture.md) · [测试计划](docs/test_plan.md) · [用例](docs/test_cases.md) · [调研](docs/source_review.md) · [贡献](docs/contributions.md) · [进展](docs/progress.md)

当前结果限合成 KPI A，33 个正例、59 个误报。单机 CPU 串行运行。旧 ONNX 导出器有弃用警告。远程 Actions 未执行。未证明生产网络、团队经历或端侧板卡效果。

## 可选扩展

[视觉、量化、C++ 命令与结果](docs/extensions.md)。固定 COCO 20 张子集上视觉 14 项通过，新增 C++ 4 项通过。YOLOX 代码包含 Apache-2.0 组件。INT8 QDQ 有 4 个判决变化且体积增加，保留 FP32。Dockerfile 供 docker build -t ai-model-testbench . 和 docker run --rm ai-model-testbench 使用，本机 Docker 守护进程未启动，容器尚未验证。
