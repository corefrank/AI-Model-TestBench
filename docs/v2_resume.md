# AI Model TestBench · 四个岗位版本

这是一份可核验的项目草稿。用户定义问题、硬件、验收要求和学习范围。Codex 在本机完成实现、调试与实验。下文量化结果属于项目，**只在亲自复现和修改相应模块后把具体动作写入个人职责**。未核实的技能和本人未做的工作应删去。无生产部署、机器人、板卡或团队交付经历。参见[贡献边界](contributions.md)。

## A · AI 模型部署与推理优化

**项目介绍**　在 RTX 4070 Laptop 上部署 YOLOX-Nano，比较模型精度、GPU 计算和返回检测框的实际耗时，筛选可用的优化。

**技术栈**　PyTorch、ONNX、TensorRT 10.8、C++17、CUDA Runtime、Nsight Systems。

**个人职责**　界定以检测框为交付边界的对照实验，要求同时报告性能与准确性。建议亲自完成一次引擎缓存失效验证和一次错误定位，再描述自己承担的实现。

**技术亮点**

- [A1] 同一模型 C++ 混合 FP16 相对 FP32，plan 缩小 30.72%，三轮整帧 P95 从 6.70 降至 5.90 ms，100 张验证图上同一 plan 的 Python mAP 从 .34542 到 .34552。
- [A2] 以逐帧申请为对照，复用成对的页锁定和设备缓冲，每轮主机与设备申请各从 460 次降至 2 次，C++ P95 降 18.88%。峰值显存未下降。
- [A3] 拒绝两种全 Conv INT8 方案。在 8 张训练图上追踪 113 个卷积输出，改为 24 个颈部卷积后，100 张 mAP 从全卷积 MinMax 的 .00670 恢复至 .34189，仍低于 FP32。
- [A4] 用 Event 与整帧墙钟核对同一优化。Python FP16 驻留段从 3.19 降至 2.56 ms，应用 P95 却从 10.07 增至 18.80 ms。

## B · 具身智能与视觉感知部署

**项目介绍**　用本地图像序列与 MJPG 视频验证检测流水线在连续输入和过载下的延迟、丢帧和结果对应关系。

**技术栈**　C++17、OpenCV、TensorRT、CUDA Stream、Future / Promise。

**个人职责**　定义感知任务的回放、丢帧和长测验收范围。个人实操建议从改写队列满载用例、解释三种负载的延迟分布开始。

**技术亮点**

- [B1] 对相同 JPEG 序列做三轮无损回放，串行到双工作线程吞吐 114.98 → 224.55 FPS，P95 增加约 0.89 ms。
- [B2] 30 FPS 本地 MJPG 解码完成 120/120 帧，P95 12.97 ms。独立 15 分钟图像回放完成 26,969/27,030 帧，6.42% 完成帧超过 33.33 ms。
- [B3] 模拟 100 FPS 过载时，拒绝新帧策略的队列容量从 1 增至 12，丢帧率从 67.22% 降至 61.11%，P95 从 67.15 升至 411.34 ms。
- [B4] 通过 3 个交错用例暴露共享缩放比例问题。按帧携带几何信息后，43 组图像运行中 36,460 个完成帧无检测结果错位。

## C · AI Infra 与推理运行时

**项目介绍**　将设备、精度与 I/O 绑定从检测任务分离，验证资源所有权、异步提交、背压和跨流调度。

**技术栈**　Python、ONNX Runtime CUDA EP、C++17、TensorRT、CUDA Event、Nsight Systems。

**个人职责**　限定可复现部署的设备边界、资源管理和异常验收要求。建议独立写出简化消费者，复核关停时每一个 future 的结局。

**技术亮点**

- [C1] 在禁用 CPU 回退的会话中核对 2,630 个带 provider 的 ORT 事件。普通 run 到预分配 GPU 双端绑定，整帧 P95 从 9.68 降至 9.34 ms。
- [C2] 使用独立上下文和双槽缓冲，首轮时间线中拷贝与计算交集从串行 0 增至 3.450 ms，并发 kernel 区间达到 26.572 ms。
- [C3] 在每轮 400 帧无损负载中，单工作线程到双线程平均等待从 5.15 降至 0.13 ms，P95 从 19.10 降至 11.88 ms。
- [C4] 队列独立测试每次执行 25 轮关停和重建。每轮在任务抛错后继续验证 100 个正常 future，另覆盖取消、拒绝和超时。

## D · AI 自动化测试平台

**项目介绍**　延续 V1 通信时序 CPU 回归，增加视觉模型 CPU、GPU、语言与精度差分，分开判定部署等价性、业务质量和性能。

**技术栈**　pytest、pytest-html、pytest-cov、PyTorch、ORT、TensorRT、COCOeval、CMake。

**个人职责**　定义 V1 复用边界、故障检出和门禁要求。建议亲自重放 F11，并为一种新增输入异常实现失败包和正常对照。

**技术亮点**

- [D1] V1 受控缺陷从基础检查 10/18 提升到 18/18，正常对照误拦 0/3。本次 EON 144 项通过，原 Python 包行覆盖 97.71%。
- [D2] 100 张图对照同一 FP32 引擎，Python/C++ 原始输入输出最大绝对差为 0，775 个检测框全部配对。
- [D3] V2 套件 36 项通过，隔离注入 5/5 检出，每项复现两次，正常对照无误报。独立精度扫描拒绝两项全卷积量化候选。
- [D4] 17 条执行路径各三轮基线和三轮复测，保留 102 组测量。配对 P95 门禁 11 项通过、5 项不确定、1 项失败，能追溯到逐帧原始值。

## 证据索引

命令从仓库根执行，GPU 命令的 python 指 `.venv-gpu`。先读[安装](v2_environment.md)、[完整实验命令](v2_benchmark_methodology.md)和[验收表](v2_experimental_results.md)。[运行目录索引](../experiments/v2/20261225-124016-bench-43d92e/runs.json)将下列简称映射到[测量压缩包](../experiments/v2/20261225-124016-bench-43d92e/measurements.zip)中的实际目录，每组 run.json 有提交、参数和环境。测试证据见[测试归档](../experiments/v2/20261225-124016-bench-43d92e/tests.zip)。

|编号|实现与复现入口|对照和原始字段|
|---|---|---|
|A1、A3、D2|[validation](../src/testbench_vision/validation.py)，`python -m testbench_vision.validation`，`python scripts/v2_diagnose.py`，`python scripts/v2_native.py`|accuracy/quality.json 的 fp32、fp16、minmax、neck、cpp，activations 逐层结果，native/*/result.json|
|A2、A4、C1、D4|[bench](../scripts/v2_benchmark.py)，`python scripts/v2_benchmark.py bench`，再加 `--baseline` 和第一次路径|bench 每轮 cpp-allocate、cpp-pinned、fp32、fp16、ort、reuse，repeat/gate.json|
|B1–B3、C3|[main.cpp](../cpp/vision/main.cpp)，`python scripts/v2_benchmark.py pipeline`，`python -m testbench_vision.evidence`|pipeline 中 offline、stress、video 与 soak/replay 的 csv、memory.csv、result.json|
|B4|[交错测试](../vision_tests/test_interleave.py)，`python -m pytest vision_tests --config configs/yolox.yaml`，再按方法运行 [v2_report](../scripts/v2_report.py)|audit/red.json 对 cpu2/vision.json，[逐帧核对](../experiments/v2/20261225-124016-bench-43d92e/correspondence.json)|
|C1、C2|[剖析脚本](../scripts/v2_profile.py)，`python scripts/v2_profile.py`|profile/graph.json，trace0 与 trace2 的 stats，复测说明见[剖析](v2_profiling.md)|
|C4、D3|[队列](../cpp/vision/worker_test.cpp)，`build/v2/Release/worker_test.exe`，[pytest](../v2_tests/test_runtime.py)，`python -m pytest v2_tests --config configs/yolox.yaml`|正常 future 计算平方，错误任务须抛异常。[队列记录](../experiments/v2/20261225-124016-bench-43d92e/worker.txt)，gpu2/results.json 中 clean 与各注入项|
|D1|[故障测试](../tests/faults)，CPU 环境 `python scripts/run_experiments.py --timing-gate`、`python scripts/run_tests.py`|V1 [基础和增强检查](../experiments/p0/summaries/faults.csv)与[原始记录](../experiments/p0/raw_results/)，cpu2/summary.json|
