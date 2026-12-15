# 可选扩展 · EXP09 / EXP10

![CPU 扩展实验](../experiments/extensions.png)

橙点为单轮，柱高为三轮中位。各实验在不同时间运行，绝对延迟受系统负载影响，按同一实验内比较。

## EXP09 · 两类任务共用推理与报告

```powershell
python -m pip install -e ".[dev,vision]"
python scripts/prepare_vision.py
python -m pytest vision_tests --config configs/yolox.yaml --html=reports/vision.html --self-contained-html --junitxml=reports/vision.xml --results reports/vision.json -q
python -m pytest tests --config configs/eon.yaml --results reports/eon-regression.json -q
```

[模型清单](../experiments/vision/manifest.json) · [样本哈希](../configs/coco20.json) · [逐测试结果](../experiments/vision/results.json) · [准确性](../experiments/vision/accuracy.csv) · [延迟](../experiments/vision/timing.csv) · [EON 复验](../experiments/vision/eon-regression.json)

官方 YOLOX-Nano 0.1.1rc0。固定下载后校验哈希。COCO val2017 标注按 image_id 数值升序的前 20 张，不按类别、大小或检测效果筛选。官方 ZIP 仅按字节范围读取 val instances 条目并校验解压后 SHA。若上游重新打包需重新审计偏移与哈希。只下载这 20 张原图。COCOeval bbox 的 mAP 为 IoU 0.50 到 0.95、步长 0.05，另报 IoU=0.5 时忽略 crowd 等 ignore 项后的微平均精确率与召回率。未出现的类不计入 AP。此小样本仅用于接入验证。

ObjectDetectionTask 使用 OpenCV BGR，最长边缩放至 416，右下填 114，不除以 255。输入 [1,3,416,416]，输出 [1,3549,85]。按步长 8/16/32 解码中心与宽高，恢复原坐标，每格取最高类别，objectness 乘类别概率后阈值 0.1，类别无关 NMS 0.45。固定 batch 1，ratio 是上次预处理结果，仅作串行调用。比较原始预测 atol/rtol 1e-3 和 mAP 差 ≤0.005。

两端 mAP 0.371818，AP50 0.580028，P50（此处指 IoU 0.50 的精确率）0.55705、召回 0.58451。原始输出最大绝对差 0.00020826。模糊核 7、亮度乘 0.6、像素高斯噪声 σ=15、先减半再恢复分辨率时 mAP 分别为 0.33124、0.38828、0.35795、0.34296。变暗后小幅上升不代表通用改进。

图像 139 已解码到内存，单线程，每轮 5 次预热、30 次计时、3 轮。PyTorch/ORT 端到端 P95 中位 41.03/22.11 ms，范围 40.25–41.57 / 21.33–22.79，吞吐中位 26.30/49.17 图每秒，含预处理、推理和框后处理，不含文件 IO。单张重复压测，不能代表摄像头流。

git diff --stat ericsson-p0..vision-extension-v1 -- src conftest.py tests vision_tests 可复查。原 src/ai_model_testbench 与 tests 均改动 0 个文件。共享测试入口只改根 conftest.py 1 个文件（+21/−3），另增视觉包、配置、准备脚本、专用用例和可选依赖。14 条新测试复用 hooks、参数化、后端、比较器或计时器，未原样重跑任何 EON 业务断言作为视觉断言。五类检查复用测试机制，不能将 14 条全部称作零改动用例。原 142 项 EON 全通过。

## EXP10 · ORT 性能与精度

运行 python scripts/optimize_ort.py。默认新建时间戳目录。原实验使用 --out experiments/ort。原始记录见 [环境与 profile 汇总](../experiments/ort/metadata.json)、[三轮结果](../experiments/ort/results.csv) 和同目录逐轮 JSON、ORT 事件文件。独立 profile 运行 25 次，观察到 FP32 的 Slice、FusedConv、Mul 等开销。比较关闭图优化、开启全优化、改为两线程、静态 per-channel INT8 QDQ。定标使用训练前 21 天全部 1921 个正常窗口，未用测试数据。只指定 Conv/Gemm，保留 FP32 输入输出和转置卷积；profile 实见 QLinearConv、QGemm 和量化转换。ORT 发出量化预处理建议，未额外做图预处理。

|batch 1|文件 B|E2E P95 中位 ms（范围）|窗口/s 中位|RSS MiB 中位|F1|AP|
|---|---:|---:|---:|---:|---:|---:|
|FP32 关闭优化|16636|0.524 (0.515–0.640)|3708|398.68|0.42735|0.48203|
|FP32 全优化|16636|0.669 (0.473–0.988)|2878|398.68|0.42735|0.48203|
|FP32 全优化 2 线程|16636|0.540 (0.506–0.809)|3064|398.64|0.42735|0.48203|
|QDQ 混合|19728|0.649 (0.612–0.874)|3231|398.62|0.42735|0.47906|

本轮后台还有下载任务，时延明显不同于 EXP05。图融合与额外线程可能摊薄计算成本，也可能被小张量和同步开销抵消。三轮区间有重叠，无法得出稳定提速结论。QDQ 最大绝对差 0.1291，判决一致 99.8564%，4 个点变化，F1 相同仍未过 FP32 等价预算。图节点与参数开销使文件增大约 18.6%。保留 FP32。量化制品仅用于实验，临时目录结束时清理。汇总图可运行 python scripts/summarize_extensions.py 从固定证据再生成。

## C++ 一致性

Windows x64，Visual Studio 2022 C++、CMake 3.28.3、ORT 1.23.2。先准备 EON。执行 python scripts/build_cpp.py，再运行 python -m pytest cpp_tests -q --results reports/cpp.json。SDK 从 Microsoft 官方 GitHub Release 下载并核对 SHA。cpp/main.cpp 从 Session 读取单输入/输出名称和动态窗口维，拒绝不完整 float32 缓冲。测试传递已标准化的二进制文件，调用 Release 可执行文件并用同一比较器检查结果。批量 1、32、2785 下 Python ORT 与 C++ ORT 最大误差均为 0，判决全部一致。含残缺输入拒绝在内 [4 项通过](../experiments/cpp/results.json)。不包含跨进程性能主张或端侧板卡部署。
