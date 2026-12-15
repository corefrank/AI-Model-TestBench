# 上游源码阅读与复现 · 2026-12-15

均用 git clone --depth=1，NVIDIA 用 --filter=blob:none --sparse 后 sparse-checkout set tools/Polygraphy。以下链接固定提交。上游工作树位于忽略的 .research，B0 标签指向本仓库的原版证据快照。

## [mini-ai-deploy-pipeline](https://github.com/JafarBanar/mini-ai-deploy-pipeline/tree/2e1cec15eaf3b47220e5ca618ae4916b8acbef95) · MIT

2e1cec15eaf3b47220e5ca618ae4916b8acbef95。src/datasets.py 的 build_train_val_datasets 同时支持 synthetic 与 CIFAR-10。train.py、export_onnx.py、accuracy_compare.py、parity_check.py 均依赖 TinyCNN，导出固定 3×32×32，只有 batch 动态。缺 checkpoint 分支打印提示并继续随机导出。parity 用随机输入和 allclose，accuracy 用 argmax 对标签。backends/base.py 定义 BackendSession Protocol，factory.py 分派 ORT/TRT/TVM，onnxruntime_backend.py 取第一个输入名并返回输出列表，能适应单个改名输入，缺命名多输入。指定 cuda 的候选包含 CPU。预处理在后端之外，但 benchmark.py 自带 CIFAR 预处理与 argmax，core/e2e 分别预热并统计分位数。_fps_from_mean 每秒批数没有乘 batch。gate_regression.py 缺基线返回 True。

tests/test_backends.py 覆盖 ORT shape 和无效后端，test_smoke 依赖导出制品。所查 tests 和 .github/workflows/ci.yml 有训练、parity、benchmark、量化矩阵和报告，未见系统性时序数据质量、鲁棒性矩阵、失败输入重放。仅就该版本检查范围而言。
[原日志](../experiments/raw_results/b0/b0.log) 含依赖、命令与退出码。OMP/MKL=1，原版 synthetic 训练两轮，23 passed，512 张准确率两端均 0.13671875，预测一致 1.0，独立 parity 最大绝对差 5.96e-8。batch 4 ORT P95 0.124445 ms。precision 参数默认 fp16 仅作记录，未做转换，不能当作半精度实测。缺失 baseline 实测 exit 0。未跑 Jetson/TRT、量化、远端 CI 或全量 CIFAR。复用工厂、双层比较、分段计时思路。分类假设散落在多入口，直接移植会保留两套数据和生命周期，故采用独立小型包重写。

## [pytest-torch](https://github.com/AKJ7/pytest-torch/tree/83ec42734af01865b8531dca62497ddab4dc327b) · MIT

83ec42734af01865b8531dca62497ddab4dc327b。以下均在 src/pytest_torch，静态阅读，未安装运行。
- plugin.py 的 pytest_generate_tests 展开 model_config、设备和 dtype，makereport 失败写 bundle。perf_baseline 和 metric_baseline 是闭包 fixture，分别接收函数及参数、模型/loader/metrics，经 PerfStore 和 check_perf/check_metrics 检查预算，可显式更新。
- suite.py ModelSuite 在子类定义时校验 checks/options，按 make_model/make_inputs 和 configs 生成用例。contract.py check_inference_contract(model,inputs) 快照状态、执行基准前向并检查有限性、eval、批次不变性等，返回 ContractReport 或抛错。specs.py assert_output_spec(output,spec) 递归检查返回绑定的维度字典。
- checkpoint.py assert_checkpoint_loads(factory,path或映射) 提取 state、处理前缀、汇总形状和键错误。parity.py assert_matches_reference 对 callable 或预计算输出断言，assert_models_agree 运行双模型并按 top1/cosine/max_abs 预算返回指标。divergence.py localize_divergence 双模型注册 forward hook，以模块名和调用序号配对激活，返回 DivergenceReport。依赖 PyTorch 模块树，不直接适配 ORT 优化图。借鉴原生 hook、契约与基线分离，未移植逐层定位。

## [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/4546aa6e9a700a7d98743252cc44ca885586b742/tools/Polygraphy) · Apache-2.0

4546aa6e9a700a7d98743252cc44ca885586b742。polygraphy/backend/base/runner.py BaseRunner 的 with 调用 activate/deactivate 与 *_impl。infer 在 active 下取 get_input_metadata，base/util.py check_inputs 核对名字、dtype、动态 shape，整数指针跳过，infer_impl 处理字典，last_inference_time 依赖子类记秒。examples/api/01_comparing_frameworks/example.py 通过 Comparator.run 顺序调用 TrtRunner/OnnxrtRunner，compare_accuracy 用 Simple/L2/余弦等比较并保存 JSON。静态阅读，未建 TRT 引擎。借鉴上下文、命名张量和共用输入，自行计时与判定业务标签。

## [Ericsson Research EON](https://github.com/EricssonResearch/eon/tree/f8a8b418ed45ff13d7ea9e0793e1bc98da3a8a5c)

f8a8b418ed45ff13d7ea9e0793e1bc98da3a8a5c。README、LICENSE、EON1-Cell-U.csv。实读 8544×21，Timestamp + A–J 各一列值和一列 Anomaly_X。合成 KPI，15 分钟/点，0 正常，+1 偏高，−1 偏低，异常连续至少四点。2023-02 官方正常训练期 2688 点，03 验证与 04 测试生成时共享子序列，完全排除 03。仅选字母首项 A 作单变量示范。未验证运营商生产泛化。许可冲突见 notices。

## [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee) · Apache-2.0 · 2026-12-15

提交 6ddff4824372906469a7fae2dc3206c7aa4bbaee。demo/ONNXRuntime/onnx_inference.py 调 yolox/data/data_augment.py::preproc 做 BGR 等比缩放、左上对齐、填充 114、CHW FP32，再调用 session.run。yolox/utils/demo_utils.py::demo_postprocess 解码三个尺度，原 demo 使用 objectness × 类别概率、还原 xyxy、multiclass_nms。默认 640 是通用 demo 设置，exps/default/yolox_nano.py 明确用 416、depth 0.33、width 0.25 和 depthwise，BN eps=1e-3。

检查 yolox/models 的 yolox.py、yolo_head.py、yolo_pafpn.py、darknet.py、network_blocks.py。直接适配后三个模块，缩减为推理所需网络，按官方推理分支重写无损失函数的 head。使用官方 release 0.1.1rc0 的 yolox_nano.pth，记录下载时 SHA 并 weights_only 严格加载。上游发布 API 无独立摘要，首次信任基于官方 HTTPS，后续固定哈希。PyTorch→ONNX checker 和双端测试见 experiments/vision。未直接跑上游可视化脚本。未验证与上游完整 COCO 报告相同。Windows 的 Android Java 文件大小写冲突不影响 Python 模块。
