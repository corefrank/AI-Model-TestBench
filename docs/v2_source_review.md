# V2 上游源码与复现

2026-12-25 在 Windows 工作树内审阅。GitHub API 限流、raw 返回 503 后，改用 WSL Git 按 SHA 浅取，用 sparse-checkout 读取目标文件。工作树留在忽略的 `.research/v2`。YOLOX 和 Polygraphy 用 V1 已有本机快照，重新核实 SHA。下列链接均指向固定版本。未执行的示例不算复现。

## [NVIDIA/TensorRT 10.8](https://github.com/NVIDIA/TensorRT/tree/64e56ab6cbe95c8220d80bc7ff10ccf61935759a) · Apache-2.0

`samples/python/introductory_parser_samples/onnx_resnet50.py` 的 build_engine_onnx 建网络、设置 1 GiB 工作区、枚举解析错误、序列化后立即反序列化。`samples/python/common.py` 引入 common_runtime.py。后者 allocate_buffers 按 I/O 类型和 profile 上界分配页锁定内存与设备内存，do_inference 绑定地址，_do_inference_base 顺序提交 H2D、execute_async_v3、D2H 并同步，free_buffers 手动释放。该路径每次返回 host，未核对 enqueue 布尔值。本地用 CUDA Python 12.6.2.post1、同一 FP32 plan 和图 139 调用原 common_runtime，和 ORT CPU 最大绝对差 0.00026905537。没有运行完整 ResNet50。

`samples/common/buffers.h` 的 BufferManager 组合 host/device buffer，按方向选择同步或异步复制。`samples/sampleOnnxMNIST/sampleOnnxMNIST.cpp` 用 buildSerializedNetwork、deserializeCudaEngine、setTensorAddress，示例未运行。`samples/trtexec/trtexec.cpp` 调 common/sampleInference.cpp 的 runInference，EnqueueExplicit 调 enqueueV3。common/sampleReporting.cpp 以 computeStart 剔除预热，用首个 H2D 起点至末次 D2H 结束计算墙钟吞吐。实际运行官方 trtexec 10.8.0.43，见 [Profiling](v2_profiling.md)。本库用显式流、复用缓冲、独立构建指纹、端到端计时及单独的驻留对照。SDK 许可另计。

## [tensorRT_Pro](https://github.com/shouxieai/tensorRT_Pro/tree/84c3f6894bfdc5d7c3c3a48044f0437936d4fb14) · MIT

`src/tensorRT/common/infer_controller.hpp` 的 Job 携带输入、附加信息、独占张量及共享 promise。commit 先 preprocess 再加锁 push 并通知，commits 按分配池容量分段。get_jobs_and_wait 用谓词等待并批量 move，stop 清空待办、回填默认输出再 join。`src/application/app_yolo/yolo.cpp` 以两倍最大批量建池，query 借用缓冲，在读取前同步预处理流，末尾 set_value。队列本身无显式容量和等待截止时间，资源池会间接限流。默认空结果难区分失败和无目标，未见通用异常回填，预处理到入队间还需考虑 stop 竞争。仅静态阅读。独立实现 worker.hpp，锁内检查关闭与容量，锁外执行，拒绝、取消和任务异常可区分。未移植其 TensorRT 封装。

## [tensorrt-cpp-api](https://github.com/cyrusbehr/tensorrt-cpp-api/tree/80091c0d9409806a9d84aea2bae34b858df967c9) · MIT

CMakeLists.txt 明确 cxx_std_20。`src/engine.cpp` 在 loadFromMemory 中选择设备、建 runtime、反序列化、建 context 并读取元数据。Impl 用独占指针逆序释放，Engine 可移动。`src/detail/execution.h/.cpp` 先检查 profile，动态引擎再设 profile 与 shape，校验输入地址，可调用预分配或临时输出路径，最后 enqueueV3。此版有 span、状态类型和插件分派。只读未构建。本项目单模型 C++17 用固定维度校验、一个引擎配独立 Slot，缓存失效放在 Python 一处处理。

## [CUDA Samples v12.4](https://github.com/NVIDIA/cuda-samples/tree/3559ca4d088e12db33d6918621cab5c998ccecf1) · BSD-3-Clause

`Samples/0_Introduction/asyncAPI/asyncAPI.cu` 以 cudaMallocHost、cudaMalloc、异步双向拷贝和事件查询区分主机调用与完成。`simpleStreams/simpleStreams.cu` 注册分页对齐内存，用四条流分片执行 kernel 和复制。进入对应快照，使用 VS x64 工具环境，`nvcc -allow-unsupported-compiler -std=c++17 -arch=sm_89 -ICommon Samples/0_Introduction/asyncAPI/asyncAPI.cu -o ../asyncAPI.exe`，替换文件名同样构建 simpleStreams。两程序实际执行，前者 GPU 11.18 ms、CPU 调用 5.81 ms，后者非流式 6.33 ms、四流 6.09 ms，单次示例，原日志 reports/v2/audit。该编译参数仅用于原样例绕过 nvcc 对 MSVC 工具集版本检查，不能据此断言完整支持。主工程用 C++ 链接 cudart，无自写 kernel。

## [Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/tree/bcfdb89af648fb2a474929591d7fd459c842f9ab) · Apache-2.0

`modelopt/onnx/quantization/quantize.py` 处理量化入口和 reader，calib_utils.py 的 CalibrationDataReader 派生实现按输入名切片，包含 RandomDataProvider 备用路径。int8.py 选择节点、减去排除项，以 ORT quantize_static 生成 per-channel QDQ，区分对称 MinMax 与 Entropy。`examples/onnx_ptq/quantize_vovnet.py` 传入 NpzCalibrationReader 及架构专属的排除项。未运行 ModelOpt 或 VoVNet。直接调用 ORT 库并独立写 reader，强制校验训练图、4 张一组收集，固定颈部诊断范围。

## [Microsoft ORT 1.23.2](https://github.com/microsoft/onnxruntime/tree/a83fc4d58cb48eb68890dd689f94f28288cf2278) · MIT

`onnxruntime/test/python/onnxruntime_test_python_iobinding.py` 的 test_bind_input_and_preallocated_output 以 OrtValue 创建 GPU 缓冲，绑定 data_ptr，同步、运行并拷回。`onnxruntime/python/onnxruntime_inference_collection.py` 包装指针与设备信息，core/session/IOBinding.cc 的 SynchronizeInputs/Outputs 调用 SyncProviders，core/providers/cuda/cuda_execution_provider.cc 对用户流和自建流分支处理。指针模式要求调用方维持所有权。本库保留 x、y 和流，拒绝错误流，另采集实际 provider 事件。

从仓库根运行 `python -m pytest .research/v2/onnxruntime/onnxruntime/test/python/onnxruntime_test_python_iobinding.py --noconftest -q -rs`，ONNX 1.19.1 自动建 opset 24，ORT 支持到 23，结果 1 通过、3 失败、4 跳过。用单独 --target 安装 ONNX 1.18.0 仅给该子进程导入，3 通过、5 跳过。DML 不可用时测试在循环内 skip，不能把这些算通过。

## [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/6ddff4824372906469a7fae2dc3206c7aa4bbaee) · Apache-2.0

`tools/export_onnx.py` 由 decode_in_inference 确定是否内置解码。`yolox/models/yolo_head.py` 对目标置信度和分类取 sigmoid，拼接三尺度。`demo/ONNXRuntime/onnx_inference.py` 外置 preproc、demo_postprocess 和 NMS。`demo/TensorRT/cpp/yolox.cpp` 的 doInference 仍按 getBindingIndex 与 enqueue 调用，使用 output_0 和每次分配释放，不能直接套在 10.8 及 predictions 上。沿用 V1 精简模型与原许可，重新导出并核实摘要；本次未执行上游完整检测应用。

## [Polygraphy 源码](https://github.com/NVIDIA/TensorRT/tree/4546aa6e9a700a7d98743252cc44ca885586b742/tools/Polygraphy) · Apache-2.0

`polygraphy/backend/base/runner.py` 提供 activate、infer、deactivate 与元数据验证。backend/trt/runner.py 的 infer_impl 涉及输出分配器及 copy_outputs_to_host，comparator/comparator.py 的 Comparator.run 与 compare_accuracy 管理逐次比较。实际运行 PyPI Polygraphy 0.49.20 的 TrtRunner(engine)，图 139 与原 common_runtime 的预测最大差 0。本机复现脚本 `.research/v2/upstream.py`，日志 `reports/v2/audit/upstream.txt`。源码快照和已安装 wheel 版本分开记录，未运行整个 Comparator 示例。
