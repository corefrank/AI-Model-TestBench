# 实测环境与安装

2026-12-25，Windows 11 Home 26300，i7-14700HX 20 核 28 线程，15.7 GiB 可见 RAM。初检 C / D 可用约 30 / 102 GiB。RTX 4070 Laptop，SM 8.9，WDDM，8188 MiB 中初检可用 7830 MiB。温度、共享显存负载与电源状态未锁定。GitHub 偶发 TLS 断开和 API 限流，WSL 浅取与 HTTPS 重试成功。未调整系统、驱动或管理员权限。

- 驱动 566.24，nvidia-smi 显示驱动 CUDA 12.7。nvcc 12.4.99，Windows 工具包用于 C++ 头文件和 cudart。torch 2.8.0+cu126 实际 CUDA 12.6，torchvision 0.23.0+cu126，cuDNN 91002。进程级 PATH 让 C++ 优先找 torch/lib 中的 CUDA 12 DLL。参考 [CUDA 12.6 Update 3 驱动表](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html)、[PyTorch 历史版本](https://pytorch.org/get-started/previous-versions/)、[ORT CUDA EP](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)、[TRT 10.8 说明](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/getting-started/release-notes-10/10.8.0.html)。SDK 文件名中的 12.8 也不能代表运行时版本。
- 系统 Python 3.12.4，两个 venv 均为 3.12.16，pip 26.3.1，uv 0.13.7。V1 仍为 torch CPU、ORT CPU 1.23.2。独立 GPU 环境只装 onnxruntime-gpu 1.23.2，ONNX 1.19.1。GPU 矩阵乘法均值 1024，删除张量后分配量 12,714,496→8,519,680 B，仍有运行库占用。TensorRT Python、Windows SDK、trtexec 都是 10.8.0.43。CUDA EP 10 次全计 2630 个带 provider 节点事件。实际 C++ enqueue、H2D/D2H 和 Event 均运行。
- MSVC 19.40.33812，Windows SDK 10.0.22621，CMake 3.28.3，OpenCV 4.12.0，Nsight Systems 2023.4.4。WSL2 Ubuntu 24.04.1 能查看 GPU，GCC/G++ 13.3，初查无 nvcc、CMake、GDB 或 opencv4.pc，内存 7.6 GiB。选现有 Windows GPU 工具，Linux 只验队列。无独立 Linux GPU 主机。Docker Desktop 客户端 27.3.1，守护进程管道不可用，未验证容器和远程 Actions。

## 新机器的 Windows 步骤

从项目根运行。不要在已有 venv 中混装 CPU 与 GPU ORT。下面使用官方完整 SDK 解压路径。实测为了避免重复下载大型库，用官方 ZIP 区间提取头、lib、trtexec 和 Python wheel，DLL 来自 [NVIDIA 10.8.0.43 库包](https://pypi.nvidia.com/tensorrt-cu12-libs/)，放在同一 SDK 的 lib。两种方式都需要 bin 与 lib 进入当前 shell。首次走错 DLL 路径时 import 失败，修正后 pip check、Builder 和原生推理通过。

1. 安装匹配的 Visual Studio C++ 与 CUDA 工具包。下载 [TRT ZIP](https://developer.download.nvidia.com/compute/machine-learning/tensorrt/10.8.0/zip/TensorRT-10.8.0.43.Windows.win10.cuda-12.8.zip)，解压至 `.research/v2/TensorRT-10.8.0.43`。下载 [OpenCV Windows 4.12](https://github.com/opencv/opencv/releases/tag/4.12.0)，核对发布摘要 `b753b14d880b9bc8d89d6acd3b665c040baec0211078435432fcae117db707af` 后解到 `.research/v2/sdk/opencv/build`。本项目未附带这些二进制文件。
2. 使用下面的命令安装。项目默认 V1 命令 `.[dev]` 仍含 CPU ORT，GPU 测试用 `test` extra。实测用 uv 离线缓存安装公共依赖，editable 安装在 GPU 环境通过。各次 run 的 requirements.txt 记录具体解析版本。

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
& $cm -S cpp/vision -B build/v2 -G "Visual Studio 17 2022" -A x64 "-DTRT_ROOT=$trt" "-DOpenCV_DIR=$cv"
& $cm --build build/v2 --config Debug
& $cm --build build/v2 --config Release
```

每个新终端重新点入 gpu-env.ps1。核对每条退出码。已有导出文件时跳过 export，独立导出拒绝覆盖。加载只使用可信本机制品与清单，摘要用于防误写。不要下载外部 plan 或用不可信文件自行计算期望值。

Linux 在 C++17、CUDA、TensorRT、OpenCV 和 OpenSSL 开发包齐备时可用 `cmake -S cpp/vision -B build/v2 -DTRT_ROOT=/path/to/trt -DCMAKE_BUILD_TYPE=Release` 和 `cmake --build build/v2`，需在目标机重新构建引擎。仅测试并发时加 `-DONLY_WORKERS=ON`，运行 `ctest --test-dir build/v2 --output-on-failure`。TSan 在本机 WSL 因地址映射错误无法启动，未设置系统参数。

## WSL2 补充验证

Windows 下用 `uv pip install --target .research/v2/linux --python-platform x86_64-manylinux_2_28 --no-deps cmake==3.31.6` 在忽略目录准备 Linux CMake。在 WSL2 的仓库根目录执行以下命令。

```bash
tools=.research/v2/linux/cmake/data/bin
"$tools/cmake" -S cpp/vision -B build/workers-linux -DONLY_WORKERS=ON -DCMAKE_BUILD_TYPE=Debug
"$tools/cmake" --build build/workers-linux
"$tools/ctest" --test-dir build/workers-linux --output-on-failure
```

本机 CTest 的 bounded_workers 为 1/1，通过日志见 `reports/v2/audit/linux.txt`。另用 G++ 编译队列测试并启用 AddressSanitizer 和 UndefinedBehaviorSanitizer 运行通过。只覆盖队列生命周期，未给 Windows CUDA 可执行文件做同等插桩。
