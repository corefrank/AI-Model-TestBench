# 60 小时源码学习路线

以覆盖一张 COCO 图从磁盘到框的所有权、数据位置、时钟和失败路径为结业目标。先读下列核心函数，再看实验结果。每次先在项目根执行 `. ./scripts/gpu-env.ps1`。命令默认已有本机工件，新机器先看[环境](v2_environment.md)。课程只计算动手学习时间，下载、完整引擎搜索和无人值守回放可另外排队。记下自己复现的 run ID，解释一处与原结果不同的现象。

## 一 · 用 C++ 管好一段内存，10 小时

**2 h 读、3 h 编译调试、5 h 修改。** 读 `cpp/CMakeLists.txt → cpp/main.cpp → cpp_tests/test_runner.py → cpp/vision/CMakeLists.txt → gpu.hpp`。先理解 V1 的 argc=4，三个位置参数模型、输入、输出。输入为 CPU 连续 float32 [B,1,96]，从文件字节倒推 B。ORT 库 CreateTensor 接受指针和元素个数，Run 返回值向量，输入 vector 必须活到调用返回。比较 GetInputNameAllocated 的所有者与 get() 返回的借用指针。

再看项目的 Model(path, expected) 怎样在反序列化前用系统 SHA-256 校验字节，Buffer(n, kind) 中 n 是 float 个数，析构时按 Device、Pinned、Pageable 分别释放，无默认所有权转移。跟踪 Slot 声明顺序与逆序析构。裸地址只做访问，所有权跟随局部对象或 unique_ptr。OpenCV 的 Mat 可以共享底层数据，跨线程前确认所有者。

- 运行 `.venv/Scripts/python -m pytest cpp_tests -q` 和 `& $cm --build build/v2 --config Debug`。用 VS 打开 build/v2/vision.sln，在 Model::validate 和 Slot::run 下断点。调试参数用本地 accuracy 目录里 cpp/command.json 的 argv 去掉首项，换全新输出目录。Release 用于计时。
- 独立写一个检查字节数能否构成一帧的函数，写空文件、少一个 float、超大尺寸三条用例。能改 find_library，暂跳过 BCrypt 和 VS 工具发现。
- 自测：如果构造第二块显存时失败，第一块谁释放？为什么 vector 重新分配会让旧指针失效？

## 二 · 同一次前向的三种运行时，12 小时

**3 h 模型、5 h Python、4 h 原生。** 按 `src/testbench_vision/artifacts.py → detection.py → scripts/v2_smoke.py → runtime.py → cpp/vision/gpu.hpp`。Nano 是项目对 Megvii 的适配，weights_only 与 strict 的职责不同。ObjectDetectionTask.preprocess(raw) 接收 CPU BGR uint8 H×W×3，返回带 shape 与 ratio 的 Frame。模型输入名 images，FP32 [1,3,416,416]。P3/P4/P5 共 52²+26²+13²=3549 个格，predictions [1,3549,85] 每格 4 个回归值、目标概率、80 类概率。框解码和 NMS 在 CPU。

项目 Target(backend, device="cuda", precision="fp32", binding="run") 是值配置，runner(reg,t) 返回会话对象。Backend.infer 检查输入、调用 run 并检查返回值。torch 从 CPU 拷到 cuda:0；ORT 创建时选 CUDA EP、禁 CPU fallback；TRT engine_file(reg,precision,qdq=None) 返回路径和缓存键。NVIDIA Builder + Parser → plan → Runtime → engine → execution context。enqueue 借用 y，下一次执行会覆盖它；普通 run 拷回独立数组。C++ setTensorAddress 后必须保持指针有效。

- 运行 `& $py scripts/v2_smoke.py`。手写一个只加载已校验模型、显式迁移 GPU、预热和同步的十行实验。另写小测试故意改 images 名字或 dtype，确认推理前就失败。
- 必会逐行解释 TRT 构建与绑定。读懂键和错误回收即可，暂跳过动态形状、多 GPU 和自定义 kernel。自测：能枚举 EP 为什么仍需事件？为什么 plan 换机器要重建？

## 三 · 量化以后，怎样决定能否交付，8 小时

**2 h 数据、3 h 误差、3 h 评价。** 读 `configs/v2.json → dataset.py → scripts/v2_build.py → scripts/v2_diagnose.py → validation.py`。项目 splits 返回按分区组织的元数据。Calibration.get_next() 是 ORT reader 回调，返回 B1 输入字典或 None；set_range(start_index,end_index) 分四张收集。quantize(reg,mode) 返回 QDQ 路径。验证时按 V1 处理两端 CPU 输出，difference 按 IoU 配对，evaluate 交给 pycocotools，decision(ref,metrics,prec,policy,exact) 分精度返回 drop、passed。混合精度单独看 AP 预算。

- 跑 `& $py scripts/v2_diagnose.py`，检查 train 前 8 张相对 L2。跑 `& $py -m testbench_vision.validation` 并解释为何会返回 1。手算一次 s=144/127 的对称量化，给 reader 补一条重复 ID 拒绝测试，不能重选验证集。
- 必会从原始指标算 mAP 百分点变化，读懂 COCOeval 的 ignore 掩码。熵直方图与自动选层属选学。自测：何时纯看 allclose 会误判？首个偏差层能说明什么？

## 四 · 拆开 CPU、GPU 与搬运等待，10 小时

**3 h 计时、4 h 分析、3 h 对照。** `scripts/v2_benchmark.py → evidence.py → cpp/vision/gpu.hpp → scripts/v2_profile.py`。python_round 用单图循环，resident(session,frame,n,warm) 预载 x，Event 成对记录并等终点。C++ Slot::run(x,consume) 用 4 个 Event，回调只在输出有效期间解码。每帧 2,076,672 B 输入和 1,206,660 B 输出。ORT reuse 绑定设备指针；普通 run 的 host 输入输出边界仍包含搬运。

- 分别执行 `& $py scripts/v2_profile.py` 和 `& $py scripts/v2_benchmark.py bench`。在 Nsight 展开 CPU runtime、H2D、kernel、D2H 三类活动，找到一个同步调用。自己从一轮 rows 重算 P95 和吞吐。用全新输出目录，保持相同预热、迭代和图像。
- 独立修改报告，增加每轮的 P90 列并核对 NumPy 结果。理解 SQL 区间扫描，不必背 CUPTI 表名。自测：为什么 enqueue 加 GPU 计算会重复计时？为什么采样显存不能直接归于一种模型？

## 五 · 让帧和结果一一对应，12 小时

**3 h 队列、4 h 跟踪帧、3 h 负载、2 h 关停。** `worker_test.cpp → worker.hpp → task.hpp → main.cpp → evidence.native`，前四项位于 cpp/vision。Workers(n,limit,fn) 启动固定工作线程，submit(input,depth,reject=false,timeout=5s) 按值接收后 move，返回 future，满队列可抛 Full。loop 释放锁再执行 work；close(cancel=false) 默认排空。Frame.x 在 CPU，每线程独占 Slot 及流，Result 含 id、阶段时间与框，写出按提交顺序。进程可用 0、1、2 个 worker，0 是串行基准。

- `build/v2/Release/worker_test.exe` 和 `& $py scripts/v2_benchmark.py pipeline`。画出容量 1、一个任务执行、另一个等待、再来一个的状态变化。自己为关闭竞态新增一条测试，让被阻塞的生产者明确收到异常，不靠固定 sleep。用 queue.csv 逐 ID 验证被拒帧无结果。
- 必会写单线程消费者和谓词等待。能改帧率和容量，暂跳过高级无锁队列。自测：帧率稳定时为什么尾延迟会变差？如何排除多流共享尚在使用的输出？

## 六 · 从一条失败走到复现，8 小时

**3 h 自动化、3 h 复测、2 h 口述。** `conftest.py → tests/unit/test_retention.py → vision_tests/test_interleave.py → v2_tests/test_runtime.py → scripts/v2_report.py`。record(**values) 附加逐例记录，pytest_runtest_makereport 负责失败证据。比较 clean、color、ratio、offset、stale、nms 两次注入。读 compare_runs(base,out) 的三轮 P95 增长。测试报告按配置区分默认 CPU 和显式 GPU，原始输入与模型不进入 Git。

- `& $py -m pytest v2_tests --config configs/yolox.yaml -q`。独立补一条跨流误用或空输入场景，证明正常对照通过。以新目录复跑 bench --baseline，说明 PASS、FAIL 和 INCONCLUSIVE 的差异。
- 必会复述三个实际失败、两项局限和一次反例。可跳过图表美化与历史 EON 训练。最后参照[面试](v2_interview.md)和[简历](v2_resume.md)，只写亲自复核过的职责。

**时间风险**　60 小时足以沿主路径修改和重做代表性实验，若同时从零掌握模板并发、内存模型、TensorRT tactic 选择与完整 CI，预计另需 15–25 小时。先以单槽、固定 shape 和已有 SDK 学完主线。
