# 性能定位记录

命令 `python scripts/v2_profile.py`，提交 2876718，目录 `reports/v2/20261225-123115-profile-f2af94`。插桩期间还有持续回放和部分精度验证，以下只用于定位工作分布。正式速度比较用独立实验。

## 图变化和算子放置

- 源图 images [1,3,416,416]、predictions [1,3549,85]，414 个节点。GPU ORT 优化图 263 个，38 个 Constant 和 3 个 Shape 均消失，Conv 仍为 113。104 对 Sigmoid 与 Mul 变成 104 个 QuickGelu，Sigmoid 从 110 降为 6。SiLU 的 x × sigmoid(x) 对应 alpha=1 的 QuickGelu。优化图是本机分析制品，不作为新通用模型。
- Session 禁止 CPU EP 回退，10 次执行 2630 个有 provider 的事件均为 CUDAExecutionProvider。ORT kernel_time 事件含启动和运行库开销，首次 Conv 初始化特别明显，不能当成纯 GPU kernel 累计。预处理、NMS 依然运行在 CPU。
- TensorRT FP16 Inspector 可见 stem Conv 与 Sigmoid、Mul 组成的 PWN 层。FP32/FP16 分别有 355/261 个层条目，另含 NoOp 和 Reformat，层数不等于 ONNX 节点数。详见 [量化记录](v2_quantization.md)。

## 瓶颈与证据

`torch.txt` 记录 5 次推理中 aten::cudnn_convolution 的 self CUDA 为 12.669 ms，占 54.11%，batch_norm 为 3.316 ms，占 14.16%。卷积与归一化是合理的图融合和精度实验切入点。`trtexec.log` 的 FP32 统计为 225.58 queries/s，平均 GPU Compute 3.959 ms，H2D 0.195、D2H 0.117、Enqueue 2.466 ms。GPU 计算跨度远大于单次传输，主机发起也不可忽略。该工具采用预提交，吞吐不能直接与逐帧同步应用等同。

|Nsight Systems，FP32|串行|双槽|
|---|---:|---:|
|工作流 ID|15|15、17|
|采集 kernel 数|17010|19440|
|kernel 时间并集 ms|147.952|158.322|
|copy 时间并集 ms|20.724|30.890|
|copy 与 kernel 交集 ms|0|3.450|
|多个 kernel 并行时间 ms|0|26.572|
|未观察到本进程 kernel 或 copy 的间隙 ms|429.455|323.176|

两组各测 60 帧，每槽预热 10 帧，总调用数分别为 70 和 80。`timeline` 对 SQLite 的 CUPTI kernel 与 memcpy 起止事件做区间扫描。窗口含初始化、预热与排空，间隙仅表示目标进程未观察到这些事件，不代表整卡空闲。双槽出现重叠，不能据该表直接换算加速。串行 70 次 cudaEventSynchronize 累计 108.783 ms，cudaLaunchKernel_v7000 2800 次累计 125.004 ms。主机区间和 GPU 区间重合，不应加总。脚本的 *-cmd.json 记录完整 Nsight 与 trtexec 参数，*.nsys-rep 可在本地 GUI 查看。没有采集系统级 CPU 调度栈。

根据这些观察，正式对照加入常驻缓冲、页锁定内存、显式非默认流与双工作线程。默认流在试跑中触发 TRT 的额外同步警告。应用效果由 [多轮表](v2_experimental_results.md) 判断。

## 传输方式与补采异常

[补充采集包](../experiments/v2/20261225-124016-bench-43d92e/diagnostics.zip)保留另三次尝试的命令、日志与分析结果，已移除本机用户目录前缀。完整 .nsys-rep 和 SQLite 留在本机各运行目录。这里每轮独立输出，不替换上文第一次轨迹。

- `20261225-124911-profile-78b0ba` 的 sync 命令退出 0，日志出现 Wrong event order 和 TargetProfilingFailed，SQLite 缺失内核表，分析返回 1。之后改为同时核查导入日志、CUDA 活动与 API 表，并继续采集其余模式。
- `20261225-125027-profile-fff06a` 的 pinned 串行已写完 60 帧，目标进程未自行退出。手动停止本次专属 Nsight 会话并关闭其目标，排除该条。sync 仍发生导入乱序，脚本正确返回 1。补充 90 秒子进程树超时清理和 100 ms CUDA 缓冲刷新。单独验证成功、非零和超时三个分支，超时返回 124，无残留子进程。
- `20261225-125353-profile-5382e8`，4b991ba，再次执行 `python scripts/v2_profile.py`。trtexec、四条采集和最终分析均返回 0。未确定此前故障的唯一原因。

|相同输入，ms|kernel 并集|copy 并集|目标进程间隙|拷贝与计算交集|多内核并发|
|---|---:|---:|---:|---:|---:|
|pageable 串行|147.456|25.237|355.282|0|0|
|pinned 串行|147.520|20.245|349.373|0|0|
|同步拷贝串行|146.898|19.730|353.745|0|0|
|pinned 双槽|160.377|23.441|238.134|6.927|20.185|

每条串行轨迹含 17,010 个内核、366 次复制，双槽 19,440 个内核、431 次复制。双槽采集到三个 CPU 线程分别发起 1,240、1,160、800 次 cudaLaunchKernel 系列调用，包含主线程预热。三个串行实验各只有一个发起线程，均为 2,800 次调用。CUPTI 主机 API 能归属到线程，无法推断操作系统抢占原因。不同采集中的间隙有波动，重叠的方向一致，吞吐仍以无插桩测量为准。
