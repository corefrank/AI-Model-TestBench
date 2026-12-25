# 实验口径与复现

运行前见[工具链](v2_environment.md)。每次在项目根点入 `. ./scripts/gpu-env.ps1`。脚本创建唯一 reports/v2 子目录。run.json 含运行时 Git 提交、未提交路径、设备和参数。requirements.txt 记录环境。EXE 另存 SHA，图像按 configs/coco20.json 和 coco_v2.json 逐项核验。严禁用后一次成功覆盖先前失败。

```powershell
& $py -m testbench_vision.validation
& $py scripts/v2_diagnose.py
& $py scripts/v2_profile.py
& $py -m testbench_vision.evidence
& $py scripts/v2_benchmark.py bench
& $py scripts/v2_benchmark.py bench --baseline reports/v2/<第一次的bench目录>
& $py scripts/v2_benchmark.py pipeline
& $py scripts/v2_native.py
& $py scripts/v2_report.py --bench <首次> --repeat <复测> --pipeline <流水线> --soak <持续> --accuracy <精度> --activations <诊断> --native <native> --profile <剖析>
```

将尖括号替换为各次输出路径。validation 总是先写每组指标，拒绝任何候选时整体返回非零。单个候选看 quality.json 中 gate.passed。bench 的回归超限不影响先前写出的每轮值。报告输出目录若已存在拒绝覆盖。

## EXP11–19

- 预先配置 30 次预热、200 次测量、3 轮，第二轮倒序。单线程 OpenCV 和 CPU 模型，固定内存图 139。Python 每轮新建会话，C++ 每轮新进程，墙钟吞吐从进程内部计算。重复运行另报，主表取首次完整三轮的分位数中位数，每轮独立统计。P50/P95/P99 用 NumPy 百分位，标准差为总体标准差。首次触发 GPU、框架缓存、温度、WDDM 和后台工作会改变结果，三轮不能推断普遍优劣。
- Python perf_counter_ns 计预处理、host 输入到 host 输出、解码和每帧全部三段，跳过 infer 的契约扫描，精度对照另跑。CPU/GPU 都给相同输入，FP32 禁用 TF32。load 含校验、缓存查找、部分驱动查询，另报反序列化和历史构建时间。cold 是加载后的第一次完整调用。rows 顺序为 pre、host、post、total，单位 ms。墙钟 FPS 包含循环及每 25 帧采样。显存记录区分 torch allocated/reserved 与 NVML 全设备占用，后者含其他进程。
- 绑定 input 指 GPU 输入及 CPU 输出，dynamic 指 GPU 输入与动态分配 GPU 输出，reuse 预分配两端。应用仍需每帧一次 2,076,672 B H2D 和一次 1,206,660 B D2H（仅图边界，不含内部复制）。驻留实验把输入提前上传，CUDA Event 在同流包围 enqueue，终点同步，不计数据传输。最后单独验证一次 GPU 最大目标概率。驻留实验的墙钟与事件跨度都保留，事件跨度可能包含提交间隙。
- C++ steady_clock 记录主机调用，帧延迟为开始取帧至框解码完成，写 CSV 和进程启动不计入单帧。实际吞吐含写入及排空。各槽使用四个事件标出 H2D、GPU、D2H，enqueue 是主机提交时间，不能与 GPU 区间相加。sync 模式在非阻塞流外用同步拷贝并在读回前等流，事件是阶段跨度，含主机发起间隔，不能等同 DMA 时间。额外记录 CPU copy_in/out。Python 和 C++ 使用相同 FP32 Engine，Python 实现中设备驻留 Event 与 C++ 传输之间的 Event 边界仍有提交调度差异。
- pinned、pageable 共用缓冲，sync 比较同步复制，allocate 为专设对照，逐帧申请并释放两块 pinned 和两块 device。申请次数按执行路径计数，含预热，不含上下文内部。native 单独进程每 100 ms 取 RSS 与设备占用，峰值为采样最大值，可能漏掉瞬时峰值。C++ 各次报告 command.json、exit.json、result.json、memory.csv、csv/frames.csv、queue.csv、boxes.csv。
- 复测读取相同模型、版本和环境，按轮 P95 比值减一。中位增长超过 10% 报 FAIL，未超过但某轮超限为 INCONCLUSIVE。性能门禁与精度门禁分开，负值为改善。第一个结果保留为本机对照，未写入 V1 冻结文件。

## EXP20–23

离线每组 400 帧、三轮，按顺序读取同一批 20 张 JPEG，含磁盘解码。实时回放固定 15/30/60 FPS，压力对照 100 FPS 并人为增加 15 ms 服务耗时，容量 1/4/12。block 会让实际输入变慢。队列等待从预处理结束到工作开始，含提交阻塞。超时按已完成帧超过 33.333333 ms 的比例计算；scheduled 另加实际取帧时间相对计划的落后量。丢帧率以全部输入为分母。完成时刻以检测结果就绪为准，不含按序输出等待。长测 27,030 次到达，约 1 秒采样 RSS、进程 CPU 和整卡利用率。视频用 20 张图循环制成 640×480 MJPG AVI，120 帧。无摄像头实采。

独立场景与重放按 v2_tests/test_runtime.py 的 fault 编号去重，正常对照单列。Windows 实测序列见[结果](v2_experimental_results.md)。

## 本次证据的使用方式

[运行索引](../experiments/v2/20261225-124016-bench-43d92e/runs.json)中的八个值对应 `reports/v2` 下的目录。新检出可先解压[测量记录](../experiments/v2/20261225-124016-bench-43d92e/measurements.zip)检查逐帧数据和命令，测试代码与环境另见[测试归档](../experiments/v2/20261225-124016-bench-43d92e/tests.zip)。[补充包](../experiments/v2/20261225-124016-bench-43d92e/diagnostics.zip)含首轮拒绝、校准清单、单图冒烟和补充的剖析记录。归档替换了用户主目录，pip freeze 中本地 editable 提交只做记录，安装使用环境文档的命令。未打包原图、权重、视频、plan、逐图张量、全量检测框或大型分析器二进制轨迹。

报告脚本需要本地完整运行目录，以便按文件名比对未重编码输入的每个框，包括被拒绝帧后的帧序号。单独解压测量记录可以检查统计依据，无法重做全部对应关系核验。原机已有同名报告，以下命令用于**新一轮完整实验**。把八个新目录名写入独立的 runs.json 后运行。

```powershell
. ./scripts/gpu-env.ps1
$ids = Get-Content ./runs.json -Raw | ConvertFrom-Json
$arguments = foreach ($prop in $ids.PSObject.Properties) {
    "--$($prop.Name)"
    "reports/v2/$($prop.Value)"
}
& $py scripts/v2_report.py @arguments
```

图表用三轮全体数据。`check_frames` 比较每帧框序列与准确性验证保存的 C++ FP32 结果。名称列表、帧序号与检测框均来自原始采集。视频因重采样和压缩另测解码与交付数量。
