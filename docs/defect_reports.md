# 缺陷实验与复现

[逐项结果与命令](../experiments/p0/summaries/faults.csv) · [二次运行](../experiments/p0/summaries/replay.csv) · [原始异常与堆栈](../experiments/p0/raw_results/full.json)

在 tests/faults/test_detection.py 内，basic/full 各从同一冻结制品构造私有副本。basic 包含解析、真实 checkpoint/ORT 加载、输入契约、小批推理及全量准确性。full 额外校验数据、预处理参数、原始输出、标签一致率、基线、延迟和报告。注入独立于 exercise，分类函数只接收阶段与异常文本。注入准备本身报错会使测试失败。以下每行均实际执行，完整方案全部检出并与预定义分类匹配。正常对照只改变探测批量，数据与模型相同。

|ID|干预位置及方法|基础检出|完整方案首个信号|
|---|---|---|---|
|F01|删除 KPI 列|是|schema|
|F02|第 6000 行置 NaN|是|finite|
|F03|交换相邻时间戳|否|order|
|F04|复制整行覆盖下一行|否|duplicate|
|F05|均值增加 0.05 个标准差|否|scaler|
|F06|校准起点移至拟合期|否|split|
|F07|截断本地 checkpoint|是|integrity，SHA 失败|
|F08|缩短首卷积权重并重算私有 SHA|是|structure，strict 加载失败|
|F09|改输入为 float64|是|dtype|
|F10|少一个时间步|是|shape|
|F11|对输出加 0.01|否|parity|
|F12|阈值置零|是|threshold|
|F13|调用注入 10 ms sleep|否|latency|
|F14|模拟 provider 列表为空|是|provider|
|F15|临时指向缺失文件|否|baseline|
|F16|写未闭合 YAML|是|config|
|F17|替换 run 抛异常|是|inference|
|F18|用普通文件占用父目录|否|report，非 ACL 权限测试|
|C01–03|正常批 1、8、32|均未拦截|clean|

F11 说明离散指标可能掩盖数值漂移。基础方案满足业务下限，但最大差约 0.010001，远超 1e-5。F13 为故障探针，比较 12 次调用中位数与 max(1 ms, 基线 P95 × 2)，独立于正式版本回归的同口径 P95 门禁。模拟故障仅用于评估检出，不参与性能结论。

首次执行 python -m pytest tests/faults -q 生成 reports/failures/F11/{failure.json,input.npz} 等本地包。执行 python scripts/reproduce_failure.py --case F11。验证 manifest 与输入哈希，在临时目录依配置、种子和 case 重新构造输入与故障，再对比阶段、分类、异常类型、输入和配置哈希。预处理前失败保存原表数值、时间与分区索引。该机制是确定性再生成，不能重放任意外部异常或精确复制调度抖动。普通 pytest 失败由 hook 输出 nodeid、命令和追踪，有 bench 时附干净输入。堆栈和报告可能包含本机路径。

规则覆盖本故障库，非盲测分类器。18/18 不代表生产检出率。只统计每个 ID 一次。原始 trace 含症状，bundle 聚合信息并附一条重放命令，程序读取 JSON、NPZ、原始数据和模型。未测人工打开文件数、步骤节省和人工用时。
