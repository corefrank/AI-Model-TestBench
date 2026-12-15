# 2026-12-15 · EON CPU 实验报告

[固定配置](../experiments/p0/raw_results/config.yaml) · [模型清单](../experiments/p0/raw_results/manifest.json) · [原始结果与命令](../experiments/p0/raw_results) · [表格](../experiments/p0/summaries) · [最终验收](../experiments/acceptance)

环境为 Windows 11 26300，i7-14700HX，16 GiB，Python 3.12.16，torch 2.8.0+cpu、ORT 1.23.2 CPUExecutionProvider，FP32，未使用 RTX 4070 Laptop。B0 78e1e93 是证据提交，原项目 SHA 见 source_review。B1 d050180，B2 e8f1255，B3 15d8365。原实验 python scripts/run_experiments.py --out experiments/p0 --timing-gate，汇总程序随 95eef50 提交。重跑使用默认新目录，避免改写证据。主结果取未插桩性能进程，测试数量和覆盖率采用 bbce116 最终验收。

## EXP01 / 02 · 编排与资源复用

[效率逐轮 CSV](../experiments/p0/summaries/efficiency.csv)。脚本逐项启动 smoke、accuracy、parity、robustness 共四次 pytest，合计 18.863 s，准备 0.129 s；统一命令一次，三轮中位 6.211 s，准备 0.033 s。前者仅一次观测，主要差异包含解释器和库导入，不能据此推断人工节省。两种模式均使用 fixture。以下单独对照资源策略，A/B、B/A、A/B 顺序，不含独立性能、回归和故障测试。

|同一批 54 条|逐例隔离|会话复用|
|---|---:|---:|
|模型加载|54|2|
|解析 CSV / 初始建窗|54 / 54|1 / 1|
|额外扰动或对齐前缀建窗|40|40|
|累计业务评估窗口（含重复）|203020|203020|
|准备时间中位 s|1.087|0.033|
|pytest 配置至 sessionfinish 中位 s|2.946|1.839|
|进程总时间中位 s|7.230|6.211|
|总时间范围 s|7.169–7.461|6.117–6.329|
|进程峰值工作集的中位 MiB|383.76|379.49|

逐一核验 nodeid、状态、实际数值和窗口数相等。耗时下降 = (旧−新)/旧，pytest 会话下降 37.57%，端到端进程下降 14.10%。加载次数减少 96.30%，总建窗次数 94→41。prepare_s 只累计 Resources 构造与懒加载，不含哈希、复制、pytest 收集；总耗时全计。内存差距小，不作确定性节省结论。

![Fixture comparison](../experiments/p0/figures/efficiency.png)

## EXP03 / 07 · 缺陷与复现

[缺陷清单](defect_reports.md)。固定同一组 18 个单故障，基础检查 10/18，平台 18/18，检出率由 55.56% 到 100%，增加 44.44 个百分点，漏检 8→0，两组正常误拦截均 0/3。分类命中 18/18，二次匹配 18/18。分母为已实际注入或尝试重放的独立 ID。规则分类函数耗时中位 0.00805 ms，含临时重建的自动复现中位 0.101 s，范围 0.084–0.367 s，均不含解释器启动。未测人工效率。F11 的命令与输入链见 defect_reports.md。

![Detection](../experiments/p0/figures/detection.png)

## EXP04 · 两层正确性

[准确性](../experiments/p0/summaries/accuracy.csv) · [一致性](../experiments/p0/summaries/parity.csv)。EON1-Cell-U 是通信合成数据。A 的 2785 点有 33 个异常。两端均报 84 点，TP 25、FP 59、FN 8。Precision 0.29762，Recall 0.75758，F1 0.42735，AP 0.48203，FPR 0.02144。两端重构最大绝对差 1.1921e-6，平均 7.6163e-8，保护分母后最大相对差 0.008941。判决一致 2785/2785，F1 和召回差均 0。误报偏高，点间相关且只测一个 KPI，不能推断线上效果。

## EXP05 · CPU FP32

[原始计时](../experiments/p0/raw_results/timing.json) · [24 轮汇总](../experiments/p0/summaries/benchmark.csv) · [波动](../experiments/p0/summaries/benchmark_range.csv)。固定内存输入，batch 1/32，线程 1/2，20 次预热、150 次迭代，每格三轮中位。下表为单线程，延迟单位 ms。原始 raw_ms 依次 pre/core/post/e2e。

|后端 × batch|加载|冷启动|core P95|E2E P50|P95|P99|窗口/s|
|---|---:|---:|---:|---:|---:|---:|---:|
|torch × 1|2.573|2.897|0.18178|0.14680|0.21650|0.35284|6269|
|ORT × 1|5.791|6.081|0.04099|0.04825|0.06491|0.12606|19031|
|torch × 32|2.506|3.242|0.66452|0.53065|0.72270|0.92693|57653|
|ORT × 32|3.046|3.475|0.28631|0.23735|0.32978|0.40349|128017|

在预先配置的单线程 batch 1 下，P95 比值 0.216505/0.064915=3.34，降幅 70.02%，吞吐相对提升 (19031−6269)/6269≈204%。ORT 冷启动更慢。双线程时 PyTorch batch 1 中位 P95 升至 0.37918 ms，ORT 为 0.06894 ms。稳态偏好 ORT 单线程，批量吞吐另测。两端顺序执行，受调度、缓存及频率影响，RSS 包含进程累积内存，不作跨后端内存优劣推断。

![Latency](../experiments/p0/figures/performance.png)

## EXP06 · 鲁棒性

[完整 36 条](../experiments/p0/summaries/robustness.csv)。随机缺失率 0/1/5/10/20/30% 下 F1 依次 0.4274、0.4237、0.4211、0.4174、0.4065、0.3158。单段缺 96 点为 0.3761，高斯标准差 0.5 倍为 0.1935，整体漂移 1 个训练标准差仅 0.0371。下一步优先评估分布监控和不同工况校准。单固定种子不表示置信区间，前缀比较使用对应干净前缀。

![Robustness](../experiments/p0/figures/robustness.png)

## EXP08 · 测试质量

初次 EXP01–08 配套 131 项，覆盖 683/779 行、173/206 分支。补充 11 项，包括独立训练、导出、冻结、真实版本拦截和边界。最终 python scripts/run_tests.py --prepare 在 [验收记录](../experiments/acceptance/summary.json) 中为 142 PASS，FAIL/SKIP/ERROR 各 0。单元 31、集成 7、模型 64、故障 40，带 callspec 127。行覆盖 762/779=97.82%，分支 193/206=93.69%，详见 [逐文件统计](../experiments/acceptance/coverage.json)。src 包统计不含脚本与 conftest。候选 1 轮模型 F1=0，最大输出差约 3.088，被门禁拒绝，未替换 v1。该拒绝为负向用例的预期行为。
