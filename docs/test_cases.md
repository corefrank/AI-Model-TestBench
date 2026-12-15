# 可执行用例索引

路径在 tests/，括号内为关键等价类或边界。每个 pytest nodeid 与参数、预期、结果可由 [full.json](../experiments/p0/raw_results/full.json) 检索。

|类别|入口|验收|
|---|---|---|
|E1|model/test_validation.py::test_data_quality、integration/test_pipeline.py::test_bad_label、unit/test_eon.py|网格、标签、时间边界、训练隔离、标准化、末点对齐|
|E2|test_contract、test_invalid、test_lifecycle、unit/test_contracts.py|1/32 批一致，五类非法输入拒绝，关闭后报错，设备/多输入合同|
|E3|test_accuracy|两端独立对齐真值，四个分类指标与 FPR|
|E4|test_parity|同权重同输入，容差及预测门禁|
|E5|test_robustness|6 种扰动 18 档 × 2；零强度保持结果|
|E6|test_performance|两端 × 两批 × 两线程，验证吞吐与内存|
|E7|test_regression、unit/test_regression.py|冻结快照，验证退化与边界；不可用基线失败|
|E8|integration/test_cache.py、unit/test_contracts.py|内容变更失效、模型污染、异常释放、Mock、配置与报告|
|故障|faults/test_detection.py、test_reproduction.py|18 组、3 个对照、重放一致及输入损坏拒绝|

以 pytest -m smoke/accuracy/parity/robustness/performance/regression/fault/full 分别选择对应标记（每次填一个）。full 只选模型，全部层级直接 python -m pytest。统一测试入口为 ??? conftest.py。
