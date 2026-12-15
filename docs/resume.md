# 项目描述草稿

适用于本人复核并能独立解释后。用户定义需求与验收，Codex 辅助实现、运行与整理。以下均为本机项目结果，不代表入职经历。每条链接为面试备查，投递时按真实参与保留。

## A · 多后端 AI 模型自动化测试与质量验证平台

- 围绕通信 KPI 异常检测，将数据契约、双后端推理、性能与模型回归编排为 YAML 驱动的 pytest 测试矩阵；[142 项本地验收](../experiments/acceptance/summary.json)，src 行覆盖率 97.82%，分支覆盖率 93.69%。入口为根 conftest.py 和 tests/model。
- 使用会话级 fixture、内容指纹与只读视图减少重复加载；[相同 54 项](../experiments/p0/summaries/efficiency.csv)模型加载 54→2 次，三轮进程总耗时中位数降低 14.10%，pytest 会话降低 37.57%。实现见 cache.py、resources.py。
- 针对数据泄漏、输出偏移、推理延迟等建立 [18 项受控故障](../experiments/p0/summaries/faults.csv)，检出由 10/18 提升至 18/18，增加 44.44 个百分点；基于失败输入哈希与阶段分类[重放匹配 18/18](../experiments/p0/summaries/replay.csv)。实现见 faults.py、diagnostics.py。
- 对 2785 个可评分时间点执行[两层一致性验证](../experiments/p0/summaries/parity.csv)，判决一致率 100%，最大绝对误差 1.20×10⁻⁶ 以内；质量门禁拒绝 1 轮欠训练候选。实现见 compare.py、quality.py 和 test_release.py。

## B · 多后端 AI 模型部署与推理性能验证平台

- 利用 registry.py 管理自训 1D CNN、动态 batch ONNX、标准化参数与异常阈值，通过 backends.py 统一 PyTorch 与 ORT 命名张量接口，在 [2785 点](../experiments/p0/summaries/accuracy.csv)上验证两端 F1 均为 0.427，Recall 均为 0.758。
- 实现按加载、预热、预处理、核心推理、后处理分段的 [CPU 基准](../experiments/p0/summaries/benchmark.csv)。i7-14700HX 单线程 batch 1、FP32 三轮中位 E2E P95 从 PyTorch 0.2165 ms 降到 ORT 0.0649 ms；记录 ORT 冷启动较慢的取舍。实现见 benchmark.py。
- 对[六类时序扰动](../experiments/p0/summaries/robustness.csv)进行双端回归，识别整体漂移 1 个训练标准差时 F1 从 0.427 降到 0.037 的失效模式。实现见 perturb.py 与 test_robustness。

工作流已配置，未运行远程 GitHub Actions。个人贡献边界见 contributions.md。无板卡、生产网络或人工定位耗时结论。
