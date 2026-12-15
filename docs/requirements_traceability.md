# Ericsson 791136 需求追踪矩阵

原文摘自用户提供的 JD。包路径相对 src/ai_model_testbench。实验编号与 [结果](experimental_results.md)、[逐项 JSON](../experiments/acceptance/results.json) 对应。每行是能力映射，不能替代简历资格审核。

|ID|JD 原始要求（节选）|功能和源码|测试|结果和验收证据|状态与局限|
|---|---|---|---|---|---|
|R01|Gain a deep understanding of AI algorithms and models, assist in designing and building test platforms for AI models based on testing requirements.|配置、异常检测、遮挡重构，config.py、training.py、registry.py|test_alignment、test_release_guard|EXP04，accuracy.csv 和候选拦截|已验，单 KPI 合成数据|
|R02|Participate in the construction of the AI testing framework, including the automation of key steps such as data preprocessing, model loading, and test result analysis.|根 conftest.py、resources.py、cache.py、report.py|test_cache_isolation、test_lifecycle、test_report|EXP01–02，efficiency.csv|已验，本机串行|
|R03|Help write automated test cases, collect and analyze test results to ensure the accuracy and performance of AI systems.|tasks.py、benchmark.py、evaluation.py、quality.py|test_accuracy、test_robustness、test_performance、test_regression|EXP04–06，parity.csv、benchmark.csv、robustness.csv|已验，含误报和退化|
|R04|Stay up-to-date with the latest technological advancements in the AI field and apply new technologies to build and optimize testing platforms.|源码调研，PyTorch→ONNX，backends.py、compare.py、cache.py|test_contract、test_parity、test_file_change|EXP02/04/05，source_review.md|已验证技术应用，长期学习习惯无法由单次交付证明|
|R05|Assist in resolving technical challenges encountered during the setup of the testing platform, continuously improving the testing process and methods.|faults.py、diagnostics.py、根 conftest.py|test_detection、test_replay、test_changed_input|EXP03/07，faults.csv、replay.csv、initial-cli-error.log|已验，限预定义故障|
|R06|Engage in team technical discussions and knowledge sharing to enhance the team's overall AI testing capabilities.|docs/architecture.md、decisions.md、interview.md|test_release_guard 作为讲解素材|EXP08 与可复现实例|有可分享材料，无团队实绩|
|S01|Majoring in computer science, software engineering, artificial intelligence, telecommunication, or related fields|通信方向 EON 与 eon.py|test_data_quality|EXP06|专业匹配示例，学历需本人证明|
|S02|Familiar with at least one programming language (such as Python, Java) and have a solid programming foundation.|Python 类型、协议、异常、上下文，tasks.py、backends.py|test_multi_input、test_context_cleanup|EXP08，覆盖率与 Ruff|已验工程产物，需本人讲解|
|S03|Understand basic AI principles and common algorithms|training.py、eon.py、perturb.py|test_accuracy、test_robustness|EXP04/06，真实标签与漂移结果|深度学习方向已验，无大模型范围|
|S04|Familiar with basic software testing processes and methods|边界、等价、回归、注入，quality.py、faults.py|test_nested、test_invalid、test_regressions|EXP03/08，JUnit、coverage.json|本地已验，远程 CI 未执行|
|S05|Strong communication and teamwork skills, with the ability to think independently and solve problems.|docs/defect_reports.md、diagnostics.py|test_replay|EXP07，F11 案例|展示分析素材，未验证团队协作|
|S06|Strong learning and adaptability, able to quickly master new technologies and apply them to practical work.|docs/source_review.md、registry.py、backends.py|test_release_guard、test_parity|B0→B3 提交与 EXP04|有迁移实践，不推断个人掌握程度|
