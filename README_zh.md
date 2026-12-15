# AI Model TestBench · 多后端 AI 模型自动化测试与推理性能验证平台

[English](README.md) · [实验与局限](docs/experimental_results.md) · [岗位矩阵](docs/requirements_traceability.md) · [简历草稿](docs/resume.md) · [源码面试走读](docs/interview.md)

面向 Ericsson 791136 的个人学习项目。通过一份 YAML 和原生 pytest 管理合成通信 KPI 分类判决、模型转换、故障注入与性能回归。核心选择是把数据语义放在 Task、张量契约放在 Backend、编排和资源生命周期放在 pytest。

|已验证结果|可追溯证据|
|---|---|
|142 项通过，行覆盖 97.82%，分支 93.69%|[验收](experiments/acceptance/summary.json)|
|相同 54 项功能测试，模型加载 54→2，三轮进程耗时中位数下降 14.10%|[效率](experiments/p0/summaries/efficiency.csv)|
|受控故障检出 10/18→18/18，正常对照误拦 0/3，重放匹配 18/18|[故障表](docs/defect_reports.md)|
|2785 个时间点预测一致，最大绝对误差 1.1921e-6，F1 0.4274|[精度](experiments/p0/summaries/accuracy.csv)|

![缺陷](experiments/p0/figures/detection.png)
![效率](experiments/p0/figures/efficiency.png)

## 首次使用

在根目录用 Python 3.12。当前工作区已有 .venv 和冻结制品，可跳过安装。新检出使用 README.md 的 Windows 命令。以下命令均假设已激活环境，PowerShell 也可把 python 替换为 .\.venv\Scripts\python.exe。首次下载前阅读 [数据条款](THIRD_PARTY_NOTICES.md)。仓库不分发数据、输入包或权重。

```powershell
python scripts/run_tests.py --prepare
```

首次准备顺序如下。已有制品时直接运行普通测试，避免重训和误更新基线。离线可用 python scripts/download_data.py --source 跟本地官方 CSV 路径。下载和本地来源均核对固定 SHA。

```powershell
python scripts/download_data.py
python scripts/train_autoencoder.py
python scripts/export_models.py
python scripts/functional.py
python scripts/freeze_baseline.py
```

## 日常验证

```powershell
python scripts/run_tests.py
python -m pytest --config configs/eon.yaml -m smoke -v
python -m pytest tests/model -m "accuracy or parity or robustness"
python -m pytest tests/model -m "performance or regression" --timing-gate
python -m pytest tests/faults -v
python scripts/reproduce_failure.py --case F11
python scripts/run_experiments.py --timing-gate
ruff check conftest.py src tests scripts
```

run_tests.py 生成 reports/eon.html、eon.xml、results.json、coverage/index.html。直接 pytest 默认更新 reports/results.json，可指定 --results 分开存档。--isolated 切换逐例构造。--timing-gate 仅用于相近硬件和负载的本地环境。scripts/run_experiments.py 以默认配置执行 EXP01–08，写入 experiments/runs/时间戳，按轮保存命令、日志和计时。scripts/summarize.py 后跟本次实验目录可单独重建图表。

## 回归规则

默认读取 artifacts/models/conv1d/v1/manifest.json 和 artifacts/baselines/v1.json 及同名 npz。正式回归不加 --prepare。新版本需复制 configs/eon.yaml 并修改 version，保留 baseline。对新配置依次用训练、导出脚本的 --config 参数，再 python -m pytest tests/model --config 新配置路径 -m regression。冻结脚本拒绝覆盖已有基线。模型缺失、制品哈希异常、错误设备和基线缺失均不能静默放行。

[架构](docs/architecture.md) · [测试计划](docs/test_plan.md) · [用例](docs/test_cases.md) · [调研](docs/source_review.md) · [贡献](docs/contributions.md) · [进展](docs/progress.md)

当前结果限合成 KPI A，33 个正例、59 个误报。单机 CPU 串行运行。旧 ONNX 导出器有弃用警告。远程 Actions 未执行。未证明生产网络、团队经历或端侧板卡效果。

## 可选扩展

[视觉、量化、C++ 命令与结果](docs/extensions.md)。固定 COCO 20 张子集上视觉 14 项通过，新增 C++ 4 项通过。YOLOX 代码包含 Apache-2.0 组件。INT8 QDQ 有 4 个判决变化且体积增加，保留 FP32。Dockerfile 供 docker build -t ai-model-testbench . 和 docker run --rm ai-model-testbench 使用，本机 Docker 守护进程未启动，容器尚未验证。
