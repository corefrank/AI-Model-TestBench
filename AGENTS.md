# AI Model TestBench

优先服务 Ericsson 791136 AI 测试平台。P0 为 CPU 上 EON 数据、1D CNN、PyTorch/ORT、配置驱动 pytest、回归门禁、缺陷检出和可复现实验。P0 验收后再做 P1 视觉与 ORT 优化。P2 硬件扩展按条件决定。
任务层负责数据和语义，后端处理命名张量，pytest 编排生命周期和报告。使用 src 布局、类型注解、显式错误、ruff，避免全局可变状态。禁用静默设备降级和随机替代权重。只加载已核验、自训制品。
训练与测试分离，冻结训练分区拟合的参数。不得调测试集、删除失败用例、放宽门限、虚构实验或团队贡献。记录环境、命令、版本、原始值和局限。隔离故障与临时资源。审查许可证并记录来源，勿提交原数据、密钥或第三方工作树。
使用 .venv，python -m pip install -e ".[dev]"，python scripts/download_data.py，python scripts/train_autoencoder.py，python scripts/export_models.py，python -m pytest，python scripts/run_experiments.py。每次修改验证相关测试，里程碑跑全套并更新 docs/progress.md，保留本地基线，不覆盖历史，未经授权不得推送。

## V2
以 YOLOX-Nano 固定契约、GPU 多后端部署与实时推理验证为当前主线。保留 V1 CPU 回归、学习分支和冻结制品。GPU 用独立 .venv-gpu 和 ORT GPU，PowerShell 见 scripts/gpu-env.ps1。只使用摘要核验的官方视觉权重与本机生成的引擎。校准与评估分离。先固定 configs/v2.json 再评估，保留原始失败、版本、运行命令、实测设备与局限。按阶段更新 docs/v2_progress.md。禁止推送和修改驱动。
