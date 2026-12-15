# 2026-12-15 开发记录
初始空目录，无 Git/AGENTS。Windows 11 26300，系统 Python 3.12.4，uv venv --python 3.12 --seed .venv 得 3.12.16。i7-14700HX 20C/28T，约 16 GiB RAM，RTX 4070 Laptop 8GB，驱动 566.24 报 CUDA 12.7，nvcc 12.4。D 盘余 104 GiB。GitHub/API/PyPI HEAD 200，可本地安装。git init -b main。

B0 见 78e1e93 和 source_review.md。B1 uv pip install --no-build-isolation -e ".[dev]"，pip check 正常。python scripts/download_data.py，python -m pytest -q 3 passed。依次 python scripts/train_autoencoder.py、python scripts/export_models.py、python scripts/functional.py。experiments/raw_results/b1 保留日志、manifest 和 2785 点结果。PowerShell 对 stderr 的 NativeCommandError 包装包含 INFO 与旧导出器警告，导出及 checker 实际通过。F1 0.42735，召回 25/33，误报 59。锁定参数，不根据 04 调参。
