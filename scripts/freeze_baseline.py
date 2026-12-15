from pathlib import Path
from ai_model_testbench.cli import config
from ai_model_testbench.evaluation import freeze

if __name__ == "__main__":
    cfg = config()
    freeze(cfg, Path(cfg["baseline"]))
