import argparse
from pathlib import Path
import logging
import yaml


def config() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/eon.yaml"))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return yaml.safe_load(parser.parse_args().config.read_text(encoding="utf8"))
