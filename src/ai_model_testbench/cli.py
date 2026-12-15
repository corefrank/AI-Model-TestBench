import argparse
from pathlib import Path
import logging
from .config import load_config


def config() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/eon.yaml"))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return load_config(parser.parse_args().config)
