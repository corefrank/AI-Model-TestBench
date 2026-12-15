import argparse
from pathlib import Path
from ai_model_testbench.diagnostics import replay
from ai_model_testbench.io_utils import dump

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True, choices=[f"F{i:02}" for i in range(1, 19)])
    parser.add_argument("--root", type=Path, default=Path("reports/failures"))
    args = parser.parse_args()
    folder = args.root / args.case
    result = replay(folder)
    dump(folder / "replay.json", result)
    print(result)
    raise SystemExit(0 if result["reproduced"] else 1)
