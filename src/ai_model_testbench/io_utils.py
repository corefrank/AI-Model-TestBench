import hashlib
import json
from pathlib import Path

REV = "f8a8b418ed45ff13d7ea9e0793e1bc98da3a8a5c"
SHA = "b6b4a0ae80ba38332b3ce5f7438b1087b3b0076a7ed2bd637cd4b5a53b218923"
DATA = Path("data/EON1-Cell-U.csv")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify(path: Path, expected: str) -> None:
    if digest(path.read_bytes()) != expected:
        raise ValueError(f"SHA256 mismatch: {path}")


def dump(path: Path, obj: object) -> None:
    raw = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(raw + "\n", encoding="utf8")


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf8"))
