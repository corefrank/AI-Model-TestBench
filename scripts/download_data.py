"""Fetch only the pinned Ericsson Research CSV. See THIRD_PARTY_NOTICES.md."""

import argparse
from pathlib import Path
from urllib.request import urlopen
from ai_model_testbench.io_utils import DATA, REV, SHA, digest, verify


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, help="Existing checkout of EON1-Cell-U.csv")
    src = parser.parse_args().source
    if not DATA.exists():
        if src:
            raw = src.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/EricssonResearch/eon/{REV}/{DATA.name}"
            with urlopen(url, timeout=45) as stream:
                raw = stream.read()
        raw = raw.replace(b"\r\n", b"\n")
        if digest(raw) != SHA:
            raise ValueError("Unexpected EON content")
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(raw)
    verify(DATA, SHA)
    print(DATA, SHA)


if __name__ == "__main__":
    main()
