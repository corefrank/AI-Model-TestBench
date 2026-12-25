"""Fetch hash-pinned official assets. COCO data and weights stay local."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
from urllib.request import Request, urlopen
import zlib
import yaml
from ai_model_testbench.io_utils import digest, read, verify
from testbench_vision.artifacts import ROOT, DATA, ANNOTATIONS, WEIGHTS, VisionRegistry

COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
MODEL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth"


def fetch(url: str, start=None, stop=None) -> bytes:
    headers = {} if start is None else {"Range": f"bytes={start}-{stop - 1}"}
    with urlopen(Request(url, headers=headers), timeout=80) as response:
        if start is not None and response.status != 206:
            raise ValueError("COCO object does not support range requests")
        return response.read()


def asset(path: Path, sha: str, url: str) -> None:
    if not path.exists():
        data = fetch(url)
        if digest(data) != sha:
            raise ValueError(path)
        path.write_bytes(data)
    verify(path, sha)


def annotations(pool) -> None:
    path = DATA / "instances_val2017.json"
    if not path.exists():
        # ZIP central directory of official trainval2017, val instances entry only.
        start, end, chunk = 152757923, 159287046, 786432
        url = COCO + "annotations/annotations_trainval2017.zip"
        chunks = pool.map(lambda i: fetch(url, i, min(i + chunk, end)), range(start, end, chunk))
        entry = b"".join(chunks)
        n, e = struct.unpack_from("<HH", entry, 26)
        data = zlib.decompress(entry[30 + n + e :], -15)
        if digest(data) != ANNOTATIONS:
            raise ValueError("COCO annotation checksum")
        path.write_bytes(data)
    verify(path, ANNOTATIONS)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    asset(ROOT / "nano.pth", WEIGHTS, MODEL)
    with ThreadPoolExecutor(5) as pool:
        annotations(pool)
        futures = [
            pool.submit(asset, DATA / name, sha, COCO + "val2017/" + name)
            for name, sha in read(Path("configs/coco20.json")).items()
        ]
        for fut in futures:
            fut.result()
    reg = VisionRegistry(yaml.safe_load(Path("configs/yolox.yaml").read_text()))
    if (ROOT / "manifest.json").exists():
        reg.path("ort")
    elif (ROOT / "nano.onnx").exists():
        raise FileExistsError("untracked ONNX file without manifest")
    else:
        reg.export()
    print(reg.metadata())


if __name__ == "__main__":
    main()
