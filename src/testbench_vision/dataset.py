from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen
import cv2
from ai_model_testbench.io_utils import digest, read, verify
from .detection import ObjectDetectionTask

SPLIT = Path("configs/coco_v2.json")
IMAGES = Path("data/v2")


def splits() -> dict:
    entries = read(SPLIT)
    seen = set(read(Path("configs/coco20.json")))
    for name, count in (("train2017", 64), ("val2017", 80)):
        if len(entries[name]) != count:
            raise ValueError("sample count")
        for row in entries[name]:
            filename = row["file_name"]
            if filename != f"{row['id']:012d}.jpg" or filename in seen:
                raise ValueError("duplicate or invalid image")
            seen.add(filename)
    return entries


def prepare() -> None:
    IMAGES.mkdir(exist_ok=True, parents=True)

    def get(item: tuple) -> None:
        partition, row = item
        p = IMAGES / row["file_name"]
        if not p.exists():
            with urlopen(
                f"https://s3.amazonaws.com/images.cocodataset.org/{partition}/{p.name}", timeout=60
            ) as r:
                data = r.read()
            if digest(data) != row["sha256"]:
                raise ValueError(p)
            with p.open("xb") as f:
                f.write(data)
        verify(p, row["sha256"])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, [(k, row) for k, v in splits().items() for row in v]))


def image(row: dict):
    p = IMAGES / row["file_name"]
    verify(p, row["sha256"])
    im = cv2.imread(str(p))
    if im is None:
        raise ValueError(p)
    return im


def extend(task: ObjectDetectionTask) -> None:
    for row in splits()["val2017"]:
        i = row["id"]
        if task.gt.imgs[i]["file_name"] != row["file_name"]:
            raise ValueError(i)
        task.images[i] = image(row)
    task.ids = list(task.images)


if __name__ == "__main__":
    prepare()
