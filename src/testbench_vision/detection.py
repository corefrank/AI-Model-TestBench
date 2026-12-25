"""Batch-one COCO adapter. Predictions remain in original image coordinates."""

from pathlib import Path
import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ai_model_testbench.io_utils import verify, read
from .artifacts import ANNOTATIONS, DATA


class Frame(dict[str, np.ndarray]):
    """Tensor keys stay unchanged. Geometry belongs to this input only."""

    def __init__(self, images: np.ndarray, shape: tuple[int, int], ratio: float):
        super().__init__(images=images)
        self.original_shape = shape
        self.ratio = ratio


class ObjectDetectionTask:
    def __init__(self, cfg: dict):
        self.policy = cfg["policy"]
        self.seed = cfg["seed"]
        ann = DATA / "instances_val2017.json"
        verify(ann, ANNOTATIONS)
        self.gt = COCO(str(ann))
        self.ids = sorted(self.gt.imgs)[:20]
        self.classes = sorted(self.gt.cats)
        self.images = {}
        hashes = read(Path("configs/coco20.json"))
        for i in self.ids:
            info = self.gt.imgs[i]
            path = DATA / info["file_name"]
            verify(path, hashes[path.name])
            im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None or im.shape != (info["height"], info["width"], 3):
                raise ValueError(path)
            self.images[i] = im
        cells = []
        for stride in (8, 16, 32):
            n = 416 // stride
            y, x = np.indices((n, n))
            cells.append(np.stack([x.ravel(), y.ravel(), np.full(n * n, stride)], axis=1))
        self.cells = np.vstack(cells).astype(np.float32)

    @staticmethod
    def preprocess(raw: np.ndarray) -> Frame:
        if raw.ndim != 3 or raw.shape[2] != 3 or raw.dtype != np.uint8 or not raw.size:
            raise ValueError("expected a nonempty BGR uint8 image")
        h, w = raw.shape[:2]
        ratio = 416 / max(h, w)
        resized = cv2.resize(raw, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR)
        chw = np.full((1, 3, 416, 416), 114, dtype=np.float32)
        chw[0, :, : resized.shape[0], : resized.shape[1]] = resized.transpose(2, 0, 1)
        return Frame(chw, (h, w), ratio)

    def postprocess(self, x: Frame, out: dict) -> tuple:
        a = out["predictions"][0]
        cls = np.argmax(a[:, 5:], axis=1)
        score = a[:, 4] * a[np.arange(len(a)), 5 + cls]
        keep = score > self.policy["score"]
        offsets = a[keep, :4]
        grid = self.cells[keep]
        cls, score = cls[keep], score[keep]
        scale = grid[:, 2:3] / x.ratio
        wh = np.exp(offsets[:, 2:]) * scale
        boxes = np.column_stack(((offsets[:, :2] + grid[:, :2]) * scale - wh * 0.5, wh))
        idx = cv2.dnn.NMSBoxes(
            boxes.tolist(), score.tolist(), self.policy["score"], self.policy["nms"]
        )
        idx = np.asarray(idx, dtype=int).ravel()
        return boxes[idx], score[idx], cls[idx]

    def detections(self, image_id: int, result: tuple) -> list:
        return [
            dict(
                image_id=image_id,
                category_id=self.classes[int(label)],
                bbox=box.tolist(),
                score=float(p),
            )
            for box, p, label in zip(*result)
        ]

    def evaluate(self, ids: list, result: list) -> dict:
        if not result:
            raise ValueError("no detections in evaluation set")
        ev = COCOeval(self.gt, self.gt.loadRes(result), "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        tp = fp = positives = 0
        for r in ev.evalImgs:
            if r and r["aRng"] == ev.params.areaRng[0]:
                valid = ~r["dtIgnore"][0]
                tp += int(((r["dtMatches"][0] > 0) & valid).sum())
                fp += int(((r["dtMatches"][0] == 0) & valid).sum())
                positives += int((r["gtIgnore"] == 0).sum())
        return dict(
            map=float(ev.stats[0]),
            ap50=float(ev.stats[1]),
            precision50=tp / max(tp + fp, 1),
            recall50=tp / positives,
            images=len(ids),
            gt=positives,
            detections=len(result),
        )

    def perturb(self, image_id: int, kind: str, amount: float) -> np.ndarray:
        img = self.images[image_id]
        if kind == "noise":
            rng = np.random.default_rng(self.seed + image_id)
            return np.clip(img + rng.normal(0, amount, img.shape), 0, 255).astype(np.uint8)
        if kind == "blur":
            return cv2.GaussianBlur(img, (amount, amount), 0)
        if kind == "brightness":
            return cv2.convertScaleAbs(img, alpha=amount)
        if kind == "resolution":
            reduced = cv2.resize(img, None, fx=amount, fy=amount, interpolation=cv2.INTER_AREA)
            return cv2.resize(reduced, img.shape[1::-1])
        raise ValueError(kind)
