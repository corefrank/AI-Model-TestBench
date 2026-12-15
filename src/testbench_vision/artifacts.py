from pathlib import Path
import torch
import onnx
from ai_model_testbench.io_utils import digest, read, verify, dump
from .nano import Nano

ROOT = Path("artifacts/models/yolox-nano/0.1.1rc0")
DATA = Path("data/coco20")
WEIGHTS = "cd28f55fbbc1829f99d9ac9b38a16d259a22889739c8728ea877610201feff7b"
ANNOTATIONS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


class VisionRegistry:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def metadata(self) -> dict:
        m = read(ROOT / "manifest.json")
        if any(m[k] != self.cfg[k] for k in ("model", "version", "dataset")):
            raise ValueError("wrong vision model")
        return m

    def path(self, name: str) -> Path:
        if name == "torch":
            path = ROOT / "nano.pth"
            verify(path, WEIGHTS)
        elif name == "ort":
            path = ROOT / "nano.onnx"
            verify(path, self.metadata()["onnx"])
        else:
            raise ValueError(name)
        return path

    def model(self) -> Nano:
        state = torch.load(self.path("torch"), map_location="cpu", weights_only=True)["model"]
        model = Nano()
        model.load_state_dict(state, strict=True)
        return model.eval()

    def export(self) -> None:
        torch.set_num_threads(1)
        target = ROOT / "nano.onnx"
        torch.onnx.export(
            self.model(),
            torch.zeros(1, 3, 416, 416),
            str(target),
            input_names=["images"],
            output_names=["predictions"],
            dynamo=False,
            opset_version=17,
        )
        onnx.checker.check_model(str(target), full_check=True)
        m = {k: self.cfg[k] for k in ("model", "version", "dataset")}
        m.update(
            inputs={"images": dict(shape=[1, 3, 416, 416], dtype="float32")},
            outputs={"predictions": dict(shape=[1, 3549, 85], dtype="float32")},
            torch=WEIGHTS,
            onnx=digest(target.read_bytes()),
            annotations=ANNOTATIONS,
        )
        dump(ROOT / "manifest.json", m)
