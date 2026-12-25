from pathlib import Path
import re
import torch
from torch import nn
import onnx
from .io_utils import SHA, REV, digest, read, dump, verify


class Autoencoder(nn.Module):
    """Denoising autoencoder reconstructs a day from its unmasked prefix."""

    def __init__(self, window: int):
        super().__init__()
        if window < 8 or window % 4 != 0:
            raise ValueError("window must be >= 8 and divisible by 4")
        n = window // 4
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 8, 5, padding=2),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Conv1d(8, 4, 5, padding=2),
            nn.ReLU(),
            nn.AvgPool1d(2),
            nn.Flatten(),
            nn.Linear(n * 4, 12),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(12, n * 4),
            nn.Unflatten(1, (4, n)),
            nn.ConvTranspose1d(4, 8, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(8, 1, 4, stride=2, padding=1),
        )
        mask = torch.ones(1, 1, window)
        mask[:, :, -8:] = 0
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x * self.mask))


class Registry:
    def __init__(self, cfg: dict, root: Path = Path("artifacts/models")):
        if cfg["model"] != "conv1d" or not re.fullmatch(r"[a-zA-Z0-9_-]+", cfg["version"]):
            raise ValueError("unknown model or invalid version")
        self.cfg = cfg
        self.root = root / cfg["model"] / cfg["version"]
        self.manifest = self.root / "manifest.json"

    def metadata(self) -> dict:
        m = read(self.manifest)
        if (
            any(m[k] != self.cfg[k] for k in ("model", "version", "dataset", "training"))
            or m["data_sha"] != SHA
        ):
            raise ValueError("manifest mismatch")
        return m

    def path(self, backend: str) -> Path:
        m = self.metadata()
        path = self.root / m["files"][backend]["name"]
        if path.resolve().parent != self.root.resolve():
            raise ValueError("model outside registry")
        verify(path, m["files"][backend]["sha256"])
        return path

    def record(self, m: dict, backend: str, file: Path) -> None:
        m["files"][backend] = dict(name=file.name, sha256=digest(file.read_bytes()))
        dump(self.manifest, m)

    def save(self, model: nn.Module, params: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "weights.pt"
        torch.save(model.state_dict(), path)
        shape = ["batch", 1, self.cfg["training"]["window"]]
        spec = dict(shape=shape, dtype="float32")
        m = {k: self.cfg[k] for k in ("model", "version", "dataset", "training")}
        m.update(
            **params,
            files={},
            data_sha=SHA,
            data_rev=REV,
            inputs={"kpi": spec},
            outputs={"reconstruction": spec},
        )
        self.record(m, "torch", path)

    def model(self) -> nn.Module:
        net = Autoencoder(self.metadata()["training"]["window"])
        net.load_state_dict(
            torch.load(self.path("torch"), map_location="cpu", weights_only=True), strict=True
        )
        return net.eval()

    def export(self) -> None:
        m = self.metadata()
        path = self.root / "model.onnx"
        axes = {n: {0: "batch"} for n in [*m["inputs"], *m["outputs"]]}
        torch.onnx.export(
            self.model(),
            torch.zeros(1, 1, m["training"]["window"]),
            str(path),
            input_names=list(m["inputs"]),
            output_names=list(m["outputs"]),
            opset_version=17,
            dynamic_axes=axes,
            dynamo=False,
            external_data=False,
        )
        onnx.checker.check_model(str(path), full_check=True)
        self.record(m, "ort", path)
