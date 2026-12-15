from abc import ABC, abstractmethod
from typing import Self
import numpy as np
import torch
import onnxruntime as ort
from .registry import Registry

TensorDict = dict[str, np.ndarray]


def check(tensors: TensorDict, specs: dict, dims: dict) -> None:
    if tensors.keys() != specs.keys():
        raise ValueError(f"tensor names: expected {list(specs)}, got {list(tensors)}")
    for name, array in tensors.items():
        spec = specs[name]
        if not isinstance(array, np.ndarray) or array.dtype != np.dtype(spec["dtype"]):
            raise TypeError(f"{name} dtype expected {spec['dtype']}")
        shape = spec["shape"]
        if array.ndim != len(shape):
            raise ValueError(f"{name} rank")
        for dim, size in zip(shape, array.shape):
            expected = dims.setdefault(dim, size) if isinstance(dim, str) else dim
            if not size or expected not in (None, size):
                raise ValueError(f"{name} shape {array.shape} != {shape}")
        if not np.isfinite(array).all():
            raise ValueError(f"nonfinite tensor {name}")


class Backend(ABC):
    session = None
    device = "cpu"

    def __init__(self, registry: Registry, threads: int = 1):
        self.reg = registry
        self.threads = threads
        meta = registry.metadata()
        self.inputs = meta["inputs"]
        self.outputs = meta["outputs"]

    def __enter__(self) -> Self:
        self.load()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def close(self) -> None:
        self.session = None

    def input_metadata(self) -> dict:
        return self.inputs

    def output_metadata(self) -> dict:
        return self.outputs

    def warmup(self, x: TensorDict, count: int) -> None:
        for _ in range(count):
            self.infer(x)

    def infer(self, x: TensorDict) -> TensorDict:
        if self.session is None:
            raise RuntimeError("inactive backend")
        dims = {}
        check(x, self.inputs, dims)
        y = self.run(x)
        check(y, self.outputs, dims)
        return y

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def run(self, x: TensorDict) -> TensorDict: ...


class PyTorchBackend(Backend):
    provider = "torch.cpu"

    def load(self) -> None:
        torch.set_num_threads(self.threads)
        self.session = self.reg.model()

    @torch.inference_mode()
    def run(self, x: TensorDict) -> TensorDict:
        out = self.session(
            *(torch.from_numpy(x[k] if x[k].flags.writeable else x[k].copy()) for k in self.inputs)
        )
        if isinstance(out, dict):
            return {k: v.numpy() for k, v in out.items()}
        values = (out,) if isinstance(out, torch.Tensor) else out
        return dict(zip(self.outputs, (v.numpy() for v in values), strict=True))


class ONNXRuntimeBackend(Backend):
    provider = "CPUExecutionProvider"

    def options(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        return opts

    def load(self) -> None:
        if self.provider not in ort.get_available_providers():
            raise RuntimeError(f"unavailable provider: {self.provider}")
        session = ort.InferenceSession(
            str(self.reg.path("ort")), self.options(), providers=[self.provider]
        )
        session.disable_fallback()
        if session.get_providers() != [self.provider]:
            raise RuntimeError("provider mismatch")
        for nodes, specs in [
            (session.get_inputs(), self.inputs),
            (session.get_outputs(), self.outputs),
        ]:
            actual = {
                n.name: dict(
                    shape=n.shape,
                    dtype={"tensor(float)": "float32", "tensor(int64)": "int64"}.get(
                        n.type, n.type
                    ),
                )
                for n in nodes
            }
            if actual != specs:
                raise ValueError(f"graph metadata mismatch {actual} != {specs}")
        self.session = session

    def run(self, x: TensorDict) -> TensorDict:
        return dict(zip(self.outputs, self.session.run(list(self.outputs), x), strict=True))


def backend(name: str, reg: Registry, threads: int = 1) -> Backend:
    kinds = {"torch": PyTorchBackend, "ort": ONNXRuntimeBackend}
    if name not in kinds or reg.cfg["device"] != "cpu" or threads < 1:
        raise ValueError("unsupported backend/device/threads")
    return kinds[name](reg, threads)
