"""Static batch-one runners. Host calls own their result. Device buffers are borrowed."""

from dataclasses import dataclass
from pathlib import Path
import json
import subprocess
from time import perf_counter
import numpy as np
import onnx
import onnxruntime as ort
import torch
from ai_model_testbench.backends import Backend, backend
from ai_model_testbench.io_utils import digest, dump, read, verify
from .artifacts import VisionRegistry

CACHE = Path("artifacts/v2")
INPUT = (1, 3, 416, 416)
OUTPUT = (1, 3549, 85)


@dataclass(frozen=True)
class Target:
    backend: str
    device: str = "cuda"
    precision: str = "fp32"
    binding: str = "run"

    def __post_init__(self) -> None:
        if (
            self.backend not in ("torch", "ort", "trt")
            or self.device not in ("cpu", "cuda")
            or self.precision not in ("fp32", "fp16", "int8")
            or (self.backend == "trt" and self.device != "cuda")
            or (self.precision != "fp32" and self.backend != "trt")
            or self.binding not in ("run", "input", "dynamic", "reuse")
            or (self.binding != "run" and (self.backend, self.device) != ("ort", "cuda"))
        ):
            raise ValueError(self)


def require_cuda() -> None:
    if not torch.cuda.is_available() or torch.cuda.current_device() != 0:
        raise RuntimeError("CUDA device 0 required")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def cache_key(reg: VisionRegistry, model: Path, precision: str) -> dict:
    import tensorrt as trt

    cfg = read(Path("configs/v2.json"))
    gpu = torch.cuda.get_device_properties(0)
    return dict(
        source=digest(reg.path("ort").read_bytes()),
        onnx=digest(model.read_bytes()),
        version=reg.cfg["version"],
        trt=trt.__version__,
        precision=precision,
        gpu=gpu.name,
        sm=[gpu.major, gpu.minor],
        uuid=str(gpu.uuid),
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            text=True,
        ).strip(),
        cuda=torch.version.cuda,
        tf32=cfg["tf32"],
        workspace_mib=cfg["workspace_mib"],
        profile=list(INPUT),
        builder=1,
    )


def verified_engine(path: Path, key: dict) -> bytes:
    m = read(path.with_suffix(".json"))
    if m["key"] != key:
        raise ValueError("engine configuration mismatch")
    data = path.read_bytes()
    if digest(data) != m["sha256"]:
        raise ValueError("engine SHA256")
    return data


def engine_file(reg: VisionRegistry, precision: str, qdq: Path | None = None) -> tuple[Path, dict]:
    import tensorrt as trt

    require_cuda()
    if precision not in ("fp32", "fp16", "int8") or (precision == "int8") != (qdq is not None):
        raise ValueError("precision or QDQ mismatch")
    model = reg.path("ort")
    if qdq is not None:
        if qdq.resolve().parent != CACHE.resolve():
            raise ValueError("local QDQ required")
        info = read(qdq.with_suffix(".json"))
        if info["source"] != digest(model.read_bytes()) or info["split"] != digest(
            Path("configs/coco_v2.json").read_bytes()
        ):
            raise ValueError("QDQ source changed")
        verify(qdq, info["sha256"])
        model = qdq
    key = cache_key(reg, model, precision)
    path = CACHE / (precision + "-" + digest(json.dumps(key, sort_keys=True).encode()) + ".plan")
    if path.exists():
        verified_engine(path, key)
        return path, key
    CACHE.mkdir(exist_ok=True, parents=True)
    onnx.checker.check_model(str(model), full_check=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(model.read_bytes()):
        raise ValueError([str(parser.get_error(i)) for i in range(parser.num_errors)])
    cfg = builder.create_builder_config()
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, key["workspace_mib"] << 20)
    if not key["tf32"]:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    if precision == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    # Explicit Q/DQ supplies scales. No calibrator or implicit INT8 mode.
    start = perf_counter()
    plan = builder.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    elapsed = perf_counter() - start
    data = bytes(plan)
    with path.open("xb") as f:
        f.write(data)
    dump(
        path.with_suffix(".json"),
        dict(key=key, sha256=digest(data), bytes=len(data), build_s=elapsed),
    )
    return path, key


class GPU(Backend):
    device = "cuda"

    def __init__(
        self,
        reg: VisionRegistry,
        target: Target,
        qdq: Path | None = None,
        profile: Path | None = None,
    ):
        super().__init__(reg)
        self.target = target
        self.qdq = qdq
        self.profile = profile
        self.provider = {"torch": "torch.cuda", "ort": "CUDAExecutionProvider", "trt": "TensorRT"}[
            target.backend
        ]

    def load(self) -> None:
        require_cuda()
        if self.session is not None:
            raise RuntimeError("already loaded")
        if torch.get_num_threads() != 1:
            torch.set_num_threads(1)
        self.stream = torch.cuda.current_stream()
        if self.target.backend == "torch":
            self.session = self.reg.model().eval().cuda()
            return
        if self.target.backend == "ort":
            if self.provider not in ort.get_available_providers():
                raise RuntimeError("CUDA provider unavailable")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            if self.profile:
                opts.enable_profiling = True
                opts.profile_file_prefix = str(self.profile / "ort")
                opts.optimized_model_filepath = str(self.profile / "optimized.onnx")
            sess = ort.InferenceSession(
                str(self.reg.path("ort")),
                opts,
                providers=[
                    (
                        self.provider,
                        {
                            "device_id": 0,
                            "use_tf32": 0,
                            "user_compute_stream": str(self.stream.cuda_stream),
                        },
                    )
                ],
            )
            sess.disable_fallback()
            if sess.get_providers()[0] != self.provider:
                raise RuntimeError("CUDA session fallback")
            if [
                (n.name, tuple(n.shape), n.type) for n in sess.get_inputs() + sess.get_outputs()
            ] != [("images", INPUT, "tensor(float)"), ("predictions", OUTPUT, "tensor(float)")]:
                raise ValueError("ORT metadata mismatch")
            self.session = sess
            if self.target.binding == "run":
                return
            self.x = torch.empty(INPUT, device="cuda")
            self.binding = sess.io_binding()
            self.binding.bind_input("images", "cuda", 0, np.float32, INPUT, self.x.data_ptr())
            if self.target.binding == "reuse":
                self.y = torch.empty(OUTPUT, device="cuda")
                self.binding.bind_output(
                    "predictions", "cuda", 0, np.float32, OUTPUT, self.y.data_ptr()
                )
            return
        import tensorrt as trt

        self.path, key = engine_file(self.reg, self.target.precision, self.qdq)
        data = verified_engine(self.path, key)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        start = perf_counter()
        engine = self.runtime.deserialize_cuda_engine(data)
        self.deserialize_ms = (perf_counter() - start) * 1e3
        if engine is None or engine.num_io_tensors != 2:
            raise RuntimeError("invalid engine")
        self.engine = engine
        ctx = engine.create_execution_context()
        if ctx is None:
            raise RuntimeError("no context")
        self.x = torch.empty(INPUT, device="cuda")
        self.y = torch.empty(OUTPUT, device="cuda")
        for name, buf, mode in [
            ("images", self.x, trt.TensorIOMode.INPUT),
            ("predictions", self.y, trt.TensorIOMode.OUTPUT),
        ]:
            if (
                engine.get_tensor_mode(name) != mode
                or engine.get_tensor_dtype(name) != trt.float32
                or tuple(engine.get_tensor_shape(name)) != tuple(buf.shape)
                or engine.get_tensor_format(name) != trt.TensorFormat.LINEAR
                or not ctx.set_tensor_address(name, buf.data_ptr())
            ):
                raise ValueError("TensorRT IO mismatch")
        self.session = ctx
        if self.profile:
            layers = engine.create_engine_inspector().get_engine_information(
                trt.LayerInformationFormat.JSON
            )
            (
                self.profile / ((self.qdq.stem if self.qdq else self.target.precision) + ".json")
            ).write_text(layers, encoding="utf8")

    def enqueue(self) -> torch.Tensor:
        """Caller fills x on this stream and consumes y before next enqueue."""
        if self.session is None or torch.cuda.current_stream() != self.stream:
            raise RuntimeError("inactive or wrong stream")
        if self.target.backend == "trt":
            if not self.session.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("enqueue failed")
        elif self.target.binding == "reuse":
            self.session.run_with_iobinding(self.binding)
        else:
            raise ValueError("requires reusable device buffers")
        return self.y

    @torch.inference_mode()
    def run(self, x: dict) -> dict:
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("wrong stream")
        a = x["images"]
        if self.target.backend == "torch":
            y = self.session(torch.from_numpy(a).cuda()).cpu().numpy()
        elif self.target.backend == "ort" and self.target.binding == "run":
            y = self.session.run(["predictions"], x)[0]
        else:
            self.x.copy_(torch.from_numpy(a))
            if self.target.binding in ("input", "dynamic"):
                self.binding.clear_binding_outputs()
                self.binding.bind_output(
                    "predictions", "cpu" if self.target.binding == "input" else "cuda"
                )
                self.session.run_with_iobinding(self.binding)
                y = self.binding.copy_outputs_to_cpu()[0]
            else:
                y = self.enqueue().cpu().numpy()
        return {"predictions": y}

    def synchronize(self) -> None:
        if self.session is None:
            raise RuntimeError("inactive backend")
        self.stream.synchronize()

    def close(self) -> None:
        if self.session is not None:
            self.stream.synchronize()
            if self.profile and self.target.backend == "ort":
                self.session.end_profiling()
            self.binding = self.session = self.engine = self.runtime = self.logger = None
            self.x = self.y = None


def runner(reg: VisionRegistry, t: Target, **kwargs) -> Backend:
    return backend(t.backend, reg) if t.device == "cpu" else GPU(reg, t, **kwargs)
