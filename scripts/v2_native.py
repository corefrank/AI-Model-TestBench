"""Matched precision control for tail latency in the native application."""

from testbench_vision.evidence import FIXED, begin, native
from testbench_vision.runtime import CACHE, engine_file
from testbench_vision.validation import targets


def main() -> None:
    out, reg, cfg = begin("native")
    plans = {}
    for name, t in targets().items():
        if t.backend == "trt":
            q = CACHE / f"{name}.onnx" if t.precision == "int8" else None
            plans[name] = engine_file(reg, t.precision, q)[0]
    for i in range(cfg["repeats"]):
        for name in plans if i % 2 == 0 else reversed(plans):
            native(out / f"{name}-{i}", plans[name], FIXED, cfg["iterations"], cfg["warmup"])


if __name__ == "__main__":
    main()
