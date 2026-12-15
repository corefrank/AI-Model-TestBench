from collections import Counter
from contextlib import ExitStack
from time import perf_counter
from .backends import backend
from .registry import Registry
from .tasks import AnomalyDetectionTask


class Resources:
    """Own one evaluation data view and its sessions."""

    def __init__(self, cfg: dict, counts: Counter):
        start = perf_counter()
        self.cfg = cfg
        self.counts = counts
        self.reg = Registry(cfg)
        self.task = AnomalyDetectionTask(self.reg.metadata())
        self.parts = self.task.load_dataset()
        counts["data_loads"] += 1
        self.raw, self.y, self.ts = self.task.generate_test_inputs(self.parts)
        self.x = self.task.preprocess(self.raw)
        counts["preprocess"] += 1
        self.stack = ExitStack()
        self.sessions = {}
        self.initial_state = {}
        counts["prepare_s"] += perf_counter() - start

    def session(self, name: str):
        if name not in self.sessions:
            start = perf_counter()
            self.sessions[name] = self.stack.enter_context(backend(name, self.reg))
            if name == "torch":
                self.initial_state[name] = self.model_state()
            self.counts["model_loads"] += 1
            self.counts["prepare_s"] += perf_counter() - start
        return self.sessions[name]

    def evaluate(self, name: str, raw=None) -> tuple:
        if raw is not None:
            self.counts["perturbed_or_prefix_preprocess"] += 1
        x = self.x if raw is None else self.task.preprocess(raw)
        out = self.session(name).infer(x)
        scores = self.task.postprocess(x, out)
        n = len(scores[0])
        self.counts["windows"] += n
        return self.task.evaluate(self.y[:n], scores), out, scores[1]

    def model_state(self) -> tuple:
        net = self.sessions["torch"].session
        if net is None:
            return ()
        return (
            tuple(m.training for m in net.modules()),
            tuple((id(p), p._version) for p in [*net.parameters(), *net.buffers()]),
        )

    def close(self) -> None:
        self.stack.close()
