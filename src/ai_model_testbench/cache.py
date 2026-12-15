"""Session-local cache, keyed by configuration and actual file content."""

from collections import Counter
from copy import copy, deepcopy
import json
from contextlib import contextmanager
from typing import Iterator
import torch
from .io_utils import DATA, digest
from .registry import Registry
from .resources import Resources


def fingerprint(cfg: dict) -> str:
    reg = Registry(cfg)
    paths = [DATA, reg.manifest, *[reg.path(name) for name in cfg["backends"]]]
    return digest(
        json.dumps(cfg, sort_keys=True).encode()
        + b"".join(digest(p.read_bytes()).encode() for p in paths)
    )


class Pool:
    def __init__(self, counts: Counter):
        self.counts = counts
        self.cached = None
        self.key = None

    def close(self) -> None:
        if self.cached is not None:
            self.cached.close()
            self.cached = None

    @contextmanager
    def use(self, cfg: dict, reuse: bool) -> Iterator[Resources]:
        key = fingerprint(cfg)
        if not reuse or self.cached is None or key != self.key:
            self.close()
            self.cached = Resources(deepcopy(cfg), self.counts)
            self.key = key
        base = self.cached
        for a in (base.raw, base.y, base.ts, *base.x.values()):
            a.flags.writeable = False
        view = copy(base)
        view.cfg = deepcopy(cfg)
        view.task = deepcopy(base.task)
        view.parts = tuple(d.copy(deep=True) for d in base.parts)
        view.x = {k: v.view() for k, v in base.x.items()}
        view.raw, view.y, view.ts = base.raw.view(), base.y.view(), base.ts.view()
        torch.set_num_threads(1)
        try:
            yield view
        except BaseException:
            self.close()
            raise
        finally:
            if (
                not reuse
                or ("torch" in base.sessions and base.model_state() != base.initial_state["torch"])
                or any(s.session is None for s in base.sessions.values())
            ):
                self.close()
