"""Differential evaluation. Record every candidate before deciding acceptance."""

from dataclasses import asdict
from pathlib import Path
import numpy as np
from ai_model_testbench.compare import compare
from ai_model_testbench.io_utils import read, dump, digest
from .artifacts import VisionRegistry, DATA
from .dataset import extend, IMAGES
from .detection import ObjectDetectionTask
from .runtime import Target, CACHE, runner, INPUT, OUTPUT, engine_file
from .evidence import begin, native


def targets() -> dict[str, Target]:
    return {
        "torch-cpu": Target("torch", "cpu"),
        "ort-cpu": Target("ort", "cpu"),
        "torch": Target("torch"),
        "ort": Target("ort"),
        "fp32": Target("trt"),
        "fp16": Target("trt", precision="fp16"),
        "minmax": Target("trt", precision="int8"),
        "neck": Target("trt", precision="int8"),
        "entropy": Target("trt", precision="int8"),
        **{mode: Target("ort", binding=mode) for mode in ("input", "dynamic", "reuse")},
    }


def candidate(reg: VisionRegistry, name: str, profile: Path | None = None):
    t = targets()[name]
    return runner(
        reg, t, qdq=CACHE / f"{name}.onnx" if t.precision == "int8" else None, profile=profile
    )


def decision(ref: dict, metrics: dict, prec: str, policy: dict, exact: bool) -> dict:
    change = {}
    passed = exact or prec != "fp32"
    for n in ("20", "100"):
        delta = {k: ref[n][k] - metrics[n][k] for k in ("map", "ap50")}
        change[n] = delta
        for k, value in delta.items():
            loss = abs(value) if prec == "fp32" else value
            passed = passed and loss <= policy[k + "_drop"][prec]
    return dict(drop=change, passed=bool(passed))


def difference(left: list, right: list) -> dict:
    """Match by descending reference score to the closest free box (IoU >= .5)."""
    remaining = list(right)
    pairs = []
    for a in sorted(left, key=lambda r: -r["score"]):
        if not remaining:
            break
        x, y, w, h = a["bbox"]

        def iou(b: dict) -> float:
            u, v, s, t = b["bbox"]
            overlap = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))
            return overlap / max(w * h + s * t - overlap, 1e-9)

        b = max(remaining, key=iou)
        if iou(b) >= 0.5:
            remaining.remove(b)
            pairs.append((a, b))
    return dict(
        matched=len(pairs),
        missing=len(left) - len(pairs),
        extra=len(remaining),
        classes=sum(a["category_id"] != b["category_id"] for a, b in pairs),
        max_score=max((abs(a["score"] - b["score"]) for a, b in pairs), default=0),
        max_box=max(
            (float(np.max(np.abs(np.subtract(a["bbox"], b["bbox"])))) for a, b in pairs), default=0
        ),
    )


def evaluate(task: ObjectDetectionTask, det: dict) -> dict:
    return {
        str(n): task.evaluate(task.ids[:n], [d.copy() for i in task.ids[:n] for d in det[i]])
        for n in (20, 100)
    }


def cpp(out: Path, reg: VisionRegistry, task: ObjectDetectionTask) -> tuple[dict, list]:
    paths = out / "inputs.txt"
    paths.write_text(
        "".join(
            str((DATA if j < 20 else IMAGES) / task.gt.imgs[i]["file_name"]) + "\n"
            for j, i in enumerate(task.ids)
        )
    )
    plan, _ = engine_file(reg, "fp32")
    native(out / "cpp", plan, paths, len(task.ids), 2, "raw", 2, 2)
    folder = out / "cpp/csv"
    det = {i: [] for i in task.ids}
    for j, label, score, *box in np.loadtxt(
        folder / "boxes.csv", skiprows=1, delimiter=",", ndmin=2
    ):
        det[task.ids[int(j)]].append(
            dict(
                image_id=task.ids[int(j)],
                category_id=task.classes[int(label)],
                score=score,
                bbox=box,
            )
        )
    errors = []
    for j, i in enumerate(task.ids):
        x = task.preprocess(task.images[i])["images"]
        z = np.fromfile(folder / f"{j}.in", np.float32).reshape(INPUT)
        y = np.fromfile(folder / f"{j}.out", np.float32).reshape(OUTPUT)
        np.save(out / f"cpp-{i}.npy", y)
        errors.append(float(np.max(np.abs(x - z))))
    return det, errors


def main() -> None:
    out, reg, cfg = begin("accuracy")
    task = ObjectDetectionTask(reg.cfg)
    extend(task)
    results = {}
    boxes = {}
    refs = {
        "ort-cpu": "torch-cpu",
        "torch": "torch-cpu",
        "ort": "torch",
        "fp32": "ort",
        "fp16": "fp32",
        "minmax": "fp32",
        "entropy": "fp32",
        "neck": "fp32",
        "cpp": "fp32",
        "reuse": "ort",
        "input": "ort",
        "dynamic": "ort",
    }
    for name in [*targets(), "cpp"]:
        print(name, flush=True)
        det = {}
        meta = {}
        errors = []
        if name == "cpp":
            det, errors = cpp(out, reg, task)
            meta = dict(language="cpp", backend="trt", precision="fp32", device="cuda")
        else:
            t = targets()[name]
            meta = asdict(t) | dict(language="python")
            with candidate(reg, name, out if t.backend == "trt" else None) as s:
                if t.backend == "trt":
                    meta.update(engine=read(s.path.with_suffix(".json")))
                for i, img in task.images.items():
                    x = task.preprocess(img)
                    y = s.infer(x)
                    np.save(out / f"{name}-{i}.npy", y["predictions"])
                    det[i] = task.detections(i, task.postprocess(x, y))
        boxes[name] = det
        dump(out / f"{name}-boxes.json", det)
        metrics = evaluate(task, det)
        row = dict(meta=meta, metrics=metrics, input_max=max(errors, default=0))
        if name in refs:
            ref = refs[name]
            rows = []
            for i in task.ids:
                a, b = [
                    {"predictions": np.load(out / f"{k}-{i}.npy", allow_pickle=False)}
                    for k in (ref, name)
                ]
                rows.append(
                    dict(
                        id=i,
                        **compare(a, b, reg.cfg["policy"]),
                        **difference(boxes[ref][i], det[i]),
                        sha=digest(b["predictions"].tobytes()),
                    )
                )
            dump(out / f"{name}-diff.json", rows)
            exact = all(r["allclose"] for r in rows)
            gate = decision(results[ref]["metrics"], metrics, meta["precision"], cfg, exact)
            if name == "cpp":
                gate["passed"] &= max(errors) == 0 and all(
                    r["classes"] + r["extra"] + r["missing"] == 0
                    and r["max_score"] <= 0.001
                    and r["max_box"] <= 0.001
                    for r in rows
                )
            row.update(
                ref=ref,
                gate=gate,
                max_abs=max(r["max_abs"] for r in rows),
                mean_abs=float(np.mean([r["mean_abs"] for r in rows])),
                allclose=exact,
                max_relative=max(r["max_relative"] for r in rows),
                **{k: sum(r[k] for r in rows) for k in ("classes", "missing", "extra", "matched")},
                max_score=max(r["max_score"] for r in rows),
                max_box=max(r["max_box"] for r in rows),
            )
        results[name] = row
        dump(out / "quality.json", results)
    failures = [k for k, r in results.items() if not r.get("gate", {}).get("passed", True)]
    if failures:
        raise RuntimeError(f"rejected candidates: {failures}")


if __name__ == "__main__":
    main()
