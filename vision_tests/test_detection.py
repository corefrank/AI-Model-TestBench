from contextlib import ExitStack
import numpy as np
import pytest
import cv2
from ai_model_testbench.backends import backend
from ai_model_testbench.benchmark import measure
from ai_model_testbench.compare import compare
from testbench_vision.artifacts import VisionRegistry
from testbench_vision.detection import ObjectDetectionTask


@pytest.fixture(scope="session")
def vision(pytestconfig):
    cfg = pytestconfig.bench
    cv2.setNumThreads(1)
    task = ObjectDetectionTask(cfg)
    reg = VisionRegistry(cfg)
    with ExitStack() as stack:
        sessions = {k: stack.enter_context(backend(k, reg)) for k in cfg["backends"]}
        scores = {}
        errors = []
        predictions = {k: [] for k in sessions}
        for i, img in task.images.items():
            x = task.preprocess(img)
            outs = {k: s.infer(x) for k, s in sessions.items()}
            errors.append(compare(outs["torch"], outs["ort"], cfg["policy"]))
            for k in sessions:
                predictions[k].extend(task.detections(i, task.postprocess(x, outs[k])))
        for k in sessions:
            scores[k] = task.evaluate(task.ids, predictions[k])
        yield task, sessions, scores, errors


@pytest.mark.smoke
def test_decode(vision):
    task, *_ = vision
    x = task.preprocess(np.zeros((208, 208, 3), dtype=np.uint8))
    out = np.zeros((1, 3549, 85), dtype=np.float32)
    boxes, _, _ = task.postprocess(x, {"predictions": out})
    assert not len(boxes)
    out[0, :2, 4:6] = 1
    out[0, 1, 0] = -1
    boxes, _, _ = task.postprocess(x, {"predictions": out})
    np.testing.assert_allclose(boxes, [[-2, -2, 4, 4]])


@pytest.mark.accuracy
def test_coco(vision, engine, record):
    result = vision[2][engine]
    record(**result)
    assert result["images"] == 20 and 0 < result["map"] <= 1


@pytest.mark.parity
def test_parity(vision, pair, cfg, record):
    task, _, scores, errors = vision
    delta = abs(scores[pair[0]]["map"] - scores[pair[1]]["map"])
    record(ids=task.ids, errors=errors, delta=delta)
    assert all(row["allclose"] for row in errors)
    assert delta <= cfg["policy"]["map_delta"]


@pytest.mark.robustness
def test_robustness(vision, engine, change, cfg, record):
    task, sessions, scores, _ = vision
    detections = []
    for i in task.ids:
        x = task.preprocess(task.perturb(i, *change))
        out = sessions[engine].infer(x)
        detections.extend(task.detections(i, task.postprocess(x, out)))
    result = task.evaluate(task.ids, detections)
    record(
        kind=change[0],
        strength=change[1],
        clean=scores[engine],
        changed=result,
        drop=scores[engine]["map"] - result["map"],
    )
    assert 0 <= result["map"] <= 1


@pytest.mark.performance
def test_performance(vision, engine, cfg, record):
    task = vision[0]
    reg = VisionRegistry(cfg)
    b = cfg["benchmark"]
    runs = [
        measure(lambda: backend(engine, reg), task, task.images[task.ids[0]], b)
        for _ in range(b["repeats"])
    ]
    record(runs=runs, image_id=task.ids[0])
    assert all(r["batch"] == 1 and r["throughput"] > 0 for r in runs)
