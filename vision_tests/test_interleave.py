import numpy as np
import pytest
from testbench_vision.detection import ObjectDetectionTask


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 2, 0)])
def test_interleaved_coordinates(cfg, order):
    task = ObjectDetectionTask(cfg)
    sizes = [(104, 208), (416, 208), (832, 416)]
    frames = [task.preprocess(np.zeros((*size, 3), np.uint8)) for size in sizes]
    output = np.zeros((1, 3549, 85), np.float32)
    output[0, 0, 4:6] = 1
    for i in order:
        boxes, _, _ = task.postprocess(frames[i], {"predictions": output})
        np.testing.assert_allclose(boxes, np.array([[-4, -4, 8, 8]]) * max(sizes[i]) / 416)
