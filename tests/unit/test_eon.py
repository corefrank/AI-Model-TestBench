import numpy as np
import pytest
from ai_model_testbench.eon import windows, scores, metrics


def test_alignment():
    x = windows(np.arange(6), dict(mean=1, std=2, training=dict(window=4)))
    assert x.shape == (3, 1, 4)
    np.testing.assert_array_equal(scores(x, np.zeros_like(x)), [1, 2.25, 4])
    assert metrics(np.array([0, 1, 1]), np.array([1, 2, 3]), 1)["f1"] == 1


@pytest.mark.parametrize("x", [np.arange(3), np.array([1, 2, 3, np.nan])])
def test_bad_series(x):
    with pytest.raises(ValueError):
        windows(x, dict(training=dict(window=4)))
