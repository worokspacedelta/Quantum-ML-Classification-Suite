import numpy as np
import pytest
from qml_suite.kernel_diagnostics import kernel_target_alignment


def test_perfect_binary_target_alignment():
    y = np.array([1, -1, 1, -1])
    K = np.outer(y, y)
    assert kernel_target_alignment(K, y) == pytest.approx(1.0)


def test_alignment_rejects_wrong_shape():
    with pytest.raises(ValueError):
        kernel_target_alignment(np.eye(3), np.array([1, -1]))
