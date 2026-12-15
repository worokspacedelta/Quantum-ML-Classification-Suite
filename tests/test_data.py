import numpy as np
from qml_suite.data import load_dataset


def test_moons_shapes_and_ranges():
    data = load_dataset("moons", samples=120, test_size=0.25, random_state=7)
    assert data.X_train.shape == (90, 2)
    assert data.X_test.shape == (30, 2)
    assert set(np.unique(data.y_train)) == {0, 1}
    assert np.min(data.X_train) >= 0.0
    assert np.max(data.X_train) <= np.pi


def test_wine_has_four_encoded_features():
    data = load_dataset("wine", random_state=7)
    assert data.X_train.shape[1] == 4
    assert set(np.unique(data.y_train)) == {0, 1}
