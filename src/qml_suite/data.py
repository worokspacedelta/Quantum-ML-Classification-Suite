from dataclasses import dataclass
import numpy as np
from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA


@dataclass
class DatasetBundle:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: np.ndarray
    y_all: np.ndarray
    feature_names: list[str]


def _make_raw(name: str, samples: int, seed: int):
    if name == "moons":
        return (*make_moons(n_samples=samples, noise=0.15, random_state=seed), ["feature_1", "feature_2"])
    if name == "circles":
        return (*make_circles(n_samples=samples, noise=0.10, factor=0.5, random_state=seed), ["feature_1", "feature_2"])
    if name == "wine":
        wine = load_wine()
        # Binary classification: classes 0 and 1 only.
        mask = wine.target < 2
        X, y = wine.data[mask], wine.target[mask]
        names = list(wine.feature_names)
        return X, y.astype(int), names
    raise ValueError("dataset must be one of: moons, circles, wine")


def load_dataset(name="moons", samples=120, test_size=0.25, random_state=42):
    X, y, feature_names = _make_raw(name, samples, random_state)

    # Split before fitting transforms to prevent test-set leakage.
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    standardizer = StandardScaler()
    X_train_std = standardizer.fit_transform(X_train_raw)
    X_test_std = standardizer.transform(X_test_raw)

    if name == "wine":
        pca = PCA(n_components=4, random_state=random_state)
        X_train_std = pca.fit_transform(X_train_std)
        X_test_std = pca.transform(X_test_std)
        feature_names = [f"PC{i}" for i in range(1, 5)]

    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
    X_train = angle_scaler.fit_transform(X_train_std)
    X_test = angle_scaler.transform(X_test_std)
    # Values outside the training range are clipped to the valid encoding interval.
    X_train = np.clip(X_train, 0.0, np.pi)
    X_test = np.clip(X_test, 0.0, np.pi)

    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    return DatasetBundle(
        name=name,
        X_train=X_train,
        X_test=X_test,
        y_train=np.asarray(y_train, dtype=int),
        y_test=np.asarray(y_test, dtype=int),
        X_all=X_all,
        y_all=y_all,
        feature_names=feature_names,
    )
