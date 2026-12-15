"""Projected quantum kernel features (exact statevector simulator).

This is a supplementary Project 20 experiment. It maps each input through
ZZFeatureMap, measures local Pauli X/Y/Z expectations, then trains a classical
RBF SVM on those projected features. It is not a hardware measurement and its
results must be generated separately before being quoted in the report.
"""
from __future__ import annotations
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


def projected_pauli_features(X: np.ndarray, feature_map) -> np.ndarray:
    """Return [<X_i>, <Y_i>, <Z_i>] for each qubit using Statevector."""
    try:
        from qiskit.quantum_info import Statevector, SparsePauliOp
    except ImportError as exc:
        raise RuntimeError("Projected features require Qiskit.") from exc
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != feature_map.num_qubits:
        raise ValueError("X feature count must match feature-map qubit count")
    parameters = list(feature_map.parameters)
    rows = []
    for sample in X:
        bound = feature_map.assign_parameters(dict(zip(parameters, sample)), inplace=False)
        state = Statevector.from_instruction(bound)
        values = []
        n = feature_map.num_qubits
        for qubit in range(n):
            for pauli in "XYZ":
                label = ["I"] * n
                # Qiskit Pauli labels are ordered from the highest qubit to q0.
                label[n - 1 - qubit] = pauli
                observable = SparsePauliOp("".join(label))
                values.append(float(np.real(state.expectation_value(observable))))
        rows.append(values)
    return np.asarray(rows, dtype=float)


def evaluate_projected_kernel(X_train, y_train, X_test, y_test, feature_map):
    """Train an RBF SVM on local Pauli expectation features."""
    Z_train = projected_pauli_features(X_train, feature_map)
    Z_test = projected_pauli_features(X_test, feature_map)
    model = SVC(kernel="rbf", C=1.0, gamma="scale")
    model.fit(Z_train, y_train)
    pred = model.predict(Z_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "train_features": Z_train,
        "test_features": Z_test,
        "predictions": np.asarray(pred, dtype=int),
        "model": model,
    }
