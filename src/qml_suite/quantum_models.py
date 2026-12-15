from time import perf_counter
import numpy as np


def _imports():
    try:
        from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
        from qiskit.primitives import StatevectorSampler
        from qiskit_machine_learning.state_fidelities import ComputeUncompute
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC, VQC
        from qiskit_machine_learning.optimizers import COBYLA
        from qiskit_machine_learning.utils import algorithm_globals
    except ImportError as exc:
        raise RuntimeError(
            "Qiskit dependencies could not be imported. Activate the project "
            "environment and install requirements.txt. See docs/SETUP.md."
        ) from exc
    return ZZFeatureMap, RealAmplitudes, StatevectorSampler, ComputeUncompute, FidelityQuantumKernel, QSVC, VQC, COBYLA, algorithm_globals


def build_feature_map(n_features: int, reps: int = 2):
    ZZFeatureMap, *_ = _imports()
    return ZZFeatureMap(feature_dimension=n_features, reps=reps, entanglement="linear")


def train_qsvc(X_train, y_train, X_test, feature_reps=2, seed=42):
    ZZFeatureMap, _, StatevectorSampler, ComputeUncompute, FidelityQuantumKernel, QSVC, _, _, _ = _imports()
    feature_map = ZZFeatureMap(
        feature_dimension=X_train.shape[1],
        reps=feature_reps,
        entanglement="linear",
    )
    sampler = StatevectorSampler(default_shots=2048, seed=seed)
    fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)
    model = QSVC(quantum_kernel=kernel)

    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start
    predict_start = perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = perf_counter() - predict_start

    # Explicit matrices are retained as experiment artifacts.
    K_train = kernel.evaluate(x_vec=X_train)
    K_test = kernel.evaluate(x_vec=X_test, y_vec=X_train)
    return model, {
        "predictions": np.asarray(predictions, dtype=int),
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "K_train": K_train,
        "K_test": K_test,
        "feature_map": feature_map,
    }


def train_vqc(X_train, y_train, X_test, feature_reps=2, ansatz_reps=3, maxiter=150, shots=1024, seed=42):
    ZZFeatureMap, RealAmplitudes, StatevectorSampler, _, _, _, VQC, COBYLA, algorithm_globals = _imports()
    algorithm_globals.random_seed = seed  # fixes VQC's random starting weights
    feature_map = ZZFeatureMap(
        feature_dimension=X_train.shape[1],
        reps=feature_reps,
        entanglement="linear",
    )
    ansatz = RealAmplitudes(
        num_qubits=X_train.shape[1],
        reps=ansatz_reps,
        entanglement="linear",
    )
    sampler = StatevectorSampler(default_shots=shots, seed=seed)
    loss_history = []

    def callback(weights, objective_value):
        loss_history.append(float(objective_value))

    model = VQC(
        sampler=sampler,
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=maxiter),
        callback=callback,
    )
    start = perf_counter()
    model.fit(X_train, y_train)
    train_seconds = perf_counter() - start
    predict_start = perf_counter()
    predictions = model.predict(X_test)
    predict_seconds = perf_counter() - predict_start

    return model, {
        "predictions": np.asarray(predictions, dtype=int).reshape(-1),
        "train_seconds": train_seconds,
        "predict_seconds": predict_seconds,
        "loss_history": loss_history,
        "feature_map": feature_map,
        "ansatz": ansatz,
    }
