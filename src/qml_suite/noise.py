"""Optional noisy QSVC experiment using Qiskit Aer.

This is an explicit simulator noise experiment. It does not represent a
particular physical quantum processor.
"""
import numpy as np


def train_noisy_qsvc(X_train, y_train, X_test, feature_reps=2,
                     cx_probability=0.015, readout_probability=0.03, shots=2048,
                     seed=42):
    try:
        from qiskit.circuit.library import ZZFeatureMap
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_aer import AerSimulator
        from qiskit_aer.primitives import SamplerV2 as AerSampler
        from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
        from qiskit_machine_learning.state_fidelities import ComputeUncompute
        from qiskit_machine_learning.kernels import FidelityQuantumKernel
        from qiskit_machine_learning.algorithms import QSVC
    except ImportError as exc:
        raise RuntimeError(
            "Noisy QSVC requires compatible qiskit-aer, qiskit-algorithms, "
            "and qiskit-machine-learning installations."
        ) from exc

    feature_map = ZZFeatureMap(
        feature_dimension=X_train.shape[1],
        reps=feature_reps,
        entanglement="linear",
    )
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(cx_probability, 2), ["cx"]
    )
    p = readout_probability
    readout = ReadoutError([[1-p, p], [p, 1-p]])
    noise_model.add_all_qubit_readout_error(readout)

    # Shots go in default_shots; the pass manager breaks ZZFeatureMap into
    # basis gates so Aer can run it and the CX noise is actually applied.
    sampler = AerSampler(
        default_shots=shots,
        seed=seed,
        options={"backend_options": {"noise_model": noise_model}},
    )
    pass_manager = generate_preset_pass_manager(
        optimization_level=1,
        backend=AerSimulator(noise_model=noise_model),
        basis_gates=["cx", "rz", "sx", "x"],
        seed_transpiler=seed,
    )
    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pass_manager)
    kernel = FidelityQuantumKernel(
        feature_map=feature_map, fidelity=fidelity,
        evaluate_duplicates="all",  # measure the diagonal too, under noise
    )
    model = QSVC(quantum_kernel=kernel)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    K_train = kernel.evaluate(x_vec=X_train)
    K_test = kernel.evaluate(x_vec=X_test, y_vec=X_train)

    # Normalise using the measured diagonal, guarding against zero values.
    diagonal = np.clip(np.diag(K_train), 1e-12, None)
    K_train_norm = K_train / np.sqrt(np.outer(diagonal, diagonal))
    test_diag = np.clip(np.diag(kernel.evaluate(x_vec=X_test)), 1e-12, None)
    K_test_norm = K_test / np.sqrt(np.outer(test_diag, diagonal))
    return model, {
        "predictions": np.asarray(predictions, dtype=int),
        "K_train": K_train,
        "K_test": K_test,
        "K_train_normalized": K_train_norm,
        "K_test_normalized": K_test_norm,
        "noise_parameters": {
            "cx_depolarizing_probability": cx_probability,
            "readout_error_probability": readout_probability,
            "shots": shots,
        },
    }
