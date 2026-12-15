"""Small diagnostic helpers for quantum-kernel experiments."""
import numpy as np


def kernel_target_alignment(kernel: np.ndarray, labels: np.ndarray) -> float:
    """Return centred-free kernel-target alignment against yy^T.

    A value near 1 means the kernel matrix is strongly aligned with the
    ideal binary label kernel. This is a diagnostic, not a test accuracy.
    """
    K = np.asarray(kernel, dtype=float)
    y = np.asarray(labels).reshape(-1)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] != y.size:
        raise ValueError("kernel must be square and match the label count")
    if not np.all(np.isfinite(K)):
        raise ValueError("kernel contains non-finite values")
    target = np.outer(y, y).astype(float)
    denom = np.linalg.norm(K, "fro") * np.linalg.norm(target, "fro")
    if denom == 0:
        raise ValueError("alignment is undefined for a zero-norm kernel or target")
    return float(np.sum(K * target) / denom)
