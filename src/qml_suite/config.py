from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "moons"
    samples: int = 120
    test_size: float = 0.25
    random_state: int = 42
    feature_reps: int = 2
    ansatz_reps: int = 3
    vqc_maxiter: int = 150
    shots: int = 1024
    mesh_resolution: int = 12
    run_noise: bool = False
    noise_shots: int = 2048
    cx_depolarizing_probability: float = 0.015
    readout_error_probability: float = 0.03
