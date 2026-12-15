import argparse
import json
from .config import ExperimentConfig
from .runner import run_experiment


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the Quantum ML Classification Suite."
    )
    parser.add_argument("--dataset", choices=["moons", "circles", "wine"], default="moons")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vqc-maxiter", type=int, default=150)
    parser.add_argument("--shots", type=int, default=1024)
    parser.add_argument("--noise", action="store_true", help="Run the optional noisy QSVC experiment.")
    parser.add_argument("--noise-shots", type=int, default=2048)
    parser.add_argument("--mesh-resolution", type=int, default=12,
                        help="Decision-boundary grid size; higher is much slower.")
    return parser


def main():
    args = build_parser().parse_args()
    if args.samples < 40:
        raise SystemExit("--samples must be at least 40 for a meaningful train/test split.")
    config = ExperimentConfig(
        dataset=args.dataset,
        samples=args.samples,
        test_size=args.test_size,
        random_state=args.seed,
        vqc_maxiter=args.vqc_maxiter,
        shots=args.shots,
        run_noise=args.noise,
        noise_shots=args.noise_shots,
        mesh_resolution=args.mesh_resolution,
    )
    results = run_experiment(config)
    print(json.dumps({
        "dataset": results["dataset"],
        "sample_counts": {"train": results["n_train"], "test": results["n_test"]},
        "metrics": {
            name: {
                "accuracy": value["accuracy"],
                "f1_macro": value["f1_macro"],
                "train_seconds": value.get("train_seconds"),
            }
            for name, value in results["models"].items()
        },
        "results_file": f"outputs/metrics/{args.dataset}_results.json",
    }, indent=2))


if __name__ == "__main__":
    main()
