# Experiment sequence

Run the experiments in this order. The Python package is the canonical,
reproducible implementation; notebooks may be added as presentation layers.

1. `python main.py --dataset moons` — classical baselines, QSVC and VQC.
2. `python main.py --dataset circles` — a second nonlinear synthetic dataset.
3. `python main.py --dataset wine` — four-feature binary real-world dataset.
4. `python main.py --dataset moons --noise` — optional Aer noise experiment.

For a quick smoke run while debugging, reduce VQC iterations:
`python main.py --dataset moons --vqc-maxiter 10`.

Do not use a smoke-run score as a final result. Record the exact command,
environment versions, random seed, dataset, split and shots with every result.
