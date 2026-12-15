# Submission guide

## What to submit

- `docs/REPORT.md` — completed technical report and measured results.
- `presentation/Project20_QML_Classifier.pptx` — 12-section presentation.
- `src/` and `main.py` — source code.
- `outputs/metrics/` — JSON metrics and saved kernel matrices.
- `outputs/plots/` — accuracy, kernel, loss and decision-boundary plots.
- `outputs/circuits/` — dataset-specific circuit text exports.
- `docs/PROJECT20_COMPLIANCE.md` — requirement-by-requirement status.

## Reproduce the measured runs

Create and activate a Python 3.10+ environment, install the pinned environment in `environment-lock.txt` (or use `pip install -r requirements.txt`), then run:

```bash
python main.py --dataset moons --noise
python main.py --dataset circles
python main.py --dataset wine
pytest -q
```

The quantum runs can take several minutes. Keep the same seed when comparing with the supplied metrics. Do not overwrite the supplied output folder until you have backed it up.

## Before handing it in

1. Confirm your name, institution and internship details on the cover slide/report.
2. Open the PPTX and check that all figures render on your computer.
3. Keep the compliance note with the report; do not describe the projected-kernel comparison or Kernel-Target Alignment as completed until measured outputs are added.
4. Include your own terminal screenshots if the internship portal specifically asks for execution evidence.
