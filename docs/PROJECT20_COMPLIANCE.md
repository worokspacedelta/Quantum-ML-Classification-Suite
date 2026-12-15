# Project 20 requirement check

This checklist maps the submitted package to the Project 20 briefing. It distinguishes completed evidence from items that are implemented only as an extension or not yet measured.

| Brief requirement | Evidence in this submission | Status |
|---|---|---|
| Nonlinear 2D datasets: `make_moons(120, noise=0.15)` and `make_circles(120, noise=0.10, factor=0.5)` | `src/qml_suite/data.py`; result JSON and plots | Complete |
| Real tabular dataset, binary Wine classes, PCA to four features, angle scaling | `src/qml_suite/data.py`; Wine result JSON | Complete |
| Stratified 75/25 split and training-only preprocessing | `src/qml_suite/data.py` | Complete |
| Classical Linear and RBF SVM baselines | `src/qml_suite/classical.py` | Complete |
| ZZFeatureMap and fidelity-kernel QSVC using compute-uncompute | `src/qml_suite/quantum_models.py` | Complete |
| Save and visualise training/testing Gram matrices | `outputs/metrics/*_qsvc_kernels.npz`; `outputs/plots/*_qsvc_kernel.png` | Complete |
| VQC with ZZFeatureMap + RealAmplitudes, COBYLA up to 150 iterations, loss callback | `src/qml_suite/quantum_models.py`; `outputs/plots/*_vqc_loss.png` | Complete; optimiser may stop before maxiter |
| Compare decision boundaries | `outputs/plots/*_decision_boundaries.png` | Complete at 12 × 12 resolution, not the suggested 30 × 30 |
| Noise model: 1.5% CX depolarising, 3% readout, 2048 shots | `src/qml_suite/noise.py`; `moons_noisy_kernels.npz`; noisy plot and metrics | Complete for Moons only |
| Compare projected quantum kernel with global fidelity kernel | Not present in the measured result archive | Outstanding; do not claim completed |
| Report Kernel-Target Alignment | Not included in result JSON/report | Outstanding; do not invent a value |
| Explicit standalone compute-uncompute identity check | The fidelity kernel is used; a separately logged P(00) identity-check artifact is not included | Evidence incomplete |

## Why this distinction matters

The handbook's reference accuracies are indicative checks, not targets. The results in `docs/REPORT.md` are the local run's measurements. The missing projected-kernel and alignment experiments should be run and added before claiming every Project 20 subtask is complete. The current submission is a reproducible, substantial implementation of the core dual-classifier project, with these gaps disclosed.
