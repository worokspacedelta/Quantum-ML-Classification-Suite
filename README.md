# Quantum ML Classification Suite

**Project 20 — Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM)**  
**Presented by Cognosphere Technologies**

A comparative study of classical Support Vector Machines (SVMs) and Quantum Machine Learning (QML) classifiers using synthetic nonlinear datasets and a real-world classification dataset.

The project implements Quantum Support Vector Classification (QSVC) using a fidelity-based quantum kernel and a Variational Quantum Classifier (VQC). Their performance is evaluated against classical Linear and RBF SVM baselines, with an additional experiment investigating the effects of simulated quantum noise.

> This is an experimental learning project. It does not assume or claim that quantum machine learning outperforms classical machine learning. All reported results are based on actual experiment runs.

## 1. Project Overview

The objective is to explore how quantum feature maps, quantum kernels, and variational circuits can be applied to binary classification problems.

The implementation compares four classifiers:

- Linear Support Vector Machine
- Radial Basis Function (RBF) Support Vector Machine
- Quantum Support Vector Classifier (QSVC)
- Variational Quantum Classifier (VQC)

Experiments use two synthetic nonlinear datasets and a binary subset of the Wine dataset.

## 2. Implemented Features

- Synthetic nonlinear classification using `make_moons` and `make_circles`.
- Binary Wine classification using four PCA components.
- Classical Linear SVM and RBF SVM baselines.
- Quantum feature encoding using `ZZFeatureMap`.
- Fidelity-based quantum kernel and QSVC implementation.
- Variational Quantum Classifier using `RealAmplitudes` and COBYLA.
- Classification accuracy, macro precision, recall and F1-score.
- Confusion matrices and model execution times.
- Quantum kernel Gram-matrix visualizations.
- VQC objective/loss history plots.
- Decision-boundary visualizations.
- Optional simulated quantum noise experiment using Qiskit Aer.
- JSON-based experiment result storage.

## 3. System Architecture

```text
                  Dataset
                     |
                     v
             Data Preprocessing
                     |
          Stratified Train/Test Split
                     |
           Feature Scaling to [0, π]
                     |
          +----------+----------+
          |                     |
          v                     v
    Classical Branch      Quantum Branch
          |                     |
     +----+----+          +-----+------+
     |         |          |            |
     v         v          v            v
  Linear     RBF       ZZFeatureMap  ZZFeatureMap
   SVM       SVM           |            |
                           v            v
                     Fidelity Kernel  RealAmplitudes
                           |            |
                           v            v
                          QSVC          VQC
                           |            |
                           +-----+------+
                                 |
                                 v
                       Model Evaluation
                                 |
                                 v
                  Metrics, Kernels and Plots
                                 |
                                 v
                     JSON Results and Reports
```

## 4. Quantum Computing Concepts

### Quantum Feature Map

The `ZZFeatureMap` encodes classical input features into quantum states using single-qubit rotations and entangling interactions.

It allows the quantum circuit to represent feature relationships in a quantum state space.

### Quantum Kernel and QSVC

The quantum kernel measures the fidelity between two feature-encoded quantum states:

\[
K(x_i,x_j)=|\langle\Phi(x_i)|\Phi(x_j)\rangle|^2
\]

The resulting kernel matrix is supplied to a classical SVM optimization procedure through QSVC.

### Variational Quantum Classifier

The VQC combines:

- `ZZFeatureMap` for data encoding.
- `RealAmplitudes` for trainable circuit operations.
- COBYLA for classical parameter optimization.
- Measurement probabilities for classification.

The optimizer updates circuit parameters to minimize the classification objective.

### Simulated Quantum Noise

An optional experiment uses Qiskit Aer to investigate the effect of simulated depolarizing noise on two-qubit CX gates and readout errors.

This is a simulator-based experiment, not a real quantum hardware benchmark.

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| Pandas | Data handling |
| scikit-learn | Classical ML and preprocessing |
| Qiskit | Quantum circuit construction |
| Qiskit Machine Learning | QSVC and VQC |
| Qiskit Aer | Quantum circuit simulation and noise |
| Matplotlib | Experiment visualization |
| Seaborn | Statistical visualizations |

## 6. Experimental Results

The following values were obtained from the local experiment runs.

### Classification Accuracy

| Model | Moons | Circles | Wine |
|---|---:|---:|---:|
| Linear SVM | 93.33% | 53.33% | 93.94% |
| RBF SVM | 100.00% | 100.00% | 96.97% |
| QSVC | 80.00% | 80.00% | 84.85% |
| VQC | 60.00% | 80.00% | 60.61% |

### Noisy QSVC Experiment

The Moons dataset was additionally evaluated using a simulated noisy quantum kernel with 2,048 shots.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Ideal QSVC | 80.00% | 0.7991 |
| Noisy QSVC | 73.33% | 0.7285 |

The noisy experiment showed a reduction of 6.67 percentage points in classification accuracy compared with the ideal QSVC run.

### Observations

1. The RBF SVM achieved the highest accuracy across all three datasets.
2. QSVC produced reasonable results but did not outperform the classical RBF SVM.
3. VQC performance varied across datasets, indicating sensitivity to the dataset and optimization process.
4. Simulated quantum noise reduced QSVC accuracy on the Moons dataset.
5. The experiments demonstrate the importance of evaluating quantum classifiers against strong classical baselines.

These results do not establish quantum advantage.

## 7. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/worokspacedelta/Quantum-ML-Classification-Suite.git

cd Quantum-ML-Classification-Suite
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

For additional setup information, see [docs/SETUP.md](docs/SETUP.md).

## 8. Running the Experiments

Run the Moons experiment:

```bash
python main.py --dataset moons
```

Run the Circles experiment:

```bash
python main.py --dataset circles
```

Run the Wine experiment:

```bash
python main.py --dataset wine
```

Run the optional noisy QSVC experiment:

```bash
python main.py --dataset moons --noise --noise-shots 2048
```

For a quick pipeline smoke test:

```bash
python main.py --dataset moons --vqc-maxiter 10
```

The smoke test is intended only to verify execution. Its metrics should not be substituted for the full experiment results.

## 9. Output Files

Experiment results and visualizations are stored under `outputs/`.

```text
outputs/
├── circuits/
│   ├── moons_feature_map.txt
│   └── moons_vqc_ansatz.txt
│
├── metrics/
│   ├── moons_results.json
│   ├── circles_results.json
│   ├── wine_results.json
│   └── moons_qsvc_kernels.npz
│
└── plots/
    ├── moons_accuracy.png
    ├── moons_decision_boundaries.png
    ├── moons_qsvc_kernel.png
    └── moons_vqc_loss.png
```

Additional dataset-specific files and noise experiment outputs may also be generated.

The Wine dataset uses a binary subset of the original scikit-learn Wine dataset. Its sample count is therefore different from the synthetic datasets. Actual train and test counts are recorded in the JSON results.

## 10. Repository Structure

```text
Quantum-ML-Classification-Suite/
│
├── docs/
│   ├── METHODOLOGY.md
│   ├── PROJECT_OVERVIEW.md
│   ├── REPORT.md
│   ├── REPORT_TEMPLATE.md
│   ├── SETUP.md
│   ├── REFERENCES.md
│   ├── PROJECT20_COMPLIANCE.md
│   ├── PRESENTATION_OUTLINE.md
│   └── SUBMISSION_GUIDE.md
│
├── experiments/
│
├── outputs/
│   ├── circuits/
│   ├── metrics/
│   └── plots/
│
├── presentation/
│   └── Project20_QML_Classifier.pptx
│
├── src/
│   └── qml_suite/
│       ├── config.py
│       ├── data.py
│       ├── classical.py
│       ├── quantum_models.py
│       ├── noise.py
│       ├── evaluation.py
│       ├── visualization.py
│       ├── runner.py
│       └── cli.py
│
├── tests/
├── main.py
├── requirements.txt
├── pyproject.toml
├── environment-lock.txt
├── BUILD_VALIDATION.md
├── README.md
└── LICENSE
```

## 11. Reproducibility and Scientific Integrity

The experiments follow these practices:

- Stratified train/test splitting.
- Fixed random seed for reproducibility.
- Feature scaling fitted using the training partition only.
- Evaluation of models on the same held-out examples.
- Recording of model metrics and experiment configurations.
- Separate reporting of ideal and noisy quantum simulation results.
- Use of actual experiment outputs rather than illustrative handbook values.

Quantum kernel methods require pairwise kernel evaluations. Their computational cost increases with dataset size, making small-scale experiments appropriate for this implementation.

Execution time depends on the simulator, hardware, circuit configuration, and number of shots.

## 12. Limitations and Future Scope

The current implementation focuses on classical SVM baselines, fidelity-based QSVC, VQC, and simulated-noise evaluation.

The following areas remain for further development:

- Projected quantum kernel comparison.
- Experimental Kernel-Target Alignment (KTA) analysis with reported measurements.
- Hyperparameter optimization and broader parameter studies.
- Evaluation across additional datasets.
- Investigation of alternative feature maps and variational ansätze.
- Testing on real quantum hardware where access and resources permit.
- More extensive noise modelling and mitigation techniques.

These items are not presented as completed experiments because corresponding measured outputs are not included in the current implementation.

## 13. Documentation and Submission Materials

Additional project documentation:

- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Methodology](docs/METHODOLOGY.md)
- [Setup Guide](docs/SETUP.md)
- [Project Report](docs/REPORT.md)
- [Report Template](docs/REPORT_TEMPLATE.md)
- [Project 20 Compliance](docs/PROJECT20_COMPLIANCE.md)
- [Presentation Outline](docs/PRESENTATION_OUTLINE.md)
- [References](docs/REFERENCES.md)
- [Submission Guide](docs/SUBMISSION_GUIDE.md)

Presentation:

`presentation/Project20_QML_Classifier.pptx`

## 14. Running Tests

Run the available test suite:

```bash
pytest -q
```

The tests cover the implemented data-processing, evaluation, and kernel-diagnostic functionality. They should not be interpreted as a full hardware or quantum-model integration test suite.

## 15. License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

---

**Project 20 — Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM)**  
**Presented by Cognosphere Technologies**

Repository: https://github.com/worokspacedelta/Quantum-ML-Classification-Suite
