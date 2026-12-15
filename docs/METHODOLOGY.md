# Methodology

## 1. Dataset preparation

- Moons: 120 points, noise 0.15.
- Circles: 120 points, noise 0.10, factor 0.5.
- Wine: original classes 0 and 1 only; standardise and reduce to four principal
  components.
- Use a stratified 75/25 train/test split and fixed random seed 42.
- Fit StandardScaler, PCA (Wine only), and MinMaxScaler on training data only.
- Map features to [0, π] for angle encoding.

The Wine dataset is not sampled down to 120 rows; it uses all rows from the two
selected classes. Record its actual train/test sizes from the generated JSON.

## 2. Classical baselines

Train:
- Linear SVM (`kernel="linear"`).
- RBF SVM (`kernel="rbf"`).

The same split and transformed features are supplied to the quantum models.

## 3. Quantum kernel SVM

- Construct `ZZFeatureMap(feature_dimension=n_features, reps=2)`.
- Construct `FidelityQuantumKernel`.
- Train `QSVC` on the training partition.
- Evaluate on the held-out test partition.
- Save training and test kernel matrices.
- Visualise the training Gram matrix with samples ordered by class.

For identical feature vectors, an ideal noiseless fidelity kernel should have
diagonal values close to one. Finite-shot estimates can deviate from one.

## 4. Variational quantum classifier

- Use the same ZZFeatureMap.
- Use `RealAmplitudes` with three repetitions and linear entanglement.
- Train using COBYLA, default maximum 150 iterations.
- Save the objective history from the VQC callback.
- Evaluate once on the held-out test partition.

The callback history is the optimiser's reported objective, not necessarily a
calibrated probability or a directly comparable loss scale across datasets.

## 5. Evaluation

Report test accuracy, macro precision, macro recall, macro F1, confusion
matrix, fit time and prediction time. Use the same test examples for all
models. Do not select hyperparameters using the held-out test set.

## 6. Noise experiment

Optional command:

```bash
python main.py --dataset moons --noise
```

The configured noise defaults are:
- CX depolarising probability: 0.015.
- Readout flip probability: 0.03.
- Shots: 2048.

Compare the ideal and noisy kernel matrices and test metrics. The code also
computes diagonal-normalised kernel matrices for inspection. Keep raw and
normalised results distinct; do not silently substitute one for the other.

## 7. Reproducibility

For every run record:
- Python, Qiskit, Qiskit Aer, Qiskit Machine Learning and scikit-learn versions.
- Dataset and sample count.
- Split and random seed.
- Feature-map repetitions and ansatz repetitions.
- Optimiser and iteration limit.
- Shots and noise parameters, if used.
- Command used to execute the run.

## 8. Interpretation

A higher test accuracy on one small dataset does not establish quantum
advantage. Compare against the RBF SVM, include runtime and scaling costs, and
discuss the number of circuit evaluations required by kernel construction.
Quantum kernel construction requires pairwise evaluations and therefore
typically scales quadratically in the number of examples.
