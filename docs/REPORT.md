# Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM)

**Project 20 | Intermediate | Cognosphere Technologies**

**Student:** Buvan R  
**Programme / institution:** B.Tech Information Technology, Sri Sairam Engineering College  
**Internship:** 1M1B × IBM SkillsBuild × AICTE Quantum Computing Virtual Internship  
**Date:** 15 December 2026

## Abstract
This project compares linear and RBF support vector machines with a quantum kernel SVM (QSVC) and a variational quantum classifier (VQC) on the moons, circles and two-class Wine datasets, using simulators. The RBF SVM had the highest test accuracy on all three (1.000, 1.000, 0.970). QSVC reached 0.800 to 0.848 and VQC 0.600 to 0.800. Adding simulated noise lowered QSVC accuracy on moons from 0.800 to 0.733.

## 1. Introduction
Classification assigns a label to each example. A linear boundary cannot separate shapes such as interleaved moons or concentric circles. Kernel methods handle this by comparing examples in an implicit feature space. Quantum feature maps offer another such space, which this project tests against classical baselines.

## 2. Problem statement and objectives
Can quantum feature maps and variational circuits classify small nonlinear datasets as well as classical SVMs? Objectives: (1) implement four models, (2) compare them on identical splits, (3) record accuracy, precision, recall, F1 and runtime, (4) measure the effect of simulated noise.

## 3. Quantum computing foundations
A qubit can be in a superposition of 0 and 1, and measurement returns one of them with a probability set by the state. Entanglement links qubits so they cannot be described separately. A feature map is a circuit that encodes a data vector into a quantum state. The fidelity kernel K(x, z) = |<phi(x)|phi(z)>|^2 measures how similar two encoded states are. A variational circuit has adjustable angles that a classical optimiser tunes.

## 4. System architecture
Dataset -> stratified 75/25 split -> scaling fitted on training data -> angles in [0, pi] -> classical and quantum models -> metrics and plots.

## 5. Tools and technologies
Python 3.12.3, Qiskit 2.6.3, Qiskit Aer 0.18.4, Qiskit Machine Learning 0.9.1, scikit-learn 1.10.0, NumPy 2.5.5, SciPy 1.18.1, Matplotlib and Seaborn 0.13.2. Full versions are in environment-lock.txt.

## 6. Dataset and preprocessing
Moons (120 points, noise 0.15) and circles (120 points, noise 0.10, factor 0.5) come from scikit-learn generators. Wine uses classes 0 and 1 (130 samples), standardised and reduced to four principal components. All transforms are fitted on the training split only. Seed: 42.

## 7. Implementation
Baselines: SVC with linear and RBF kernels, C = 1. QSVC: ZZFeatureMap (2 repetitions, linear entanglement), fidelity kernel, 2048 shots. VQC: the same feature map, RealAmplitudes ansatz (3 repetitions), COBYLA with at most 150 iterations, 1024 shots.

## 8. Experimental results
Commands: `python main.py --dataset moons --noise`, `python main.py --dataset circles`, `python main.py --dataset wine`.

**Moons** (90 train, 30 test)

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|---|
| Linear SVM | 0.933 | 0.941 | 0.933 | 0.933 | [[13, 2], [0, 15]] | 0.002 | 0.000 |
| RBF SVM | 1.000 | 1.000 | 1.000 | 1.000 | [[15, 0], [0, 15]] | 0.001 | 0.000 |
| QSVC | 0.800 | 0.805 | 0.800 | 0.799 | [[11, 4], [2, 13]] | 20.096 | 13.964 |
| VQC | 0.600 | 0.600 | 0.600 | 0.600 | [[9, 6], [6, 9]] | 20.298 | 0.066 |
| Noisy QSVC | 0.733 | 0.751 | 0.733 | 0.729 | [[9, 6], [2, 13]] | not timed | not timed |

**Circles** (90 train, 30 test)

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|---|
| Linear SVM | 0.533 | 0.534 | 0.533 | 0.531 | [[7, 8], [6, 9]] | 0.001 | 0.000 |
| RBF SVM | 1.000 | 1.000 | 1.000 | 1.000 | [[15, 0], [0, 15]] | 0.001 | 0.000 |
| QSVC | 0.800 | 0.823 | 0.800 | 0.796 | [[10, 5], [1, 14]] | 18.119 | 12.982 |
| VQC | 0.800 | 0.805 | 0.800 | 0.799 | [[11, 4], [2, 13]] | 14.403 | 0.070 |

**Wine** (97 train, 33 test)

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix | Fit (s) | Predict (s) |
|---|---|---|---|---|---|---|---|
| Linear SVM | 0.939 | 0.941 | 0.944 | 0.939 | [[15, 0], [2, 16]] | 0.001 | 0.000 |
| RBF SVM | 0.970 | 0.969 | 0.972 | 0.970 | [[15, 0], [1, 17]] | 0.001 | 0.000 |
| QSVC | 0.848 | 0.850 | 0.844 | 0.846 | [[12, 3], [2, 16]] | 31.310 | 22.961 |
| VQC | 0.606 | 0.605 | 0.606 | 0.605 | [[9, 6], [7, 11]] | 50.864 | 0.138 |

![Moons accuracy](../outputs/plots/moons_accuracy.png)

![Moons boundaries](../outputs/plots/moons_decision_boundaries.png)

![Moons quantum kernel](../outputs/plots/moons_qsvc_kernel.png)

![Moons VQC loss](../outputs/plots/moons_vqc_loss.png)

![Circles boundaries](../outputs/plots/circles_decision_boundaries.png)

![Wine accuracy](../outputs/plots/wine_accuracy.png)

Decision boundaries are drawn on a coarse 12 x 12 grid, so their jagged edges are partly a plotting effect. Fit and predict times are from one shared sandbox CPU.

## 9. Noise analysis
Noise model: CX depolarising probability 0.015, readout flip probability 0.03, 2048 shots, run on moons only. Accuracy fell from 0.800 to 0.733 and macro F1 from 0.799 to 0.729. With 30 test samples this is a difference of two predictions, from a single seed, so it indicates a direction rather than a reliable size.

![Noisy kernel](../outputs/plots/moons_noisy_kernel.png)

## 10. Discussion
The RBF SVM was both the most accurate and by far the fastest. The linear SVM did well on moons and Wine but not circles (0.533), as expected for concentric classes. QSVC was more consistent than VQC across datasets. VQC was weak on moons and Wine; possible causes include the optimiser limit, the random starting point and the circuit design, none of which were tested separately. These results do not show any quantum advantage.

## 11. Challenges and limitations
Simulator only; small test sets (30 to 33 samples); one seed and one split; no hyperparameter search; kernel evaluations grow quadratically with the number of samples.

## 12. Conclusion and future scope
On these datasets the classical RBF SVM outperformed both quantum models. Future work: several seeds or cross-validation, other feature maps and optimisers, projected quantum kernels, and runs on real hardware.

## 13. References

1. Qiskit Machine Learning contributors. *Qiskit Machine Learning documentation and source repository*. https://github.com/qiskit-community/qiskit-machine-learning
2. Qiskit Machine Learning. *Quantum kernel tutorial*. https://qiskit-community.github.io/qiskit-machine-learning/tutorials/03_quantum_kernel.html
3. Qiskit Machine Learning. *Neural network classifier and regressor tutorial*. https://qiskit-community.github.io/qiskit-machine-learning/tutorials/02_neural_network_classifier_and_regressor.html
4. IBM Quantum Learning. *Quantum Machine Learning*. https://learning.quantum.ibm.com/
5. IBM Quantum Documentation. *Quantum kernel training*. https://quantum.cloud.ibm.com/docs/en/tutorials/quantum-kernel-training
6. Qiskit Aer. *Building noise models*. https://qiskit.github.io/qiskit-aer/tutorials/3_building_noise_models.html
7. scikit-learn developers. *Support Vector Machines*. https://scikit-learn.org/stable/modules/svm.html
8. scikit-learn developers. *Toy datasets and Wine dataset*. https://scikit-learn.org/stable/datasets/toy_dataset.html
9. 1M1B × IBM SkillsBuild × AICTE. *Quantum Computing Virtual Internship Projects Handbook*, Project 20: Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM).

## 14. Scope note against the Project 20 brief

The submitted run includes the required moons, circles and binary Wine benchmarks; classical Linear and RBF SVMs; global-fidelity QSVC; VQC; saved Gram matrices; loss curves; decision-boundary plots; and a noisy Aer QSVC run for moons. The current result archive does **not** contain a measured projected-quantum-kernel comparison or a separately reported kernel-target-alignment value. Those are named in the handbook and are therefore recorded as outstanding extensions rather than presented as completed experiments. The 2D boundary plots use a 12 × 12 mesh to keep QSVC evaluation practical; this is coarser than the handbook's suggested 30 × 30 grid. No physical quantum hardware was used.

