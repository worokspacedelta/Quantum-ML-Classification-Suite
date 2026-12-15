from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def plot_kernel_matrix(matrix, labels, path, title="Quantum kernel Gram matrix"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    order = np.argsort(labels)
    plt.figure(figsize=(7, 6))
    sns.heatmap(np.asarray(matrix)[order][:, order], cmap="viridis", square=True)
    plt.title(title)
    plt.xlabel("Training samples (sorted by class)")
    plt.ylabel("Training samples (sorted by class)")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_loss_curve(loss_history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(loss_history) + 1), loss_history, marker=".")
    plt.xlabel("Optimizer callback")
    plt.ylabel("Objective / loss")
    plt.title("VQC training history")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_decision_boundaries(X_train, y_train, X_test, y_test, models, path, resolution=24):
    if X_train.shape[1] != 2:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    all_x = np.vstack([X_train, X_test])
    pad = 0.25
    x_min, x_max = all_x[:, 0].min() - pad, all_x[:, 0].max() + pad
    y_min, y_max = all_x[:, 1].min() - pad, all_x[:, 1].max() + pad
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, resolution),
        np.linspace(y_min, y_max, resolution),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    names = list(models)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4), squeeze=False)
    for ax, name in zip(axes[0], names):
        try:
            zz = models[name].predict(grid).reshape(xx.shape)
            ax.contourf(xx, yy, zz, alpha=0.25, levels=np.arange(-0.5, 2.5, 1))
        except Exception as exc:
            ax.text(0.5, 0.5, f"Boundary unavailable\n{type(exc).__name__}", ha="center", va="center")
        ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, marker="o", edgecolors="black", s=25, label="Train")
        ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, marker="x", s=35, label="Test")
        ax.set_title(name)
        ax.set_xlabel("Encoded feature 1")
        ax.set_ylabel("Encoded feature 2")
    axes[0][0].legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_metric_comparison(metrics, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(metrics)
    values = [metrics[n]["accuracy"] for n in names]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar(names, values)
    plt.ylim(0, 1.05)
    plt.ylabel("Test accuracy")
    plt.title("Classification accuracy comparison")
    plt.xticks(rotation=15, ha="right")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, value + 0.015, f"{value:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
