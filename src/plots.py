"""Plots for the report (matplotlib is only used here). Figures are saved as PDF or PNG under
figures/, e.g. figures/part2/q2_1_linear_curves.pdf."""

import matplotlib.pyplot as plt

from results import REPO_ROOT, load_results


def plot_learning_curves(experiment, run_name, filename, title=None):
    """Two plots side by side for one configuration: the training loss and the validation
    accuracy per epoch, one line per seed. A dot marks the best validation epoch of each seed
    (the weights that were kept and tested). Saves to figures/<filename> and returns the path."""
    runs = [r for r in load_results(experiment) if r["run_name"] == run_name]
    if not runs:
        raise ValueError(f"no results for {experiment}/{run_name}")

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 3.5))
    for r in runs:
        metrics = r["metrics"]
        epochs = range(1, len(metrics["train_loss"]) + 1)      # epochs count from 1
        val_acc = [100 * a for a in metrics["val_acc"]]
        line, = ax_loss.plot(epochs, metrics["train_loss"], label=f"seed {r['seed']}")
        ax_acc.plot(epochs, val_acc, color=line.get_color(), label=f"seed {r['seed']}")
        best = metrics["best_epoch"]
        ax_acc.plot(best, val_acc[best - 1], "o", color=line.get_color())

    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("training loss (cross-entropy)")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("validation accuracy (%)")
    ax_acc.legend(title="dot = best epoch")
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()

    path = REPO_ROOT / "figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
