# Plots for the report. Figures are saved under figures/, e.g. figures/part2/q2_1_linear_curves.pdf.

import matplotlib.pyplot as plt

from results import REPO_ROOT, load_results


# Plot the training loss and the validation accuracy per epoch of one run (one line per seed).
def plot_learning_curves(experiment, run_name, filename, title=None):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    if len(runs) == 0:
        raise ValueError(f"no results for {experiment}/{run_name}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    ax_loss = axes[0]
    ax_acc = axes[1]

    for run in runs:
        metrics = run["metrics"]
        label = f"seed {run['seed']}"
        epochs = range(1, len(metrics["train_loss"]) + 1)

        val_acc = []
        for acc in metrics["val_acc"]:
            val_acc.append(100 * acc)

        # the loss line picks a colour, the accuracy line of the same seed reuses it
        lines = ax_loss.plot(epochs, metrics["train_loss"], label=label)
        color = lines[0].get_color()
        ax_acc.plot(epochs, val_acc, color=color, label=label)

        # a dot on the best epoch (the weights that were kept and tested)
        best = metrics["best_epoch"]
        ax_acc.plot(best, val_acc[best - 1], "o", color=color)

    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("training loss (cross-entropy)")
    ax_acc.set_xlabel("epoch")
    ax_acc.set_ylabel("validation accuracy (%)")
    ax_acc.legend(title="dot = best epoch")
    ax_loss.grid(alpha=0.3)
    ax_acc.grid(alpha=0.3)
    if title:
        fig.suptitle(title)
    fig.tight_layout()

    path = REPO_ROOT / "figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
