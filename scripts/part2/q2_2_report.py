# Q2.1 / Q2.2 learning curves: training loss and validation accuracy per epoch of the linear
# classifier (lr 3e-4) and the best MLP, three seeds each, on the same two panels. Trains nothing.
#     python scripts/part2/q2_2_report.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt

from results import REPO_ROOT, load_results

# (experiment, run name, label, colour) of the two models
MODELS = [
    ("part2/q2_1_lr_search", "sgd_lr0.0003", "linear", "tab:blue"),
    ("part2/q2_2_best", "d3_w256_relu_p0.3", "MLP", "tab:orange"),
]

plt.rcParams["font.size"] = 7.5
fig, axes = plt.subplots(1, 2, figsize=(3.85, 1.85))
ax_loss = axes[0]
ax_acc = axes[1]

for experiment, run_name, label, color in MODELS:
    # the three seeds of this model
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)

    for i in range(len(runs)):
        metrics = runs[i]["metrics"]
        epochs = range(1, len(metrics["train_loss"]) + 1)
        val_acc = []
        for acc in metrics["val_acc"]:
            val_acc.append(100 * acc)

        # only the first seed gets a legend entry
        if i == 0:
            line_label = label
        else:
            line_label = None
        ax_loss.plot(epochs, metrics["train_loss"], color=color, linewidth=0.9, alpha=0.8,
                     label=line_label)
        ax_acc.plot(epochs, val_acc, color=color, linewidth=0.9, alpha=0.8)

        # a dot on the best epoch (the weights that were kept and tested)
        best = metrics["best_epoch"]
        ax_acc.plot(best, val_acc[best - 1], "o", color=color, markersize=3)

ax_loss.set_xlabel("epoch")
ax_loss.set_ylabel("training loss")
ax_acc.set_xlabel("epoch")
ax_acc.set_ylabel("val. accuracy (%)")
ax_loss.legend(fontsize=6.5)
ax_loss.grid(alpha=0.3)
ax_acc.grid(alpha=0.3)
fig.tight_layout(pad=0.3)

path = REPO_ROOT / "figures" / "part2" / "q2_2_linear_mlp_curves.pdf"
fig.savefig(path)
print(f"saved {path}")
