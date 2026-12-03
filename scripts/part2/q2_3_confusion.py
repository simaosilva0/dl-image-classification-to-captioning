"""Q2.3: per-class test accuracy and confusion matrix of the best MLP (summed over seeds)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment import get_data
from load_data import CLASSES
from metrics import confusion_matrix, per_class_accuracy
from results import load_results

EXPERIMENT, RUN = "part2/q2_2_mlp_search", "d3_w256_relu_p0.3"
data, _, _ = get_data()
labels = data["test"]["labels"]
runs = [r for r in load_results(EXPERIMENT) if r["run_name"] == RUN]

cm = sum(confusion_matrix(torch.tensor(r["test_predictions"]), labels) for r in runs)
acc = cm.diag().float() / cm.sum(dim=1)
for c, a in zip(CLASSES, acc.tolist()):
    print(f"{c:>10}: {100 * a:.1f}%")
off = cm.clone(); off.fill_diagonal_(0)
top = off.flatten().topk(5)
for v, i in zip(top.values.tolist(), top.indices.tolist()):
    print(f"most confused: {CLASSES[i // 10]} -> {CLASSES[i % 10]} ({v} of {3 * 100})")

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cm.float() / cm.sum(1, keepdim=True), cmap="Blues")
ax.set_xticks(range(10), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(10), CLASSES)
ax.set_xlabel("predicted"); ax.set_ylabel("true"); fig.colorbar(im)
fig.tight_layout()
Path("figures/part2").mkdir(parents=True, exist_ok=True)
fig.savefig("figures/part2/q2_3_confusion.pdf"); plt.close(fig)