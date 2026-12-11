# Q2.3: per-class test accuracy and confusion matrix of the best MLP (summed over the seeds).
#     python scripts/part2/q2_3_confusion.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib
matplotlib.use("Agg")      # save figures without opening a window
import matplotlib.pyplot as plt
import torch

from experiment import get_data
from load_data import CLASSES
from metrics import confusion_matrix
from results import REPO_ROOT, load_results

EXPERIMENT = "part2/q2_2_mlp_search"
RUN = "d3_w256_relu_p0.3"

data, _, _ = get_data()
labels = data["test"]["labels"]
runs = []
for result in load_results(EXPERIMENT):
    if result["run_name"] == RUN:
        runs.append(result)

# confusion matrix summed over the seeds: cm[i, j] = images of class i predicted as class j
cm = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
for run in runs:
    predictions = torch.tensor(run["test_predictions"])
    cm += confusion_matrix(predictions, labels)

# accuracy of each class
class_acc = cm.diag().float() / cm.sum(dim=1)
for i in range(len(CLASSES)):
    print(f"{CLASSES[i]:>10}: {100 * class_acc[i].item():.1f}%")

# the 5 biggest mistakes: the largest entries outside the diagonal
mistakes = cm.clone()
mistakes.fill_diagonal_(0)
top = mistakes.flatten().topk(5)
total = len(runs) * 100       # 100 test images per class, once per seed
for count, index in zip(top.values.tolist(), top.indices.tolist()):
    true_class = CLASSES[index // len(CLASSES)]
    predicted_class = CLASSES[index % len(CLASSES)]
    print(f"most confused: {true_class} -> {predicted_class} ({count} of {total})")

# the matrix as an image, each row divided by its total
# (a small figure, so the labels stay readable at a third of the page width)
# the columns get the first three letters of each class, so the figure is not taller than wide
short_names = []
for name in CLASSES:
    short_names.append(name[:3])
fig, ax = plt.subplots(figsize=(3.2, 2.6))
ax.imshow(cm.float() / cm.sum(1, keepdim=True), cmap="Blues")
ax.set_xticks(range(len(CLASSES)), short_names, rotation=90, fontsize=9)
ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=9)
ax.set_xlabel("predicted")
ax.set_ylabel("true")
fig.tight_layout()

path = REPO_ROOT / "figures" / "part2" / "q2_3_confusion.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path)
plt.close(fig)
