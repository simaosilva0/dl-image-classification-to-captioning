# Q2.1 report numbers: takes the learning rate chosen on validation by q2_1_lr_search.py, prints
# its test accuracy (mean ± std over seeds 0, 1, 2) and saves its learning curves.
# Run q2_1_lr_search.py first; this script trains nothing.
#     python scripts/part2/q2_1_report.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from plots import plot_learning_curves
from results import best_run_name, load_results, mean_std

EXPERIMENT = "part2/q2_1_lr_search"

# the seeds of the learning rate with the best mean validation accuracy
best = best_run_name(EXPERIMENT)
runs = []
for result in load_results(EXPERIMENT):
    if result["run_name"] == best:
        runs.append(result)
lr = runs[0]["config"]["lr"]

seeds = []
best_epochs = []
val_accs = []
test_accs = []
for run in runs:
    seeds.append(run["seed"])
    best_epochs.append(run["metrics"]["best_epoch"])
    val_accs.append(100 * run["metrics"]["best_val_acc"])
    test_accs.append(100 * run["metrics"]["test_acc"])

val_mean, val_std = mean_std(val_accs)
test_mean, test_std = mean_std(test_accs)
print(f"chosen on validation: {best} (lr = {lr})")
print(f"seeds: {seeds}, best epochs: {best_epochs}")
print(f"validation accuracy: {val_mean:.2f} ± {val_std:.2f}%")
print(f"test accuracy:       {test_mean:.2f} ± {test_std:.2f}%")

# drawn at its size in the report (next to the table); the caption gives the title
path = plot_learning_curves(EXPERIMENT, best, "part2/q2_1_linear_curves.pdf",
                            figsize=(3.85, 1.85), font_size=7.5)
print(f"saved {path}")
