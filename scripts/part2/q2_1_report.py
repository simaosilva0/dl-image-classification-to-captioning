"""Q2.1 report numbers: takes the learning rate chosen on validation by q2_1_lr_search.py,
prints its test accuracy (mean ± std over seeds 0, 1, 2) and saves its learning curves.
Run q2_1_lr_search.py first; this script trains nothing.

    python scripts/part2/q2_1_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

from plots import plot_learning_curves
from results import best_run_name, load_results, mean_std

EXPERIMENT = "part2/q2_1_lr_search"

best = best_run_name(EXPERIMENT)
runs = [r for r in load_results(EXPERIMENT) if r["run_name"] == best]
lr = runs[0]["config"]["lr"]

val_mean, val_std = mean_std([100 * r["metrics"]["best_val_acc"] for r in runs])
test_mean, test_std = mean_std([100 * r["metrics"]["test_acc"] for r in runs])
print(f"chosen on validation: {best} (lr = {lr})")
print(f"seeds: {[r['seed'] for r in runs]}, best epochs: {[r['metrics']['best_epoch'] for r in runs]}")
print(f"validation accuracy: {val_mean:.2f} ± {val_std:.2f}%")
print(f"test accuracy:       {test_mean:.2f} ± {test_std:.2f}%")

path = plot_learning_curves(EXPERIMENT, best, "part2/q2_1_linear_curves.pdf",
                            title=f"Linear classifier, mini-batch SGD, lr = {lr}")
print(f"saved {path}")
