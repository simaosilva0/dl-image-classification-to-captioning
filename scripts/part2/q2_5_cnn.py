"""Q2.5: from MLPs to CNNs, with the CNN we chose from the table of q2_5_cnn_search.py.

    1. compare the test accuracy of the linear baseline, the best MLP and the chosen CNN
    2. repeat the Q2.4 experiments with the CNN: shifted test images, and retraining on images
       with one fixed random order of the pixels (the same order as for the MLP)

Run q2_1_lr_search.py, q2_2_best_mlp.py, q2_4_mlp.py and q2_5_cnn_search.py first. The CNN on
permuted pixels is trained only the first time (about 20 minutes on a CPU).

    python scripts/part2/q2_5_cnn.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt

from part2.classify import run_seeds
from part2.inductive_biases import shifted_accuracies
from plots import plot_learning_curves
from results import REPO_ROOT, best_run_name, load_results, mean_std

CNN_EXPERIMENT = "part2/q2_5_cnn_search"
CNN_PERMUTED_EXPERIMENT = "part2/q2_5_cnn_permuted"
# our choice from the table of q2_5_cnn_search.py: 64-128-256-512 is only 0.1 points better on
# validation (far below the std) with 4x more parameters, so we kept the simpler 32-64-128-256
CNN_RUN = "cnn_32-64-128-256"
EXPERIMENTS = {"linear": "part2/q2_1_lr_search", "MLP": "part2/q2_2_best", "CNN": CNN_EXPERIMENT}
PERMUTED = {"MLP": "part2/q2_4_permuted", "CNN": CNN_PERMUTED_EXPERIMENT}
SHIFTS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]           # the same shifts as in q2_4_mlp.py


def best_runs(experiment):
    """The results (one per seed) of the selected configuration of an experiment: our chosen CNN
    for the CNN search, the best mean validation accuracy for the others."""
    best = CNN_RUN if experiment == CNN_EXPERIMENT else best_run_name(experiment)
    return [r for r in load_results(experiment) if r["run_name"] == best]


def fmt(values):
    m, s = mean_std([100 * v for v in values])
    return f"{m:.2f} ± {s:.2f}"


# --- 1. retrain the chosen CNN (same config, same seeds) on permuted pixels (seed 0, as the MLP)
best = CNN_RUN
permuted_name = "permuted_" + best
if not any(r["run_name"] == permuted_name for r in load_results(CNN_PERMUTED_EXPERIMENT)):
    config = next(r["config"] for r in load_results(CNN_EXPERIMENT) if r["run_name"] == best)
    run_seeds({**config, "permute": 0, "experiment": CNN_PERMUTED_EXPERIMENT,
               "run_name": permuted_name}, verbose=False)
print("saved", plot_learning_curves(CNN_EXPERIMENT, best, "part2/q2_5_cnn_curves.pdf",
                                    title=f"CNN ({best})"))

# --- 2. linear vs MLP vs CNN
print("\n| model | parameters | val acc (%) | test acc (%) | best epochs |\n|---|---|---|---|---|")
runs = {name: best_runs(experiment) for name, experiment in EXPERIMENTS.items()}
for name, rs in runs.items():
    print(f"| {name} | {rs[0]['num_params']:,} | "
          f"{fmt([r['metrics']['best_val_acc'] for r in rs])} | "
          f"{fmt([r['metrics']['test_acc'] for r in rs])} | "
          f"{','.join(str(r['metrics']['best_epoch']) for r in rs)} |")

# --- 3a. shifted test images: zero-filled (as in Q2.4) and circular (nothing is lost, as in Q1.1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, circular in zip(axes, (False, True)):
    kind = "circular" if circular else "zero-filled"
    curves = {}
    for name, rs in runs.items():
        per_seed = [shifted_accuracies(r, SHIFTS, circular) for r in rs]     # (seeds, shifts)
        curves[name] = [mean_std([100 * acc[i] for acc in per_seed]) for i in range(len(SHIFTS))]
    print(f"\n{kind} shift\n| shift (pixels) | " + " | ".join(f"{n} test acc (%)" for n in curves)
          + " |\n|---|" + "---|" * len(curves))
    for i, k in enumerate(SHIFTS):
        print(f"| {k} | " + " | ".join(f"{c[i][0]:.2f} ± {c[i][1]:.2f}" for c in curves.values())
              + " |")
    for name, curve in curves.items():
        ax.errorbar(SHIFTS, [m for m, _ in curve], yerr=[s for _, s in curve], marker="o",
                    capsize=3, label=name)
    ax.axhline(10, color="gray", ls=":", label="chance (10%)")
    ax.set(title=f"{kind} shift", xlabel="shift to the right (pixels)")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("test accuracy (%)")
axes[0].legend()
fig.tight_layout()
path = REPO_ROOT / "figures" / "part2" / "q2_5_shift.pdf"
fig.savefig(path)
print("saved", path)

# --- 3b. original vs permuted pixels
print("\n| model | original test acc (%) | permuted test acc (%) | permuted val acc (%) |")
print("|---|---|---|---|")
for name, experiment in PERMUTED.items():
    permuted = best_runs(experiment) if name == "MLP" else \
        [r for r in load_results(experiment) if r["run_name"] == permuted_name]
    print(f"| {name} | {fmt([r['metrics']['test_acc'] for r in runs[name]])} | "
          f"{fmt([r['metrics']['test_acc'] for r in permuted])} | "
          f"{fmt([r['metrics']['best_val_acc'] for r in permuted])} |")
