# Q2.5: from MLPs to CNNs, with the CNN we chose from the table of q2_5_cnn_search.py.
#   1. compare the test accuracy of the linear baseline, the best MLP and the chosen CNN
#   2. repeat the Q2.4 experiments with the CNN: shifted test images, and retraining on images
#      with one fixed random order of the pixels (the same order as for the MLP)
# Run q2_1_lr_search.py, q2_2_best_mlp.py, q2_4_mlp.py and q2_5_cnn_search.py first. The CNN on
# permuted pixels is trained only the first time (about 20 minutes on a CPU).
#     python scripts/part2/q2_5_cnn.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt

from part2.classify import run_seeds
from part2.inductive_biases import shifted_accuracies
from plots import plot_learning_curves
from results import REPO_ROOT, best_run_name, load_results, mean_std

CNN_EXPERIMENT = "part2/q2_5_cnn_search"
CNN_PERMUTED_EXPERIMENT = "part2/q2_5_cnn_permuted"
# our choice from the table of q2_5_cnn_search.py: 32-64-128-256 (67.30 ± 0.70% on validation). Only its
# GELU version is better, by 0.5 points (less than one std), so we kept the plain ReLU
CNN_RUN = "cnn_32-64-128-256"
EXPERIMENTS = {"linear": "part2/q2_1_lr_search", "MLP": "part2/q2_2_best", "CNN": CNN_EXPERIMENT}
PERMUTED = {"MLP": "part2/q2_4_permuted", "CNN": CNN_PERMUTED_EXPERIMENT}
SHIFTS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]           # the same shifts as in q2_4_mlp.py


# The results of one run name of an experiment (one per seed).
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# The results of the chosen configuration: our CNN for the CNN search, else the best on validation.
def best_runs(experiment):
    if experiment == CNN_EXPERIMENT:
        best = CNN_RUN
    else:
        best = best_run_name(experiment)
    return runs_of(experiment, best)


# "mean ± std" of a list of accuracies, in %.
def mean_std_text(values):
    percents = []
    for value in values:
        percents.append(100 * value)
    mean, std = mean_std(percents)
    return f"{mean:.2f} ± {std:.2f}"


# 1. retrain the chosen CNN (same config, same seeds) on permuted pixels (seed 0, as the MLP)
best = CNN_RUN
permuted_name = "permuted_" + best
if len(runs_of(CNN_PERMUTED_EXPERIMENT, permuted_name)) == 0:
    config = dict(runs_of(CNN_EXPERIMENT, best)[0]["config"])
    config["permute"] = 0
    config["experiment"] = CNN_PERMUTED_EXPERIMENT
    config["run_name"] = permuted_name
    run_seeds(config, verbose=False)
path = plot_learning_curves(CNN_EXPERIMENT, best, "part2/q2_5_cnn_curves.pdf", title=f"CNN ({best})")
print("saved", path)

# 2. linear vs MLP vs CNN
print("\n| model | parameters | val acc (%) | test acc (%) | best epochs |\n|---|---|---|---|---|")
runs = {}
for name in EXPERIMENTS:
    runs[name] = best_runs(EXPERIMENTS[name])

for name in runs:
    val_accs = []
    test_accs = []
    best_epochs = []
    for run in runs[name]:
        val_accs.append(run["metrics"]["best_val_acc"])
        test_accs.append(run["metrics"]["test_acc"])
        best_epochs.append(str(run["metrics"]["best_epoch"]))
    num_params = runs[name][0]["num_params"]
    print(f"| {name} | {num_params:,} | {mean_std_text(val_accs)} | {mean_std_text(test_accs)} | "
          f"{','.join(best_epochs)} |")

# 3a. shifted test images: zero-filled (as in Q2.4) and circular (nothing is lost, as in Q1.1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for plot_index, circular in enumerate([False, True]):
    ax = axes[plot_index]
    if circular:
        kind = "circular"
    else:
        kind = "zero-filled"

    # curves[name][i] = (mean, std) over the seeds of the test accuracy with shift SHIFTS[i]
    curves = {}
    for name in runs:
        per_seed = []
        for run in runs[name]:
            per_seed.append(shifted_accuracies(run, SHIFTS, circular))
        curves[name] = []
        for i in range(len(SHIFTS)):
            accs = []
            for seed_accs in per_seed:
                accs.append(100 * seed_accs[i])
            curves[name].append(mean_std(accs))

    # the table of this kind of shift
    header = f"\n{kind} shift\n| shift (pixels) |"
    separator = "|---|"
    for name in curves:
        header += f" {name} test acc (%) |"
        separator += "---|"
    print(header + "\n" + separator)
    for i in range(len(SHIFTS)):
        line = f"| {SHIFTS[i]} |"
        for name in curves:
            mean, std = curves[name][i]
            line += f" {mean:.2f} ± {std:.2f} |"
        print(line)

    # one curve per model, with the std over the seeds as error bars
    for name in curves:
        means = []
        stds = []
        for mean, std in curves[name]:
            means.append(mean)
            stds.append(std)
        ax.errorbar(SHIFTS, means, yerr=stds, marker="o", capsize=3, label=name)
    ax.axhline(10, color="gray", ls=":", label="chance (10%)")
    ax.set_title(f"{kind} shift")
    ax.set_xlabel("shift to the right (pixels)")
    ax.grid(alpha=0.3)

axes[0].set_ylabel("test accuracy (%)")
axes[0].legend()
fig.tight_layout()
path = REPO_ROOT / "figures" / "part2" / "q2_5_shift.pdf"
fig.savefig(path)
print("saved", path)

# 3b. original vs permuted pixels
print("\n| model | original test acc (%) | permuted test acc (%) | permuted val acc (%) |")
print("|---|---|---|---|")
for name in PERMUTED:
    experiment = PERMUTED[name]
    if name == "MLP":
        permuted = best_runs(experiment)
    else:
        permuted = runs_of(experiment, permuted_name)

    original_test_accs = []
    for run in runs[name]:
        original_test_accs.append(run["metrics"]["test_acc"])
    permuted_test_accs = []
    permuted_val_accs = []
    for run in permuted:
        permuted_test_accs.append(run["metrics"]["test_acc"])
        permuted_val_accs.append(run["metrics"]["best_val_acc"])

    print(f"| {name} | {mean_std_text(original_test_accs)} | {mean_std_text(permuted_test_accs)} | "
          f"{mean_std_text(permuted_val_accs)} |")
