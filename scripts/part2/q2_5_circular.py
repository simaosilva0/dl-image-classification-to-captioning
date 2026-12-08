# Q2.5 extra: the chosen CNN with circular padding instead of zero padding.
# With circular padding each convolution is exactly equivariant to the cyclic shift (Q1.1), so on
# circularly shifted test images only the 2x2 max poolings (3 of them, so multiples of 8 pixels are
# exact) can still change the prediction. Same config and seeds as cnn_32-64-128-256.
# Run q2_5_cnn_search.py first. Then, from the repository root:
#     python scripts/part2/q2_5_circular.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from part2.inductive_biases import shifted_accuracies
from results import load_results, mean_std

EXPERIMENT = "part2/q2_5_cnn_circular"
CNN_RUN = "cnn_32-64-128-256"
SHIFTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]


# The results of one run name of an experiment (one per seed).
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# "mean ± std" of a list of accuracies, in %.
def mean_std_text(values):
    percents = []
    for value in values:
        percents.append(100 * value)
    mean, std = mean_std(percents)
    return f"{mean:.2f} ± {std:.2f}"


zero = runs_of("part2/q2_5_cnn_search", CNN_RUN)
run_name = CNN_RUN + "_circular"

# train the circular version only the first time: same config, only the padding changes
if len(runs_of(EXPERIMENT, run_name)) == 0:
    config = dict(zero[0]["config"])
    config["experiment"] = EXPERIMENT
    config["run_name"] = run_name
    config["model"] = dict(config["model"])
    config["model"]["padding_mode"] = "circular"
    run_seeds(config, verbose=False)
circular = runs_of(EXPERIMENT, run_name)

models = [("zeros", zero), ("circular", circular)]

print("| padding | val acc (%) | test acc (%) |\n|---|---|---|")
for name, runs in models:
    val_accs = []
    test_accs = []
    for run in runs:
        val_accs.append(run["metrics"]["best_val_acc"])
        test_accs.append(run["metrics"]["test_acc"])
    print(f"| {name} | {mean_std_text(val_accs)} | {mean_std_text(test_accs)} |")

print("\ncircular shift\n| shift (pixels) | zero padding test acc (%) | circular padding test acc (%) |"
      "\n|---|---|---|")

# per_seed[name][s][i] = accuracy of seed s of that model with shift SHIFTS[i]
per_seed = {}
for name, runs in models:
    per_seed[name] = []
    for run in runs:
        per_seed[name].append(shifted_accuracies(run, SHIFTS, circular=True))

for i in range(len(SHIFTS)):
    line = f"| {SHIFTS[i]} |"
    for name, runs in models:
        accs = []
        for seed_accs in per_seed[name]:
            accs.append(seed_accs[i])
        line += f" {mean_std_text(accs)} |"
    print(line)
