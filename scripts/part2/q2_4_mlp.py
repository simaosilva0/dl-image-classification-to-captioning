# Q2.4: inductive biases of MLPs, with the functions of src/part2/inductive_biases.py.
#   1. first-layer weights as 64 x 64 images: the class templates of the linear baseline and the
#      hidden units of the best MLP whose weights changed most during training
#   2. the best MLP on test images shifted 0 to 32 pixels to the right (empty strip = 0)
#   3. the best MLP retrained from scratch on images with one fixed random order of the pixels
# Steps 1 and 2 need the trained checkpoints, which stay on the machine that trained the model, so a
# step whose checkpoints are missing is skipped. Step 3 trains only the first time.
# q2_5_cnn.py repeats steps 2 and 3 with the CNN and draws the shift curves of all models.
#     python scripts/part2/q2_4_mlp.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from load_data import CLASSES
from part2.classify import load_trained_model, run_seeds
from part2.inductive_biases import initial_model, shifted_accuracies, show_weight_images
from results import best_run_name, checkpoint_path, load_results, mean_std

LINEAR_EXPERIMENT = "part2/q2_1_lr_search"
MLP_EXPERIMENT = "part2/q2_2_best"
PERMUTED_EXPERIMENT = "part2/q2_4_permuted"
PERMUTE_SEED = 0                                  # the same pixel order is used for the CNN
SHIFTS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32]   # the same shifts as in q2_5_cnn.py
NUM_UNITS = 12                                    # hidden units to draw
TILE = 0.66                                       # width of one weight image in the report (inches)


# The results (one per seed) of the run with the best mean validation accuracy.
def best_runs(experiment):
    best = best_run_name(experiment)
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == best:
            runs.append(result)
    return runs


# True if the trained weights of a result are on this machine.
def has_checkpoint(result):
    path = checkpoint_path(result["experiment"], result["run_name"], result["seed"])
    return path.exists()


# What training changed in the first linear layer: trained weights - initial weights.
# One row of 3 * 64 * 64 numbers per output (a class for the linear model, a hidden unit for an MLP).
# Without the subtraction the random start hides the small part that was learned.
def learned_first_layer(result):
    # layers[0] is the Flatten, layers[1] the first linear layer
    trained = load_trained_model(result).layers[1].weight
    initial = initial_model(result).layers[1].weight
    return (trained - initial).detach()


# "mean ± std" of a list of accuracies, in %.
def mean_std_text(values):
    percents = []
    for value in values:
        percents.append(100 * value)
    mean, std = mean_std(percents)
    return f"{mean:.2f} ± {std:.2f}"


linear = best_runs(LINEAR_EXPERIMENT)
mlp = best_runs(MLP_EXPERIMENT)
mlp_name = mlp[0]["run_name"]

# 1. first-layer weights as images (seed 0 of each model)
if has_checkpoint(linear[0]):
    templates = learned_first_layer(linear[0])
    path = show_weight_images(templates, CLASSES, "part2/q2_4_linear_templates.pdf", columns=5, tile=TILE)
    print("saved", path)
else:
    print("no checkpoint of the linear baseline on this machine: skipping its templates")

if has_checkpoint(mlp[0]):
    weights = learned_first_layer(mlp[0])
    # the hidden units whose weights changed most
    strongest = weights.norm(dim=1).topk(NUM_UNITS).indices
    # no titles: the unit numbers mean nothing to the reader
    print("saved", show_weight_images(weights[strongest], None, "part2/q2_4_mlp_units.pdf", columns=4, tile=TILE))
else:
    print("no checkpoint of the best MLP on this machine: skipping its hidden units")

# 2. the best MLP on shifted test images
all_checkpoints = True
for run in mlp:
    if not has_checkpoint(run):
        all_checkpoints = False

if all_checkpoints:
    # per_seed[s][i] = accuracy of seed s with shift SHIFTS[i]
    per_seed = []
    for run in mlp:
        per_seed.append(shifted_accuracies(run, SHIFTS))

    print(f"\n| shift (pixels) | {mlp_name} test acc (%) |\n|---|---|")
    for i in range(len(SHIFTS)):
        accs = []
        for seed_accs in per_seed:
            accs.append(seed_accs[i])
        print(f"| {SHIFTS[i]} | {mean_std_text(accs)} |")
else:
    print("no checkpoints of the best MLP on this machine: skipping the shift test")

# 3. retrain the best MLP on permuted pixels (same config and seeds), only the first time
permuted_name = "permuted_" + mlp_name
permuted = []
for result in load_results(PERMUTED_EXPERIMENT):
    if result["run_name"] == permuted_name:
        permuted.append(result)

if len(permuted) == 0:
    config = dict(mlp[0]["config"])
    config["permute"] = PERMUTE_SEED
    config["experiment"] = PERMUTED_EXPERIMENT
    config["run_name"] = permuted_name
    permuted = run_seeds(config, verbose=False)

print("\n| pixels | test acc (%) | val acc (%) |\n|---|---|---|")
for label, runs in [("original", mlp), ("permuted", permuted)]:
    test_accs = []
    val_accs = []
    for run in runs:
        test_accs.append(run["metrics"]["test_acc"])
        val_accs.append(run["metrics"]["best_val_acc"])
    print(f"| {label} | {mean_std_text(test_accs)} | {mean_std_text(val_accs)} |")
