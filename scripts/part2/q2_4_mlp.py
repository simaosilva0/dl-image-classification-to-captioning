"""Q2.4: inductive biases of MLPs, with the functions of src/part2/inductive_biases.py.

    1. first-layer weights as 64 x 64 images: the class templates of the linear baseline and the
       hidden units of the best MLP whose weights changed most during training
    2. the best MLP on test images shifted 0 to 32 pixels to the right (empty strip = 0)
    3. the best MLP retrained from scratch on images with one fixed random order of the pixels

Steps 1 and 2 need the trained checkpoints, which stay on the machine that trained the model;
a step whose checkpoints are missing is skipped. Step 3 trains only the first time.
q2_5_cnn.py repeats steps 2 and 3 with the CNN and draws the shift curves of all models.

    python scripts/part2/q2_4_mlp.py
"""
import sys
from pathlib import Path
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
NUM_UNITS = 16                                    # hidden units to draw


def best_runs(experiment):
    """The results (one per seed) of the run with the best mean validation accuracy."""
    best = best_run_name(experiment)
    return [r for r in load_results(experiment) if r["run_name"] == best]


def has_checkpoint(result):
    return checkpoint_path(result["experiment"], result["run_name"], result["seed"]).exists()


def learned_first_layer(result):
    """What training changed in the first linear layer: trained weights - initial weights.
    One row of 3 * 64 * 64 numbers per output (a class for the linear model, a hidden unit
    for an MLP). Without the subtraction the random start hides the small learned part."""
    trained = load_trained_model(result).layers[1].weight      # layers[0] is the Flatten
    initial = initial_model(result).layers[1].weight
    return (trained - initial).detach()


def fmt(values):
    m, s = mean_std([100 * v for v in values])
    return f"{m:.2f} ± {s:.2f}"


linear = best_runs(LINEAR_EXPERIMENT)
mlp = best_runs(MLP_EXPERIMENT)
mlp_name = mlp[0]["run_name"]

# --- 1. first-layer weights as images (seed 0 of each model) --------------------------------
if has_checkpoint(linear[0]):
    templates = learned_first_layer(linear[0])
    print("saved", show_weight_images(templates, CLASSES, "part2/q2_4_linear_templates.pdf",
                                      columns=5))
else:
    print("no checkpoint of the linear baseline on this machine: skipping its templates")

if has_checkpoint(mlp[0]):
    weights = learned_first_layer(mlp[0])
    strongest = weights.norm(dim=1).topk(NUM_UNITS).indices    # the units that changed most
    titles = [f"unit {i}" for i in strongest.tolist()]
    print("saved", show_weight_images(weights[strongest], titles, "part2/q2_4_mlp_units.pdf"))
else:
    print("no checkpoint of the best MLP on this machine: skipping its hidden units")

# --- 2. the best MLP on shifted test images ---------------------------------------------------
if all(has_checkpoint(r) for r in mlp):
    per_seed = [shifted_accuracies(r, SHIFTS) for r in mlp]   # (seeds, shifts)
    print(f"\n| shift (pixels) | {mlp_name} test acc (%) |\n|---|---|")
    for i, k in enumerate(SHIFTS):
        print(f"| {k} | {fmt([acc[i] for acc in per_seed])} |")
else:
    print("no checkpoints of the best MLP on this machine: skipping the shift test")

# --- 3. retrain the best MLP on permuted pixels (same config and seeds) ----------------------
permuted_name = "permuted_" + mlp_name
permuted = [r for r in load_results(PERMUTED_EXPERIMENT) if r["run_name"] == permuted_name]
if not permuted:
    permuted = run_seeds({**mlp[0]["config"], "permute": PERMUTE_SEED,
                          "experiment": PERMUTED_EXPERIMENT, "run_name": permuted_name},
                         verbose=False)
print("\n| pixels | test acc (%) | val acc (%) |\n|---|---|---|")
for label, runs in (("original", mlp), ("permuted", permuted)):
    print(f"| {label} | {fmt([r['metrics']['test_acc'] for r in runs])} | "
          f"{fmt([r['metrics']['best_val_acc'] for r in runs])} |")
