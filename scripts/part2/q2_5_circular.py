"""Q2.5 extra: the chosen CNN with circular padding instead of zero padding.

With circular padding each convolution is exactly equivariant to the cyclic shift (Q1.1), so on
circularly shifted test images only the 2x2 max poolings (3 of them, so multiples of 8 pixels are
exact) can still change the prediction. Same config and seeds as cnn_32-64-128-256.

Run q2_5_cnn_search.py first. Then, from the repository root:
    python scripts/part2/q2_5_circular.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from part2.inductive_biases import shifted_accuracies
from results import load_results, mean_std

EXPERIMENT = "part2/q2_5_cnn_circular"
CNN_RUN = "cnn_32-64-128-256"
SHIFTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32]

zero = [r for r in load_results("part2/q2_5_cnn_search") if r["run_name"] == CNN_RUN]
config = zero[0]["config"]
run_name = CNN_RUN + "_circular"
if not any(r["run_name"] == run_name for r in load_results(EXPERIMENT)):
    run_seeds({**config, "experiment": EXPERIMENT, "run_name": run_name,
               "model": {**config["model"], "padding_mode": "circular"}}, verbose=False)
circular = [r for r in load_results(EXPERIMENT) if r["run_name"] == run_name]


def fmt(values):
    m, s = mean_std([100 * v for v in values])
    return f"{m:.2f} ± {s:.2f}"


print("| padding | val acc (%) | test acc (%) |\n|---|---|---|")
for name, rs in (("zeros", zero), ("circular", circular)):
    print(f"| {name} | {fmt([r['metrics']['best_val_acc'] for r in rs])} | "
          f"{fmt([r['metrics']['test_acc'] for r in rs])} |")

print("\ncircular shift\n| shift (pixels) | zero padding test acc (%) | circular padding test acc (%) |"
      "\n|---|---|---|")
per_seed = {name: [shifted_accuracies(r, SHIFTS, circular=True) for r in rs]
            for name, rs in (("zeros", zero), ("circular", circular))}
for i, k in enumerate(SHIFTS):
    print(f"| {k} | " + " | ".join(fmt([acc[i] for acc in per_seed[n]]) for n in per_seed) + " |")
