# Example experiment: a linear classifier (MLP with depth 0) trained with plain SGD, 3 seeds.
# The hyperparameters are NOT tuned. Copy this file to start a new experiment.
#     python scripts/part2/example_linear.py            (full run: up to 30 epochs, seeds 0, 1, 2)
#     python scripts/part2/example_linear.py --quick    (2 epochs, seed 0 only: checks the setup)

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import summary_table

quick = "--quick" in sys.argv

config = {
    "experiment": "part2/example_linear",
    "run_name": "sgd_lr0.01",
    "model": {"name": "mlp", "depth": 0},
    "optimizer": "sgd",
    "lr": 0.01,
    "epochs": 30,
    "patience": 10,
    "batch_size": 64,
}
seeds = (0, 1, 2)

# a short run that only checks that everything works
if quick:
    config["experiment"] = "part2/example_linear_quick"
    config["epochs"] = 2
    seeds = (0,)

run_seeds(config, seeds)
print(summary_table(config["experiment"]))
