"""Q2.1: choose the learning rate of the linear classifier (plain mini-batch SGD) on validation.

Trains the linear model with each learning rate in LEARNING_RATES, 3 seeds each, prints the
mean ± std table and the learning rate with the best mean validation accuracy.

    python scripts/part2/q2_1_lr_search.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

from part2.classify import run_seeds
from results import best_run_name, summary_table

EXPERIMENT = "part2/q2_1_lr_search"
LEARNING_RATES = [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]

for lr in LEARNING_RATES:
    config = {
        "experiment": EXPERIMENT,
        "run_name": f"sgd_lr{lr}",
        "model": {"name": "mlp", "depth": 0},     # depth 0 = linear classifier
        "optimizer": "sgd",
        "lr": lr,
        "epochs": 50,
        "patience": 10,
        "batch_size": 64,
    }
    run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))

print("best on validation:", best_run_name(EXPERIMENT))
