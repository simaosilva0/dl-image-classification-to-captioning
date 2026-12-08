# Q2.2: pick the training protocol (optimizer, learning rate, schedule) on one fixed MLP,
# by validation accuracy.
#     python scripts/part2/q2_2_protocol.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import summary_table

EXPERIMENT = "part2/q2_2_protocol"
MODEL = {"name": "mlp", "depth": 2, "width": 512, "activation": "relu", "dropout": 0.2}

# the protocols we compare: run name -> (optimizer, learning rate, schedule)
CANDIDATES = {
    "adam_lr1e-3_cos":  ("adam", 1e-3, "cosine"),
    "adam_lr3e-4_cos":  ("adam", 3e-4, "cosine"),
    "adam_lr1e-3_none": ("adam", 1e-3, "none"),
}

for name in CANDIDATES:
    optimizer, lr, schedule = CANDIDATES[name]
    config = {
        "experiment": EXPERIMENT,
        "run_name": name,
        "model": MODEL,
        "optimizer": optimizer,
        "lr": lr,
        "schedule": schedule,
        "weight_decay": 0.0,
        "epochs": 50,
        "patience": 10,
        "batch_size": 64,
        "normalize": True,
    }
    run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))
