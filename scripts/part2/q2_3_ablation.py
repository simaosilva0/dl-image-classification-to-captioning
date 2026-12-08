# Q2.3: ablation of design choices around the best MLP, changing one thing at a time.
#     python scripts/part2/q2_3_ablation.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import summary_table

EXPERIMENT = "part2/q2_3_ablation"

# the best MLP with the protocol of Q2.2
BASE = {
    "experiment": EXPERIMENT,
    "model": {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3},
    "optimizer": "adam",
    "lr": 1e-3,
    "weight_decay": 0.0,
    "schedule": "cosine",
    "epochs": 50,
    "patience": 10,
    "batch_size": 64,
    "normalize": True,
    "flip": False,
}

# what each variant changes in BASE
VARIANTS = {
    "baseline":      {},
    "flip":          {"flip": True},
    "no_normalize":  {"normalize": False},
    "adamw_wd0.01":  {"optimizer": "adamw", "weight_decay": 0.01},
    "adamw_wd0.1":   {"optimizer": "adamw", "weight_decay": 0.1},
}

for name in VARIANTS:
    config = dict(BASE)
    changes = VARIANTS[name]
    for key in changes:
        config[key] = changes[key]
    config["run_name"] = name
    run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))
