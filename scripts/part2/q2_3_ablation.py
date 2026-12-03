"""Q2.3: ablation of design choices around the best MLP, one factor at a time."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import summary_table

EXPERIMENT = "part2/q2_3_ablation"
BASE = {"experiment": EXPERIMENT, "optimizer": "adam", "lr": 1e-3, "weight_decay": 0.0,
        "schedule": "cosine", "epochs": 50, "patience": 10, "batch_size": 64,
        "normalize": True, "flip": False,
        "model": {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}}

VARIANTS = {
    "baseline":      {},
    "flip":          {"flip": True},
    "no_normalize":  {"normalize": False},
    "adamw_wd0.01":  {"optimizer": "adamw", "weight_decay": 0.01},
    "adamw_wd0.1":   {"optimizer": "adamw", "weight_decay": 0.1},
}

for name, overrides in VARIANTS.items():
    run_seeds({**BASE, **overrides, "run_name": name}, verbose=False)

print(summary_table(EXPERIMENT))