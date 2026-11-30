"""Q2.2: pick the training protocol on one fixed MLP (seed 0), by validation accuracy."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_experiment
from results import summary_table
from part2.classify import run_seeds

EXPERIMENT = "part2/q2_2_protocol"
MODEL = {"name": "mlp", "depth": 2, "width": 512, "activation": "relu", "dropout": 0.2}
BASE = {"experiment": EXPERIMENT, "model": MODEL, "weight_decay": 0.0,
        "epochs": 50, "patience": 10, "batch_size": 64, "normalize": True}

CANDIDATES = {
    "adam_lr1e-3_cos":  {"optimizer": "adam",  "lr": 1e-3, "schedule": "cosine"},
    "adam_lr3e-4_cos":  {"optimizer": "adam",  "lr": 3e-4, "schedule": "cosine"},
    "adam_lr1e-3_none": {"optimizer": "adam",  "lr": 1e-3, "schedule": "none"},
}

for name, overrides in CANDIDATES.items():
    run_seeds({**BASE, **overrides, "run_name": name}, verbose=False)

print(summary_table(EXPERIMENT))