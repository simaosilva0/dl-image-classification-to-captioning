"""Q2.2: tune the MLP's shape (depth, width, dropout) on validation, with the fixed protocol."""
import sys
from itertools import product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import best_run_name, load_results, summary_table

EXPERIMENT = "part2/q2_2_mlp_search"
BASE = {"experiment": EXPERIMENT, "optimizer": "adam", "lr": 1e-3, "weight_decay": 0.0,
        "schedule": "cosine", "epochs": 50, "patience": 10, "batch_size": 64, "normalize": True}

for depth, width, dropout in product([1, 2, 3], [256, 512, 1024], [0.0, 0.3, 0.5]):
    config = {**BASE,
              "run_name": f"d{depth}_w{width}_relu_p{dropout}",
              "model": {"name": "mlp", "depth": depth, "width": width,
                        "activation": "relu", "dropout": dropout}}
    run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))
best = best_run_name(EXPERIMENT)
print("best on validation:", best)
r = [r for r in load_results(EXPERIMENT) if r["run_name"] == best][0]
print("config:", r["config"]["model"], "| parameters:", f"{r['num_params']:,}")