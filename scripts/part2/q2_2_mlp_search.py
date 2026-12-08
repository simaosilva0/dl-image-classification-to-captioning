# Q2.2: tune the shape of the MLP (depth, width, dropout) on validation, with the fixed protocol.
#     python scripts/part2/q2_2_mlp_search.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import best_run_name, load_results, summary_table

EXPERIMENT = "part2/q2_2_mlp_search"
DEPTHS = [1, 2, 3]
WIDTHS = [256, 512, 1024]
DROPOUTS = [0.0, 0.3, 0.5]

# every combination of depth, width and dropout (3 x 3 x 3 = 27 MLPs)
for depth in DEPTHS:
    for width in WIDTHS:
        for dropout in DROPOUTS:
            config = {
                "experiment": EXPERIMENT,
                "run_name": f"d{depth}_w{width}_relu_p{dropout}",
                "model": {"name": "mlp", "depth": depth, "width": width,
                          "activation": "relu", "dropout": dropout},
                # the protocol of q2_2_protocol.py
                "optimizer": "adam",
                "lr": 1e-3,
                "weight_decay": 0.0,
                "schedule": "cosine",
                "epochs": 50,
                "patience": 10,
                "batch_size": 64,
                "normalize": True,
            }
            run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))
best = best_run_name(EXPERIMENT)
print("best on validation:", best)

# the config and size of the best MLP (any seed, they all have the same)
for result in load_results(EXPERIMENT):
    if result["run_name"] == best:
        best_result = result
        break
print("config:", best_result["config"]["model"], "| parameters:", f"{best_result['num_params']:,}")
