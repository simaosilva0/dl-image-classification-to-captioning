# Q2.2, step 2 result: train the MLP chosen by the shape search (q2_2_mlp_search.py) with the
# training protocol chosen in q2_2_protocol.py, over seeds 0, 1, 2.
#     python scripts/part2/q2_2_best_mlp.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds

EXPERIMENT = "part2/q2_2_best"
MODEL = {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}

config = {
    "experiment": EXPERIMENT,
    "run_name": "d3_w256_relu_p0.3",
    "model": MODEL,
    # the protocol of q2_2_protocol.py
    "optimizer": "adam",
    "lr": 1e-3,
    "schedule": "cosine",
    "weight_decay": 0.0,
    "epochs": 50,
    "patience": 10,
    "batch_size": 64,
    "normalize": True,
}
run_seeds(config)
