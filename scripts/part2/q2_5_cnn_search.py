# Q2.5: choose the CNN on the validation set, with the same protocol as the MLP.
# Every candidate has fewer parameters than the best MLP (3,280,138), as the statement requires.
# We vary the main design choices of the CNN, in this order:
#   1. three blocks, doubling the width: 16-32-64, 32-64-128, 64-128-256, 128-256-512
#   2. four blocks, doubling the width:  8-16-32-64, 16-32-64-128, 32-64-128-256, 64-128-256-512
#   3. five blocks:                      8-16-32-64-128, 16-32-64-128-256, 32-64-128-256-512
#   4. on the reference 32-64-128-256 (relu, 3x3 kernels, max pooling): activation (tanh, gelu),
#      5x5 kernels, average pooling
# 3 seeds per candidate. The script only trains them and prints the table; we chose the CNN
# from that table (32-64-128-256, see q2_5_cnn.py). About 25 minutes on a GPU.
#     python scripts/part2/q2_5_cnn_search.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part2.classify import run_seeds
from results import result_path, summary_table

EXPERIMENT = "part2/q2_5_cnn_search"
BEST = [32, 64, 128, 256]

# (run name, model spec): every spec is a CNN with these channels plus its changes
CANDIDATES = [
    # 1. three blocks, doubling the width
    ("cnn_16-32-64",        {"channels": [16, 32, 64]}),
    ("cnn_32-64-128",       {"channels": [32, 64, 128]}),
    ("cnn_64-128-256",      {"channels": [64, 128, 256]}),
    ("cnn_128-256-512",     {"channels": [128, 256, 512]}),
    # 2. four blocks, doubling the width
    ("cnn_8-16-32-64",      {"channels": [8, 16, 32, 64]}),
    ("cnn_16-32-64-128",    {"channels": [16, 32, 64, 128]}),
    ("cnn_32-64-128-256",   {"channels": BEST}),
    ("cnn_64-128-256-512",  {"channels": [64, 128, 256, 512]}),
    # 3. five blocks
    ("cnn_8-16-32-64-128",  {"channels": [8, 16, 32, 64, 128]}),
    ("cnn_16-32-64-128-256", {"channels": [16, 32, 64, 128, 256]}),
    ("cnn_32-64-128-256-512", {"channels": [32, 64, 128, 256, 512]}),
    # 4. on the reference (32-64-128-256): activation, kernel size, pooling
    ("cnn_32-64-128-256_tanh", {"channels": BEST, "activation": "tanh"}),
    ("cnn_32-64-128-256_gelu", {"channels": BEST, "activation": "gelu"}),
    ("cnn_32-64-128-256_k5",      {"channels": BEST, "kernel_size": 5}),
    ("cnn_32-64-128-256_avgpool", {"channels": BEST, "pool": "avg"}),
]

for run_name, changes in CANDIDATES:
    # skip the candidates that are already trained (all 3 seeds)
    if result_path(EXPERIMENT, run_name, 2).exists():
        continue

    model = {"name": "cnn"}
    for key in changes:
        model[key] = changes[key]

    config = {
        "experiment": EXPERIMENT,
        "run_name": run_name,
        "model": model,
        # the same protocol as the MLP (q2_2_protocol.py), so only the model differs
        "optimizer": "adam",
        "lr": 1e-3,
        "schedule": "cosine",
        "weight_decay": 0.0,
        "epochs": 50,
        "patience": 10,
        "batch_size": 64,
        "normalize": True,
    }
    run_seeds(config, verbose=False)

print(summary_table(EXPERIMENT))
