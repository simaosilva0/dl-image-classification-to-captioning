# Q3.2 exploration, step 1: how h_0 is computed from the image features f, in 3 sub-steps.
# Start: frozen Q2.5 CNN, the image only in h_0, GRU with memory 256, embedding 256, dropout 0.3.
#   1a. baseline h_0 = f against h_0 = LayerNorm(f); the winner is called X
#   1b. h_0 = W X + b with W 256 -> 256 and 256 -> 512 (GRU memory 512), against the winner of 1a
#   1c. only if 1b chose a Linear: tanh(W X + b) with the same size, against it
# Seeds 0, 1, 2, validation only; the winner is chosen by the rule of part3/explore.py and saved for step 2.
#     python scripts/part3/q3_2_explore_h0.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import FROZEN_CNN, changed, choose_winner, print_table, save_choice, settings, train_run

EXPERIMENT = "part3/q3_2_explore_h0"

# the start of the exploration (every setting that a later step changes is written here)
BASE = settings({
    "experiment": EXPERIMENT,
    "run_name": "base",
    "encoder": {"name": "cnn", "channels": [32, 64, 128, 256]},
    "pretrained": FROZEN_CNN,
    "freeze_encoder": True,
    "feature_norm": "none",
    "init_hidden": "none",
    "init_activation": "none",
    "hidden_dim": 256,
    "image_every_step": False,
    "rnn": "gru",
    "embed_dim": 256,
    "dropout": 0.3,
})

# 1a: f or LayerNorm(f)
f_alone = changed(BASE, {"feature_norm": "none"})
layer_norm = changed(BASE, {"feature_norm": "layernorm"})
train_run(EXPERIMENT, "f_256_none", f_alone)
train_run(EXPERIMENT, "ln_256_none", layer_norm)
step_a = [
    ("h_0 = f (baseline)", EXPERIMENT, "f_256_none"),
    ("h_0 = LayerNorm(f)", EXPERIMENT, "ln_256_none"),
]
winner_a = choose_winner(step_a)
print_table("step 1a: f or LayerNorm(f)", step_a, winner_a)

# X is the winner of 1a; the runs built on f alone get the prefix "f_"
if winner_a[2] == "ln_256_none":
    x_settings = layer_norm
    x_name = "LayerNorm(f)"
    prefix = ""
else:
    x_settings = f_alone
    x_name = "f"
    prefix = "f_"

# 1b: a Linear from X to h_0, with memory 256 or 512
step_b = [(f"h_0 = {x_name} (1a)", winner_a[1], winner_a[2])]
for size in [256, 512]:
    run_name = f"{prefix}linear_{size}_none"
    train_run(EXPERIMENT, run_name, changed(x_settings, {"init_hidden": "linear", "hidden_dim": size}))
    step_b.append((f"h_0 = W {x_name} + b, 256 -> {size}", EXPERIMENT, run_name))
winner_b = choose_winner(step_b)
print_table(f"step 1b: a Linear on {x_name}", step_b, winner_b)

# 1c: tanh around the Linear, only if 1b chose a Linear
winner = winner_b
candidates = step_b
if winner_b != step_b[0]:
    size = 256
    if winner_b[2].endswith("512_none"):
        size = 512
    run_name = f"{prefix}linear_{size}_tanh"
    tanh_settings = changed(x_settings, {"init_hidden": "linear", "hidden_dim": size, "init_activation": "tanh"})
    train_run(EXPERIMENT, run_name, tanh_settings)
    step_c = [winner_b, (f"h_0 = tanh(W {x_name} + b), 256 -> {size}", EXPERIMENT, run_name)]
    winner = choose_winner(step_c)
    print_table("step 1c: tanh around the Linear", step_c, winner)
    candidates = step_c

save_choice("h0", winner, candidates)
print(f"\nstep 1 winner: {winner[0]}")
