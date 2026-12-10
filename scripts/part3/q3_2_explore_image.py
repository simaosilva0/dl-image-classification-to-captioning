# Q3.2 exploration, step 2: where the image enters. Reference: the winner of step 1 (the image only
# in h_0). Variant: the image also at every step, next to the word embedding. Seeds 0, 1, 2,
# validation only; the winner is chosen by the rule of part3/explore.py and saved for step 3.
#     python scripts/part3/q3_2_explore_image.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import changed, choose_winner, load_choice, print_table, save_choice, train_run

EXPERIMENT = "part3/q3_2_explore_image"

# start from the winner of step 1
reference = load_choice("h0")
base = reference["settings"]

train_run(EXPERIMENT, "h0_and_every_step", changed(base, {"image_every_step": True}))
candidates = [
    ("only h_0 (reference, step 1)", reference["experiment"], reference["run_name"]),
    ("h_0 and every step", EXPERIMENT, "h0_and_every_step"),
]
winner = choose_winner(candidates)
print_table("step 2: where the image enters", candidates, winner)
save_choice("image", winner, candidates)
