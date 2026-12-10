# Q3.2 exploration, step 4: LSTM instead of GRU. Reference: the winner of step 3 (a GRU). Variant: an
# LSTM (c_0 = 0) with the same h_0. Seeds 0, 1, 2, validation only; the winner is chosen by the rule
# of part3/explore.py and saved for step 5.
#     python scripts/part3/q3_2_explore_rnn.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import changed, choose_winner, load_choice, print_table, save_choice, train_run

EXPERIMENT = "part3/q3_2_explore_rnn"

# start from the winner of step 3
reference = load_choice("embedding")
base = reference["settings"]

train_run(EXPERIMENT, "lstm", changed(base, {"rnn": "lstm"}))
candidates = [
    ("GRU (reference, step 3)", reference["experiment"], reference["run_name"]),
    ("LSTM", EXPERIMENT, "lstm"),
]
winner = choose_winner(candidates)
print_table("step 4: GRU or LSTM", candidates, winner)
save_choice("rnn", winner, candidates)
