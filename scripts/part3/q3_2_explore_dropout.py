# Q3.2 exploration, step 5: dropout. Reference: the winner of step 4 (dropout 0.3). Variants: dropout
# 0.2 and 0.5. Seeds 0, 1, 2, validation only; the winner is chosen by the rule of part3/explore.py
# and saved for step 6.
#     python scripts/part3/q3_2_explore_dropout.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import changed, choose_winner, load_choice, print_table, save_choice, train_run

EXPERIMENT = "part3/q3_2_explore_dropout"

# start from the winner of step 4
reference = load_choice("rnn")
base = reference["settings"]

candidates = [(f"{base['dropout']} (reference, step 4)", reference["experiment"], reference["run_name"])]
for p in [0.2, 0.5]:
    run_name = f"dropout_{p}"
    train_run(EXPERIMENT, run_name, changed(base, {"dropout": p}))
    candidates.append((str(p), EXPERIMENT, run_name))
winner = choose_winner(candidates)
print_table("step 5: dropout", candidates, winner)
save_choice("dropout", winner, candidates)
