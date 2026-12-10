# Q3.2 exploration, step 3: the size of the word embedding. Reference: the winner of step 2
# (embedding 256). Variants: embedding 128 and 512. Seeds 0, 1, 2, validation only; the winner is
# chosen by the rule of part3/explore.py and saved for step 4.
#     python scripts/part3/q3_2_explore_embedding.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import changed, choose_winner, load_choice, print_table, save_choice, train_run

EXPERIMENT = "part3/q3_2_explore_embedding"

# start from the winner of step 2
reference = load_choice("image")
base = reference["settings"]

candidates = [(f"{base['embed_dim']} (reference, step 2)", reference["experiment"], reference["run_name"])]
for size in [128, 512]:
    run_name = f"embed_{size}"
    train_run(EXPERIMENT, run_name, changed(base, {"embed_dim": size}))
    candidates.append((str(size), EXPERIMENT, run_name))
winner = choose_winner(candidates)
print_table("step 3: embedding size", candidates, winner)
save_choice("embedding", winner, candidates)
