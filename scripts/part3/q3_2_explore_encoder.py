# Q3.2 exploration, step 6: how the encoder starts and trains. Reference: the winner of step 5 (the
# frozen Q2.5 CNN). Variants: the Q2.5 CNN fine-tuned with the decoder, and a CNN trained from
# scratch with the decoder. Seeds 0, 1, 2, validation only; the winner is the final model of Q3.2
# (scripts/part3/q3_2_captioner.py evaluates it on test).
#     python scripts/part3/q3_2_explore_encoder.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.explore import (changed, choose_winner, load_choice, print_table, runs_of, save_choice,
                           train_run)
from results import mean_std

EXPERIMENT = "part3/q3_2_explore_encoder"

# start from the winner of step 5
reference = load_choice("dropout")
base = reference["settings"]

train_run(EXPERIMENT, "finetuned", changed(base, {"freeze_encoder": False}))
train_run(EXPERIMENT, "scratch", changed(base, {"freeze_encoder": False, "pretrained": None}))
candidates = [
    ("frozen (reference, step 5)", reference["experiment"], reference["run_name"]),
    ("finetuned", EXPERIMENT, "finetuned"),
    ("scratch", EXPERIMENT, "scratch"),
]
winner = choose_winner(candidates)
print_table("step 6: the encoder", candidates, winner)
save_choice("encoder", winner, candidates)

# how many different captions each encoder writes for the validation images
print("\n| encoder | distinct val captions |")
print("|---|---|")
for name, experiment, run_name in candidates:
    counts = []
    for run in runs_of(experiment, run_name):
        counts.append(len(set(run["val_captions"])))
    mean, _ = mean_std(counts)
    print(f"| {name} | {mean:.0f} |")
