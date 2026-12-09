# Q3.2 exploration, step 5: dropout. Reference (steps 1-4): dropout 0.3, GRU, embedding 256,
# h_0 = W LayerNorm(f) + b (256 -> 256), the image only in h_0, memory 256. Variants: dropout 0.2
# and 0.5. Frozen Q2.5 CNN, seeds 0, 1, 2, validation only.
#     python scripts/part3/q3_2_explore_dropout.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_explore_dropout"
FROZEN = {"pretrained": "part2/q2_5_cnn_search/cnn_32-64-128-256", "freeze_encoder": True}
REFERENCE = ("part3/q3_2_explore_h0", "linear_256_none")      # dropout 0.3: the model of steps 1-4
VARIANTS = {"dropout_0.2": 0.2, "dropout_0.5": 0.5}


# The results of a run name of an experiment, one per seed.
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# train the seeds of each variant that have no results yet
for run_name in VARIANTS:
    for seed in DEFAULT_SEEDS:
        done = False
        for result in runs_of(EXPERIMENT, run_name):
            if result["seed"] == seed:
                done = True
        if not done:
            config = {"experiment": EXPERIMENT, "run_name": run_name, "dropout": VARIANTS[run_name]}
            for key in FROZEN:
                config[key] = FROZEN[key]
            run_experiment(config, seed)

print("\n| dropout | val BLEU-4 | val perplexity | best epochs | trained params |")
print("|---|---|---|---|---|")
rows = [("0.3 (reference)", runs_of(*REFERENCE))]
for run_name in VARIANTS:
    rows.append((str(VARIANTS[run_name]), runs_of(EXPERIMENT, run_name)))
for name, runs in rows:
    bleu = mean_std([r["metrics"]["best_val_bleu"] for r in runs])
    ppl = mean_std([r["metrics"]["val_perplexity"] for r in runs])
    epochs = ",".join(str(r["metrics"]["best_epoch"]) for r in runs)
    print(f"| {name} | {bleu[0]:.2f} ± {bleu[1]:.2f} | {ppl[0]:.2f} ± {ppl[1]:.2f} | {epochs} "
          f"| {runs[0]['num_params']:,} |")
