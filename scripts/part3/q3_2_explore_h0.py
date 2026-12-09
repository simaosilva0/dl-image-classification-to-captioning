# Q3.2 exploration, step 1: how h_0 is computed from the image features f. Baseline: h_0 = LayerNorm(f)
# (GRU memory 256 = the feature size), the image only in h_0, embedding 256, dropout 0.3. Variants:
# h_0 = W LayerNorm(f) + b with W 256 -> 256 and 256 -> 512, and tanh or ReLU around W LayerNorm(f) + b
# (256 -> 256). Frozen Q2.5 CNN, seeds 0, 1, 2, validation only.
#     python scripts/part3/q3_2_explore_h0.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_explore_h0"
FROZEN = {"pretrained": "part2/q2_5_cnn_search/cnn_32-64-128-256", "freeze_encoder": True}

# run name -> (row name, what it changes in the default config); the baseline comes first
VARIANTS = {
    "ln_256_none": ("LayerNorm(f) (baseline)",
                    {"init_hidden": "none", "init_activation": "none", "hidden_dim": 256}),
    "linear_256_none": ("W LayerNorm(f) + b, 256 -> 256",
                        {"init_hidden": "linear", "init_activation": "none", "hidden_dim": 256}),
    "linear_512_none": ("W LayerNorm(f) + b, 256 -> 512",
                        {"init_hidden": "linear", "init_activation": "none", "hidden_dim": 512}),
    "linear_256_tanh": ("tanh(W LayerNorm(f) + b), 256 -> 256",
                        {"init_hidden": "linear", "init_activation": "tanh", "hidden_dim": 256}),
    "linear_256_relu": ("ReLU(W LayerNorm(f) + b), 256 -> 256",
                        {"init_hidden": "linear", "init_activation": "relu", "hidden_dim": 256}),
}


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
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            for key in FROZEN:
                config[key] = FROZEN[key]
            changes = VARIANTS[run_name][1]
            for key in changes:
                config[key] = changes[key]
            run_experiment(config, seed)

print("\n| h_0 | val BLEU-4 | val perplexity | best epochs | trained params |")
print("|---|---|---|---|---|")
for run_name in VARIANTS:
    runs = runs_of(EXPERIMENT, run_name)
    bleu = mean_std([r["metrics"]["best_val_bleu"] for r in runs])
    ppl = mean_std([r["metrics"]["val_perplexity"] for r in runs])
    epochs = ",".join(str(r["metrics"]["best_epoch"]) for r in runs)
    print(f"| {VARIANTS[run_name][0]} | {bleu[0]:.2f} ± {bleu[1]:.2f} | {ppl[0]:.2f} ± {ppl[1]:.2f} "
          f"| {epochs} | {runs[0]['num_params']:,} |")
