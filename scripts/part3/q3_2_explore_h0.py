# Q3.2 exploration: how h_0 is computed from the image features f (baseline: tanh(W LayerNorm(f) + b),
# W 256 -> 512). Everything else is the baseline (frozen Q2.5 CNN). Seed 0, validation only.
#   phase 1, no function around h_0:  LayerNorm(f) (GRU memory 256), W LayerNorm(f) + b with W 256 -> 256,
#                                     and with W 256 -> 512
#   phase 2, on the best of phase 1:  tanh and relu around h_0
#     python scripts/part3/q3_2_explore_h0.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_explore_h0"
BASELINE = {"pretrained": "part2/q2_5_cnn_search/cnn_32-64-128-256", "freeze_encoder": True}
SEED = 0

# run name -> what it changes in the baseline config
PHASE1 = {
    "ln_256_none": {"init_hidden": "none", "init_activation": "none", "hidden_dim": 256},
    "linear_256_none": {"init_hidden": "linear", "init_activation": "none", "hidden_dim": 256},
    "linear_512_none": {"init_hidden": "linear", "init_activation": "none", "hidden_dim": 512},
}


# The result of a run name and seed, training it first if it has no result yet.
def result_of(run_name, changes, seed=SEED):
    for result in load_results(EXPERIMENT):
        if result["run_name"] == run_name and result["seed"] == seed:
            return result
    config = {"experiment": EXPERIMENT, "run_name": run_name}
    for key in BASELINE:
        config[key] = BASELINE[key]
    for key in changes:
        config[key] = changes[key]
    return run_experiment(config, seed)


def print_row(run_name, result):
    m = result["metrics"]
    print(f"| {run_name} | {m['best_val_bleu']:.2f} | {m['val_perplexity']:.2f} | {m['best_epoch']} "
          f"| {result['num_params']:,} |")


header = "| h_0 | val BLEU-4 | val perplexity | best epoch | trained params |\n|---|---|---|---|---|"

# phase 1
results = {}
for run_name in PHASE1:
    results[run_name] = result_of(run_name, PHASE1[run_name])
print("\nphase 1 (no function around h_0), seed 0\n" + header)
for run_name in PHASE1:
    print_row(run_name, results[run_name])
best = None
for run_name in PHASE1:
    if best is None or results[run_name]["metrics"]["best_val_bleu"] > results[best]["metrics"]["best_val_bleu"]:
        best = run_name
print(f"best of phase 1: {best}")

# phase 2: the best one with tanh and relu around h_0
phase2 = {}
for activation in ["tanh", "relu"]:
    changes = dict(PHASE1[best])
    changes["init_activation"] = activation
    run_name = best.replace("_none", "_" + activation)
    phase2[run_name] = result_of(run_name, changes)
print("\nphase 2 (functions around the best h_0), seed 0\n" + header)
print_row(best, results[best])
for run_name in phase2:
    print_row(run_name, phase2[run_name])
print("baseline (linear_512_tanh in part3/q3_2_captioner, seed 0): val BLEU-4 16.47")

# all five over seeds 0, 1, 2 (mean ± std), next to the old baseline
ALL = dict(PHASE1)
ALL["linear_256_tanh"] = {"init_hidden": "linear", "init_activation": "tanh", "hidden_dim": 256}
ALL["linear_256_relu"] = {"init_hidden": "linear", "init_activation": "relu", "hidden_dim": 256}
print("\nall, seeds 0, 1, 2\n| h_0 | val BLEU-4 | val perplexity | best epochs | trained params |\n|---|---|---|---|---|")
for run_name in ALL:
    rs = [result_of(run_name, ALL[run_name], seed) for seed in (0, 1, 2)]
    bleu = mean_std([r["metrics"]["best_val_bleu"] for r in rs])
    ppl = mean_std([r["metrics"]["val_perplexity"] for r in rs])
    print(f"| {run_name} | {bleu[0]:.2f} ± {bleu[1]:.2f} | {ppl[0]:.2f} ± {ppl[1]:.2f} "
          f"| {','.join(str(r['metrics']['best_epoch']) for r in rs)} | {rs[0]['num_params']:,} |")
print("| old baseline linear_512_tanh | 16.42 ± 0.21 | 11.77 ± 0.20 | 11,9,5 | 2,994,312 |")
