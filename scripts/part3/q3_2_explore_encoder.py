# Q3.2 exploration, step 6: how the encoder starts and trains. Reference
# (steps 1-5): frozen Q2.5 CNN, LayerNorm, h_0 = W LayerNorm(f) + b (256 -> 256), the image only in
# h_0, GRU with memory 256, embedding 256, dropout 0.3. Variants: finetuned and from scratch.
# Seeds 0, 1, 2, validation only.
#     python scripts/part3/q3_2_explore_encoder.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_explore_encoder"
PRETRAINED = "part2/q2_5_cnn_search/cnn_32-64-128-256"
REFERENCE = ("part3/q3_2_explore_h0", "linear_256_none")      # frozen, with LayerNorm: steps 1-5

# run name -> what it changes in the default config
VARIANTS = {
    "finetuned": {"pretrained": PRETRAINED},
    "scratch": {},
}


# The results of a run name of an experiment, one per seed.
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


for run_name in VARIANTS:
    for seed in DEFAULT_SEEDS:
        done = False
        for result in runs_of(EXPERIMENT, run_name):
            if result["seed"] == seed:
                done = True
        if not done:
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            for key in VARIANTS[run_name]:
                config[key] = VARIANTS[run_name][key]
            run_experiment(config, seed)

print("\n| encoder | val BLEU-4 | val perplexity | distinct val captions | best epochs | trained params |")
print("|---|---|---|---|---|---|")
rows = [("frozen (reference)", runs_of(*REFERENCE))]
for run_name in VARIANTS:
    rows.append((run_name, runs_of(EXPERIMENT, run_name)))
for name, runs in rows:
    bleu = mean_std([r["metrics"]["best_val_bleu"] for r in runs])
    ppl = mean_std([r["metrics"]["val_perplexity"] for r in runs])
    distinct = mean_std([len(set(r["val_captions"])) for r in runs])
    epochs = ",".join(str(r["metrics"]["best_epoch"]) for r in runs)
    print(f"| {name} | {bleu[0]:.2f} ± {bleu[1]:.2f} | {ppl[0]:.2f} ± {ppl[1]:.2f} "
          f"| {distinct[0]:.0f} | {epochs} | {runs[0]['num_params']:,} |")
