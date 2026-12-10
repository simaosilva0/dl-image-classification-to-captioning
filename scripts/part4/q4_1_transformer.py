# Q4.1: a small Transformer decoder trained from scratch (pre-LayerNorm blocks with causal
# self-attention and cross-attention to the 8 x 8 grid of our frozen Q2.5 CNN), chosen on validation
# in two steps like Q3.2 (seeds 0, 1, 2 each):
#   step 1: number of blocks 2, 3 or 4 (dropout 0.1)
#   step 2: dropout 0.1 or 0.3 for the best number of blocks
# Then the chosen Transformer is compared with our best RNN captioner (the final GRU of Q3.2, trained
# again here as run "gru" so that both training times are measured on the same machine): BLEU-4 and
# perplexity on validation and test, parameters, and training time.
# The chosen Transformer is saved in results/part4/q4_1_choice.json.
#     python scripts/part4/q4_1_transformer.py

import json
import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import DEFAULT_SEEDS, run_experiment
from part3.explore import final_model, train_run
from results import RESULTS_DIR, load_results, mean_std

EXPERIMENT = "part4/q4_1_transformer"
CHOICE_PATH = RESULTS_DIR / "part4" / "q4_1_choice.json"     # the chosen Transformer

# every Transformer: frozen Q2.5 CNN, d_model 256, 4 heads, feed-forward 1024, the Part 2 protocol
BASE = {
    "pretrained": "part2/q2_5_cnn_search/cnn_32-64-128-256",
    "freeze_encoder": True,
    "decoder": "transformer",
    "embed_dim": 256,
    "num_heads": 4,
    "ff_dim": 1024,
}


# The results of a run name of an experiment, one per seed.
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# Train the seeds of a Transformer run (BASE plus some changes) that have no results yet, and return its results.
def train(run_name, changes):
    for seed in DEFAULT_SEEDS:
        done = False
        for result in runs_of(EXPERIMENT, run_name):
            if result["seed"] == seed:
                done = True
        if not done:
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            for key in BASE:
                config[key] = BASE[key]
            for key in changes:
                config[key] = changes[key]
            run_experiment(config, seed)
    return runs_of(EXPERIMENT, run_name)


# mean and std of one metric over the seeds of a run
def stat(runs, key):
    return mean_std([r["metrics"][key] for r in runs])


# The best of several runs with the rule of Q3.2: the best mean val BLEU-4; options less than one std
# below it are tied, and ties go to the lower val perplexity (if the gap is larger than the stds),
# then to fewer trained parameters.
def choose(candidates):
    best = max(candidates, key=lambda name: stat(candidates[name], "best_val_bleu")[0])
    best_mean, best_std = stat(candidates[best], "best_val_bleu")
    tied = []
    for name in candidates:
        if stat(candidates[name], "best_val_bleu")[0] >= best_mean - best_std:
            tied.append(name)

    def tie_key(name):
        ppl, ppl_std = stat(candidates[name], "val_perplexity")
        return (ppl, candidates[name][0]["num_params"])

    lowest = min(tied, key=tie_key)
    best_ppl, best_ppl_std = stat(candidates[best], "val_perplexity")
    low_ppl, low_ppl_std = stat(candidates[lowest], "val_perplexity")
    if best_ppl - low_ppl > best_ppl_std + low_ppl_std:
        return lowest
    # perplexities tied too: fewest trained parameters
    return min(tied, key=lambda name: candidates[name][0]["num_params"])


def print_rows(title, candidates):
    print(f"\n{title}\n| run | val BLEU-4 | val perplexity | best epochs | trained params |\n|---|---|---|---|---|")
    for name in candidates:
        runs = candidates[name]
        bleu = stat(runs, "best_val_bleu")
        ppl = stat(runs, "val_perplexity")
        epochs = ",".join(str(r["metrics"]["best_epoch"]) for r in runs)
        print(f"| {name} | {bleu[0]:.2f} ± {bleu[1]:.2f} | {ppl[0]:.2f} ± {ppl[1]:.2f} | {epochs} "
              f"| {runs[0]['num_params']:,} |")


# step 1: number of blocks
step1 = {}
for layers in [2, 3, 4]:
    step1[f"L{layers}_p0.1"] = train(f"L{layers}_p0.1", {"num_layers": layers, "dropout": 0.1})
print_rows("step 1: number of blocks (dropout 0.1)", step1)
best1 = choose(step1)
layers = step1[best1][0]["config"]["num_layers"]
print(f"chosen: {best1}")

# step 2: dropout
step2 = {best1: step1[best1]}
step2[f"L{layers}_p0.3"] = train(f"L{layers}_p0.3", {"num_layers": layers, "dropout": 0.3})
print_rows(f"step 2: dropout ({layers} blocks)", step2)
best = choose(step2)
print(f"chosen: {best}")

# save the chosen run for q4_1_attention.py and q4_2_pretrained.py
CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(CHOICE_PATH, "w") as f:
    json.dump({"run_name": best}, f, indent=2)

# our best RNN captioner: the final model of Q3.2 (part3/explore.py), retrained here for a fair
# comparison of the training time
gru = train_run(EXPERIMENT, "gru", final_model()["settings"])

# the chosen Transformer against our best RNN captioner
print("\n| decoder | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity | trained params "
      "| total params | s per epoch | epochs | training time (min) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, runs in [("GRU (Q3.2)", gru), (f"Transformer {best}", runs_of(EXPERIMENT, best))]:
    seconds = [sum(r["metrics"]["epoch_seconds"]) / len(r["metrics"]["epoch_seconds"]) for r in runs]
    epochs = [len(r["metrics"]["epoch_seconds"]) for r in runs]
    minutes = [sum(r["metrics"]["epoch_seconds"]) / 60 for r in runs]
    line = f"| {name} "
    for key in ["best_val_bleu", "test_bleu", "val_perplexity", "test_perplexity"]:
        m, s = stat(runs, key)
        line += f"| {m:.2f} ± {s:.2f} "
    line += f"| {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {mean_std(seconds)[0]:.1f} | {','.join(str(e) for e in epochs)} | {mean_std(minutes)[0]:.1f} |"
    print(line)
print(f"(device: {runs[0]['device']}; the seconds per epoch include generating the 1,000 val captions)")
