# Q4.1: a small Transformer decoder trained from scratch (pre-LayerNorm blocks with causal
# self-attention and cross-attention to the 8 x 8 grid of our frozen Q2.5 CNN), chosen on validation
# in two steps like Q3.2 (seeds 0, 1, 2 each):
#   step 1: number of blocks 2, 3 or 4 (dropout 0.1)
#   step 2: dropout 0.1 or 0.3 for the best number of blocks
# Then the chosen Transformer is compared with our best RNN captioner (the final GRU of Q3.2, trained
# again here as run "gru" so that both training times are measured on the same machine), and with
# the same GRU on the frozen CNN (the Q3.2 model before step 6, so that only the decoder changes,
# also trained again here as run "gru_frozen"):
# BLEU-4 and perplexity on validation and test, parameters, and training time.
# The chosen Transformer is saved in results/part4/q4_1_choice.json.
#     python scripts/part4/q4_1_transformer.py

import json
import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from part3.caption import DEFAULT_SEEDS, run_experiment
from part3.explore import final_model, load_choice, train_run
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


# Mean and std of one metric over the seeds of a run.
def stat(runs, key):
    values = []
    for run in runs:
        values.append(run["metrics"][key])
    return mean_std(values)


# The best of several runs: the highest mean val BLEU-4 wins, but runs less than one std below it count
# as tied with it. Among the tied runs a clearly lower val perplexity (a gap larger than the two stds)
# wins, and otherwise the run with the fewest trained parameters.
def choose(candidates):
    # the highest mean val BLEU-4 (the first one on an exact tie)
    best = None
    best_mean = None
    for name in candidates:
        mean, _ = stat(candidates[name], "best_val_bleu")
        if best is None or mean > best_mean:
            best = name
            best_mean = mean
    _, best_std = stat(candidates[best], "best_val_bleu")

    # the runs tied with it
    tied = []
    for name in candidates:
        mean, _ = stat(candidates[name], "best_val_bleu")
        if mean >= best_mean - best_std:
            tied.append(name)

    # the tied run with the lowest val perplexity (then the fewest parameters)
    lowest = None
    lowest_key = None
    for name in tied:
        ppl, _ = stat(candidates[name], "val_perplexity")
        key = (ppl, candidates[name][0]["num_params"])
        if lowest is None or key < lowest_key:
            lowest = name
            lowest_key = key
    best_ppl, best_ppl_std = stat(candidates[best], "val_perplexity")
    low_ppl, low_ppl_std = stat(candidates[lowest], "val_perplexity")
    if best_ppl - low_ppl > best_ppl_std + low_ppl_std:
        return lowest

    # perplexities tied too: the fewest trained parameters
    smallest = None
    for name in tied:
        params = candidates[name][0]["num_params"]
        if smallest is None or params < candidates[smallest][0]["num_params"]:
            smallest = name
    return smallest


# Print one row per run of a step: val BLEU-4, val perplexity, best epochs and trained parameters.
def print_rows(title, candidates):
    print(f"\n{title}")
    print("| run | val BLEU-4 | val perplexity | best epochs | trained params |")
    print("|---|---|---|---|---|")
    for name in candidates:
        runs = candidates[name]
        bleu_mean, bleu_std = stat(runs, "best_val_bleu")
        ppl_mean, ppl_std = stat(runs, "val_perplexity")
        epochs = []
        for run in runs:
            epochs.append(str(run["metrics"]["best_epoch"]))
        line = f"| {name} | {bleu_mean:.2f} ± {bleu_std:.2f} | {ppl_mean:.2f} ± {ppl_std:.2f} "
        line += f"| {','.join(epochs)} | {runs[0]['num_params']:,} |"
        print(line)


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

# the same GRU on the frozen CNN: the Q3.2 model before step 6 fine-tuned the encoder, also
# retrained here so that its time per epoch is measured on the same machine
gru_frozen = train_run(EXPERIMENT, "gru_frozen", load_choice("dropout")["settings"])

# the chosen Transformer against our best RNN captioner
print("\n| decoder | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity | trained params "
      "| total params | s per epoch | epochs | training time (min) |")
print("|---|---|---|---|---|---|---|---|---|---|")
rows = [("GRU (Q3.2, fine-tuned CNN)", gru), ("GRU (Q3.2, frozen CNN)", gru_frozen)]
rows.append((f"Transformer {best}", runs_of(EXPERIMENT, best)))
for name, runs in rows:
    # time per epoch, number of epochs and total training time of each seed
    seconds = []
    epochs = []
    minutes = []
    for run in runs:
        epoch_seconds = run["metrics"]["epoch_seconds"]
        seconds.append(sum(epoch_seconds) / len(epoch_seconds))
        epochs.append(str(len(epoch_seconds)))
        minutes.append(sum(epoch_seconds) / 60)
    seconds_mean, _ = mean_std(seconds)
    minutes_mean, _ = mean_std(minutes)

    line = f"| {name} "
    for key in ["best_val_bleu", "test_bleu", "val_perplexity", "test_perplexity"]:
        mean, std = stat(runs, key)
        line += f"| {mean:.2f} ± {std:.2f} "
    line += f"| {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {seconds_mean:.1f} | {','.join(epochs)} | {minutes_mean:.1f} |"
    print(line)
print(f"(device: {runs[0]['device']}; the seconds per epoch include generating the 1,000 val captions)")
