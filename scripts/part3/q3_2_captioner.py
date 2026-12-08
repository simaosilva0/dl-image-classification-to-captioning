# Q3.2: the CNN + GRU captioner.
#   1. How the encoder (the Q2.5 CNN 32-64-128-256) starts: from random weights, or from our Q2.5
#      classifier (same seed), frozen or trained further with the decoder. Seeds 0, 1 and 2 of each,
#      compared on validation (mean ± std). RUN: the encoders whose mean val BLEU-4 is within one std
#      of the best are tied, and among them we take the one with the fewest trained parameters (the
#      simplest). These runs are also the frozen vs jointly trained comparison of Q3.3(a)(ii).
#   2. RUN over 3 seeds: val/test BLEU-4 and perplexity, the loss and perplexity curves
#      (figures/part3/q3_2_curves.pdf), and the greedy captions of seed 0 for the first test image of
#      each class (figures/part3/q3_2_examples.pdf): fixed in advance, not hand-picked.
# Run scripts/part2/q2_5_cnn_search.py first (the pretrained encoders load its checkpoints). Then:
#     python scripts/part3/q3_2_captioner.py

import math
import sys
import textwrap
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt

from experiment import get_data
from load_data import CLASSES
from part3.caption import DEFAULT_SEEDS, run_experiment
from results import REPO_ROOT, load_results, mean_std

EXPERIMENT = "part3/q3_2_captioner"
PRETRAINED = "part2/q2_5_cnn_search/cnn_32-64-128-256"      # our Q2.5 classifier

# run name -> what it changes in the default config
ENCODERS = {
    "cnn_scratch": {},                                                       # random start
    "cnn_pretrained_frozen": {"pretrained": PRETRAINED, "freeze_encoder": True},
    "cnn_pretrained_finetuned": {"pretrained": PRETRAINED},                  # trained further
}


# The results of one run name (one per seed, sorted by seed).
def runs_of(run_name):
    runs = []
    for result in load_results(EXPERIMENT):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# Train the seeds of a run that have no results yet.
def train_missing(run_name, seeds):
    for seed in seeds:
        done = False
        for result in runs_of(run_name):
            if result["seed"] == seed:
                done = True
        if not done:
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            changes = ENCODERS[run_name]
            for key in changes:
                config[key] = changes[key]
            run_experiment(config, seed)


# "mean ± std" of a list of numbers.
def mean_std_text(values):
    mean, std = mean_std(values)
    return f"{mean:.2f} ± {std:.2f}"


# 1. how the encoder starts: seeds 0, 1, 2 of each, on validation only
for run_name in ENCODERS:
    train_missing(run_name, DEFAULT_SEEDS)

print("| encoder | val BLEU-4 | val perplexity | distinct val captions | best epochs "
      "| trained params | total params |")
print("|---|---|---|---|---|---|---|")
val_bleu = {}
for run_name in ENCODERS:
    runs = runs_of(run_name)
    val_bleus = []
    val_perplexities = []
    distinct_captions = []
    best_epochs = []
    for run in runs:
        val_bleus.append(run["metrics"]["best_val_bleu"])
        val_perplexities.append(run["metrics"]["val_perplexity"])
        distinct_captions.append(len(set(run["val_captions"])))
        best_epochs.append(str(run["metrics"]["best_epoch"]))
    # (mean, std) of the val BLEU-4, to choose RUN below
    val_bleu[run_name] = mean_std(val_bleus)

    line = f"| {run_name} | {mean_std_text(val_bleus)} | {mean_std_text(val_perplexities)} "
    line += f"| {mean_std_text(distinct_captions)} | {','.join(best_epochs)} "
    line += f"| {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} |"
    print(line)

# the encoder with the best mean val BLEU-4
best = None
for run_name in ENCODERS:
    if best is None or val_bleu[run_name][0] > val_bleu[best][0]:
        best = run_name

# the encoders within one std of it are tied
best_mean, best_std = val_bleu[best]
tied = []
for run_name in ENCODERS:
    if val_bleu[run_name][0] >= best_mean - best_std:
        tied.append(run_name)

# among the tied ones, the one with the fewest trained parameters
RUN = None
fewest = None
for run_name in tied:
    num_params = runs_of(run_name)[0]["num_params"]
    if fewest is None or num_params < fewest:
        RUN = run_name
        fewest = num_params
print(f"best mean val BLEU-4: {best}; within one std of it: {tied}; "
      f"chosen (fewest trained parameters): {RUN}")

# 2. the chosen one over 3 seeds
train_missing(RUN, DEFAULT_SEEDS)
runs = runs_of(RUN)
seeds = []
val_bleus = []
test_bleus = []
val_perplexities = []
test_perplexities = []
best_epochs = []
first_epoch_seconds = 0
for run in runs:
    metrics = run["metrics"]
    seeds.append(str(run["seed"]))
    val_bleus.append(metrics["best_val_bleu"])
    test_bleus.append(metrics["test_bleu"])
    val_perplexities.append(metrics["val_perplexity"])
    test_perplexities.append(metrics["test_perplexity"])
    best_epochs.append(str(metrics["best_epoch"]))
    first_epoch_seconds += metrics["epoch_seconds"][0]

print("\n| run | seeds | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity | best epochs |")
print("|---|---|---|---|---|---|---|")
line = f"| {RUN} | {','.join(seeds)} "
line += f"| {mean_std_text(val_bleus)} | {mean_std_text(test_bleus)} "
line += f"| {mean_std_text(val_perplexities)} | {mean_std_text(test_perplexities)} "
line += f"| {','.join(best_epochs)} |"
print(line)
print(f"{runs[0]['num_params']:,} parameters, vocabulary {runs[0]['vocab_size']} tokens, "
      f"{first_epoch_seconds / len(runs):.1f} s per epoch ({runs[0]['device']})")

# loss and perplexity curves (perplexity = exp(loss per token)), and the val BLEU-4 per epoch
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for run in runs:
    metrics = run["metrics"]
    seed = run["seed"]
    epochs = range(1, len(metrics["train_loss"]) + 1)

    train_perplexity = []
    for loss in metrics["train_loss"]:
        train_perplexity.append(math.exp(loss))
    val_perplexity = []
    for loss in metrics["val_loss"]:
        val_perplexity.append(math.exp(loss))

    # the first line picks a colour, the other lines of the same seed reuse it
    lines = axes[0].plot(epochs, metrics["train_loss"], label=f"train, seed {seed}")
    color = lines[0].get_color()
    axes[0].plot(epochs, metrics["val_loss"], "--", color=color, label=f"val, seed {seed}")
    axes[1].plot(epochs, train_perplexity, color=color)
    axes[1].plot(epochs, val_perplexity, "--", color=color)
    axes[2].plot(epochs, metrics["val_bleu"], color=color)
    # a dot on the best epoch
    best_epoch = metrics["best_epoch"]
    axes[2].plot(best_epoch, metrics["val_bleu"][best_epoch - 1], "o", color=color)

y_labels = ["loss (cross-entropy per token)", "perplexity", "val BLEU-4 (dot = best epoch)"]
for i in range(3):
    axes[i].set_xlabel("epoch")
    axes[i].set_ylabel(y_labels[i])
    axes[i].grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.tight_layout()
path = REPO_ROOT / "figures" / "part3" / "q3_2_curves.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")

# greedy captions of seed 0 for the first test image of each class
data, _, _ = get_data()
for run in runs:
    if run["seed"] == 0:
        seed0 = run
        break
labels = data["test"]["labels"]

# index of the first test image of each class
examples = []
for c in range(len(CLASSES)):
    first = (labels == c).nonzero()[0].item()
    examples.append(first)

fig, axes = plt.subplots(2, 5, figsize=(13, 7))
axes = axes.flatten()
print("\n| test image | class | generated (seed 0) | first reference |\n|---|---|---|---|")
for j in range(len(examples)):
    i = examples[j]
    ax = axes[j]
    generated = seed0["test_captions"][i]
    reference = data["test"]["captions"][i][0]
    print(f"| {i} | {CLASSES[labels[i]]} | {generated} | {reference} |")

    # imshow wants (H, W, 3)
    ax.imshow(data["test"]["images"][i].permute(1, 2, 0))
    ax.set_title(f"test {i} ({CLASSES[labels[i]]})", fontsize=9)
    text = textwrap.fill("ours: " + generated, 30) + "\n\n" + textwrap.fill("ref: " + reference, 30)
    ax.set_xlabel(text, fontsize=8, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
path = REPO_ROOT / "figures" / "part3" / "q3_2_examples.pdf"
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")
