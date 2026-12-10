# Q3.2: the final CNN + GRU captioner, chosen on validation by the exploration scripts
# (scripts/part3/q3_2_explore_*.py): the frozen Q2.5 CNN, LayerNorm, h_0 = W LayerNorm(f) + b
# (256 -> 256), the image only in h_0, GRU with memory 256, embedding 256, dropout 0.3 (the defaults of
# part3/caption.py). Seeds 0, 1, 2: val/test BLEU-4 and perplexity, the loss and perplexity curves
# (figures/part3/q3_2_curves.pdf), the greedy captions of seed 0 for the first test image of 8 classes,
# 4 good and 4 bad (figures/part3/q3_2_examples.pdf), and statistics of the test captions for the
# typical errors.
# Run scripts/part2/q2_5_cnn_search.py first (the encoder loads its checkpoints). Then:
#     python scripts/part3/q3_2_captioner.py

import math
import sys
import textwrap
from collections import Counter
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt

from experiment import get_data
from load_data import CLASSES
from part3.caption import DEFAULT_SEEDS, run_experiment
from part3.vocab import tokenize
from results import REPO_ROOT, load_results, mean_std

# the final model is the step-1 winner of the exploration (the later steps kept it unchanged)
EXPERIMENT = "part3/q3_2_explore_h0"
PRETRAINED = "part2/q2_5_cnn_search/cnn_32-64-128-256"      # our Q2.5 classifier

# run name -> what it changes in the default config
ENCODERS = {
    "linear_256_none": {"pretrained": PRETRAINED, "freeze_encoder": True,
                        "init_hidden": "linear", "init_activation": "none", "hidden_dim": 256},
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


# the model was chosen on validation by the exploration scripts (q3_2_explore_*.py): only it is
# evaluated on the test set (train_missing only trains seeds that have no result yet)
RUN = "linear_256_none"

# the chosen model over 3 seeds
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

# greedy captions of seed 0 for the first test image of 8 classes: 4 good cases, then 4 bad ones
EXAMPLE_CLASSES = ["airplane", "bus", "cat", "dog", "elephant", "motorcycle", "train", "truck"]
data, _, _ = get_data()
for run in runs:
    if run["seed"] == 0:
        seed0 = run
        break
labels = data["test"]["labels"]

# index of the first test image of each of those classes
examples = []
for name in EXAMPLE_CLASSES:
    c = CLASSES.index(name)
    first = (labels == c).nonzero()[0].item()
    examples.append(first)

fig, axes = plt.subplots(2, 4, figsize=(10, 7.2))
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
    # a non-breaking space keeps the final "." on the line of the last word
    generated = generated.replace(" .", "\u00a0.")
    text = textwrap.fill("ours: " + generated, 34) + "\n\n" + textwrap.fill("ref: " + reference, 34)
    ax.set_xlabel(text, fontsize=8, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout(h_pad=1.5)
path = REPO_ROOT / "figures" / "part3" / "q3_2_examples.pdf"
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")

# statistics of the test captions of seed 0, for the typical errors
hyps = [caption.split() for caption in seed0["test_captions"]]
refs = [[tokenize(c) for c in captions] for captions in data["test"]["captions"]]
print(f"\ntest captions (seed 0): {len(set(seed0['test_captions']))} distinct out of {len(hyps)}; "
      f"mean length {sum(len(h) for h in hyps) / len(hyps):.2f} tokens "
      f"(references {sum(len(r) for rs in refs for r in rs) / (5 * len(refs)):.2f}); "
      f"{sum(h.count('<unk>') for h in hyps)} <unk>")
print("most repeated:", Counter(seed0["test_captions"]).most_common(3))
# words in many more generated captions than in the references of the same images
in_generated = Counter(w for h in hyps for w in set(h))
in_references = Counter(w for rs in refs for w in set(t for r in rs for t in r))
over = []
for w in in_generated:
    if in_generated[w] >= 15 and in_generated[w] >= 2 * in_references[w] and w != "<unk>":
        over.append((in_generated[w], in_references[w], w))
over.sort(reverse=True)
print("over-generated (captions with the word, images whose references have it, word):", over[:6])
