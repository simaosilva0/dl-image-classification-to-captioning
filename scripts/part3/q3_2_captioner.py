"""Q3.2: the CNN + GRU captioner.

1. How the encoder (the Q2.5 CNN 32-64-128-256) starts: from random weights, or from our Q2.5
   classifier (same seed), frozen or trained further with the decoder. Seeds 0, 1 and 2 of each,
   compared on validation (mean ± std). RUN: the encoders whose mean val BLEU-4 is within one std
   of the best are tied, and among them we take the one with the fewest trained parameters (the
   simplest). These runs are also the frozen vs jointly trained comparison of Q3.3(a)(ii).
2. RUN over 3 seeds: val/test BLEU-4 and perplexity, the loss and perplexity curves
   (figures/part3/q3_2_curves.pdf), and the greedy captions of seed 0 for the first test image of
   each class (figures/part3/q3_2_examples.pdf): fixed in advance, not hand-picked.

Run scripts/part2/q2_5_cnn_search.py first (the pretrained encoders load its checkpoints). Then:
    python scripts/part3/q3_2_captioner.py
"""

import math
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

import matplotlib.pyplot as plt

from experiment import get_data
from load_data import CLASSES
from part3.caption import DEFAULT_SEEDS, run_experiment
from results import REPO_ROOT, load_results, mean_std

EXPERIMENT = "part3/q3_2_captioner"
PRETRAINED = "part2/q2_5_cnn_search/cnn_32-64-128-256"      # our Q2.5 classifier
ENCODERS = {
    "cnn_scratch": {},                                                       # random start
    "cnn_pretrained_frozen": {"pretrained": PRETRAINED, "freeze_encoder": True},
    "cnn_pretrained_finetuned": {"pretrained": PRETRAINED},                  # trained further
}


def runs_of(run_name):
    return [r for r in load_results(EXPERIMENT) if r["run_name"] == run_name]


def train_missing(run_name, seeds):
    for seed in seeds:
        if not any(r["seed"] == seed for r in runs_of(run_name)):
            run_experiment({"experiment": EXPERIMENT, "run_name": run_name, **ENCODERS[run_name]},
                           seed)


def fmt(values):
    m, s = mean_std(values)
    return f"{m:.2f} ± {s:.2f}"


# 1. how the encoder starts: seeds 0, 1, 2 of each, on validation only
for run_name in ENCODERS:
    train_missing(run_name, DEFAULT_SEEDS)
print("| encoder | val BLEU-4 | val perplexity | distinct val captions | best epochs "
      "| trained params | total params |")
print("|---|---|---|---|---|---|---|")
for run_name in ENCODERS:
    rs = runs_of(run_name)
    print(f"| {run_name} | {fmt([r['metrics']['best_val_bleu'] for r in rs])} "
          f"| {fmt([r['metrics']['val_perplexity'] for r in rs])} "
          f"| {fmt([len(set(r['val_captions'])) for r in rs])} "
          f"| {','.join(str(r['metrics']['best_epoch']) for r in rs)} "
          f"| {rs[0]['num_params']:,} | {rs[0]['num_params_total']:,} |")
val_bleu = {run_name: mean_std([r["metrics"]["best_val_bleu"] for r in runs_of(run_name)])
            for run_name in ENCODERS}
best = max(val_bleu, key=lambda run_name: val_bleu[run_name][0])
tied = [run_name for run_name in ENCODERS
        if val_bleu[run_name][0] >= val_bleu[best][0] - val_bleu[best][1]]
RUN = min(tied, key=lambda run_name: runs_of(run_name)[0]["num_params"])
print(f"best mean val BLEU-4: {best}; within one std of it: {tied}; "
      f"chosen (fewest trained parameters): {RUN}")

# 2. the chosen one over 3 seeds
train_missing(RUN, DEFAULT_SEEDS)
runs = runs_of(RUN)
metrics = [r["metrics"] for r in runs]
print("\n| run | seeds | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity | best epochs |")
print("|---|---|---|---|---|---|---|")
print(f"| {RUN} | {','.join(str(r['seed']) for r in runs)} "
      f"| {fmt([m['best_val_bleu'] for m in metrics])} | {fmt([m['test_bleu'] for m in metrics])} "
      f"| {fmt([m['val_perplexity'] for m in metrics])} | {fmt([m['test_perplexity'] for m in metrics])} "
      f"| {','.join(str(m['best_epoch']) for m in metrics)} |")
print(f"{runs[0]['num_params']:,} parameters, vocabulary {runs[0]['vocab_size']} tokens, "
      f"{sum(m['epoch_seconds'][0] for m in metrics) / len(metrics):.1f} s per epoch "
      f"({runs[0]['device']})")

# loss and perplexity curves (perplexity = exp(loss per token)), and the val BLEU-4 per epoch
fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
for r in runs:
    m = r["metrics"]
    epochs = range(1, len(m["train_loss"]) + 1)
    line, = axes[0].plot(epochs, m["train_loss"], label=f"train, seed {r['seed']}")
    axes[0].plot(epochs, m["val_loss"], "--", color=line.get_color(), label=f"val, seed {r['seed']}")
    axes[1].plot(epochs, [math.exp(x) for x in m["train_loss"]], color=line.get_color())
    axes[1].plot(epochs, [math.exp(x) for x in m["val_loss"]], "--", color=line.get_color())
    axes[2].plot(epochs, m["val_bleu"], color=line.get_color())
    best = m["best_epoch"]
    axes[2].plot(best, m["val_bleu"][best - 1], "o", color=line.get_color())
for ax, label in zip(axes, ("loss (cross-entropy per token)", "perplexity",
                            "val BLEU-4 (dot = best epoch)")):
    ax.set_xlabel("epoch")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.tight_layout()
path = REPO_ROOT / "figures" / "part3" / "q3_2_curves.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")

# greedy captions of seed 0 for the first test image of each class
data, _, _ = get_data()
seed0 = next(r for r in runs if r["seed"] == 0)
labels = data["test"]["labels"]
examples = [(labels == c).nonzero()[0].item() for c in range(len(CLASSES))]
fig, axes = plt.subplots(2, 5, figsize=(13, 7))
print("\n| test image | class | generated (seed 0) | first reference |\n|---|---|---|---|")
for ax, i in zip(axes.flat, examples):
    generated, reference = seed0["test_captions"][i], data["test"]["captions"][i][0]
    print(f"| {i} | {CLASSES[labels[i]]} | {generated} | {reference} |")
    ax.imshow(data["test"]["images"][i].permute(1, 2, 0))     # (3, H, W) -> (H, W, 3)
    ax.set_title(f"test {i} ({CLASSES[labels[i]]})", fontsize=9)
    ax.set_xlabel(textwrap.fill("ours: " + generated, 30) + "\n\n"
                  + textwrap.fill("ref: " + reference, 30), fontsize=8, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout()
path = REPO_ROOT / "figures" / "part3" / "q3_2_examples.pdf"
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")
