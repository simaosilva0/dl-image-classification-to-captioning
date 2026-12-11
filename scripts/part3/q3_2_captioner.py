# Q3.2: the final captioner, chosen on validation by the exploration scripts
# (scripts/part3/q3_2_explore_*.py, run them first): the winner of the last step, read from
# results/part3/q3_2_choices/encoder.json. Seeds 0, 1, 2: val/test BLEU-4 and perplexity, the loss and
# perplexity curves (figures/part3/q3_2_curves.pdf), the greedy captions of seed 0 for 8 chosen
# test images, 4 good and 4 bad (figures/part3/q3_2_examples.pdf), and statistics of the test
# captions for the typical errors. This script trains nothing.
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
from part3.explore import final_model, runs_of
from part3.vocab import tokenize
from results import REPO_ROOT, mean_std

# the final model is the winner of the last exploration step (part3/explore.py)
final = final_model()
RUN = final["run_name"]


# "mean ± std" of a list of numbers.
def mean_std_text(values):
    mean, std = mean_std(values)
    return f"{mean:.2f} ± {std:.2f}"


# the chosen model over 3 seeds (the exploration already trained it; only it is reported on test)
runs = runs_of(final["experiment"], RUN)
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
# drawn at its size in the report (the full text width, fonts about 7 pt)
plt.rcParams["font.size"] = 7.5
fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.1))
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
    lines = axes[0].plot(epochs, metrics["train_loss"])
    color = lines[0].get_color()
    axes[0].plot(epochs, metrics["val_loss"], "--", color=color)
    axes[1].plot(epochs, train_perplexity, color=color, label=f"seed {seed}")
    axes[1].plot(epochs, val_perplexity, "--", color=color)
    axes[2].plot(epochs, metrics["val_bleu"], color=color)
    # a dot on the best epoch
    best_epoch = metrics["best_epoch"]
    axes[2].plot(best_epoch, metrics["val_bleu"][best_epoch - 1], "o", color=color)

y_labels = ["loss (per token)", "perplexity", "val BLEU-4"]
for i in range(3):
    axes[i].set_xlabel("epoch")
    axes[i].set_ylabel(y_labels[i])
    axes[i].grid(alpha=0.3)
# solid = training, dashed = validation (said in the caption); the legend only names the seeds
axes[1].legend(fontsize=6.5)
fig.tight_layout(pad=0.3)
# tight_layout leaves the first y label slightly outside the figure: move the plots right a bit
fig.subplots_adjust(left=0.09)
path = REPO_ROOT / "figures" / "part3" / "q3_2_curves.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")

# greedy captions of seed 0 for 8 test images of 8 different classes, chosen by us among the first
# images of each class: 4 good cases (airplane, bus, giraffe, train), then 4 bad ones (cat, dog,
# motorcycle, truck)
EXAMPLES = [9, 4, 20, 57, 1, 8, 6, 11]
data, _, _ = get_data()
for run in runs:
    if run["seed"] == 0:
        seed0 = run
        break
labels = data["test"]["labels"]

examples = EXAMPLES

fig, axes = plt.subplots(2, 4, figsize=(6.3, 4.6))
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
    ax.set_title(f"test {i} ({CLASSES[labels[i]]})", fontsize=7.5, pad=2)
    # a non-breaking space keeps the final "." on the line of the last word
    generated = generated.replace(" .", "\u00a0.")
    text = textwrap.fill("ours: " + generated, 30) + "\n" + textwrap.fill("ref: " + reference, 30)
    ax.set_xlabel(text, fontsize=7, loc="left", labelpad=2)
    ax.set_xticks([])
    ax.set_yticks([])
fig.tight_layout(pad=0.2, h_pad=0.6, w_pad=0.6)
path = REPO_ROOT / "figures" / "part3" / "q3_2_examples.pdf"
fig.savefig(path)
plt.close(fig)
print(f"saved {path.relative_to(REPO_ROOT)}")

# statistics of the test captions of seed 0, for the typical errors
hyps = []
for caption in seed0["test_captions"]:
    hyps.append(caption.split())
# the 5 tokenized references of each test image
refs = []
for captions in data["test"]["captions"]:
    image_refs = []
    for caption in captions:
        image_refs.append(tokenize(caption))
    refs.append(image_refs)

# lengths and <unk> count
hyp_tokens = 0
unk_count = 0
for h in hyps:
    hyp_tokens += len(h)
    unk_count += h.count("<unk>")
ref_tokens = 0
for image_refs in refs:
    for r in image_refs:
        ref_tokens += len(r)
distinct = len(set(seed0["test_captions"]))
line = f"\ntest captions (seed 0): {distinct} distinct out of {len(hyps)}; "
line += f"mean length {hyp_tokens / len(hyps):.2f} tokens "
line += f"(references {ref_tokens / (5 * len(refs)):.2f}); "
line += f"{unk_count} <unk>"
print(line)
print("most repeated:", Counter(seed0["test_captions"]).most_common(3))

# words in many more generated captions than in the references of the same images:
# for each word, the number of captions that use it, and the number of images whose references use it
in_generated = Counter()
for h in hyps:
    for w in set(h):
        in_generated[w] += 1
in_references = Counter()
for image_refs in refs:
    words = set()
    for r in image_refs:
        for w in r:
            words.add(w)
    for w in words:
        in_references[w] += 1
over = []
for w in in_generated:
    if in_generated[w] >= 15 and in_generated[w] >= 2 * in_references[w] and w != "<unk>":
        over.append((in_generated[w], in_references[w], w))
over.sort(reverse=True)
print("over-generated (captions with the word, images whose references have it, word):", over[:6])
