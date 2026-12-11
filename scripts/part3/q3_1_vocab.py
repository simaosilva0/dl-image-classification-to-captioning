# Q3.1: the tokenizer and the vocabulary. Prints the vocabulary size and the <unk> rate in the
# validation captions for a few frequency thresholds, the caption lengths, and one padded mini-batch.
# Saves the length histogram to figures/part3/q3_1_caption_lengths.pdf.
#     python scripts/part3/q3_1_vocab.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt
import torch

from data import caption_loaders
from experiment import get_data, make_deterministic
from part3.caption import DEFAULT_CONFIG, get_vocab
from part3.vocab import Vocabulary, tokenize, word_counts
from results import REPO_ROOT

data, mean, std = get_data()
counts = word_counts(data["train"]["captions"])

# every token of every validation caption
val_tokens = []
for captions in data["validation"]["captions"]:
    for caption in captions:
        for token in tokenize(caption):
            val_tokens.append(token)

first_caption = data["train"]["captions"][0][0]
print("example:", first_caption, "->", tokenize(first_caption))
print(f"{len(counts)} distinct tokens in the training captions\n")

# vocabulary size and <unk> rate for a few frequency thresholds
print("| min count | vocabulary size (with the 4 special tokens) | <unk> in val captions (%) |")
print("|---|---|---|")
for min_count in [1, 2, 3, 5, 10]:
    vocab = Vocabulary.from_captions(data["train"]["captions"], min_count)
    unknown = 0
    for token in val_tokens:
        if token not in vocab.ids:
            unknown += 1
    unk = unknown / len(val_tokens)

    chosen = ""
    if min_count == DEFAULT_CONFIG["min_count"]:
        chosen = " (chosen)"
    print(f"| {min_count}{chosen} | {len(vocab)} | {100 * unk:.2f} |")

# caption lengths in tokens (without <bos> and <eos>)
print("\n| split | mean | median | 95% at most | max |\n|---|---|---|---|---|")
lengths = {}
for split in ["train", "validation"]:
    split_lengths = []
    for captions in data[split]["captions"]:
        for caption in captions:
            split_lengths.append(len(tokenize(caption)))
    lengths[split] = torch.tensor(split_lengths)

    x = lengths[split].float()
    print(f"| {split} | {x.mean():.2f} | {x.median():.0f} | {x.quantile(0.95):.0f} | {x.max():.0f} |")

# histogram of the training caption lengths (computed with torch, matplotlib only draws it)
# drawn at its size in the report (half the text width)
fig, ax = plt.subplots(figsize=(3.1, 1.75))
histogram = torch.bincount(lengths["train"])
percents = 100 * histogram / histogram.sum()
ax.bar(range(len(histogram)), percents.tolist(), width=0.9)
ax.set_xlabel("caption length (tokens, punctuation included)")
ax.set_ylabel("training captions (%)")
ax.set_xlim(0, 31)
ax.tick_params(labelsize=7)
ax.xaxis.label.set_size(7.5)
ax.yaxis.label.set_size(7.5)
fig.tight_layout(pad=0.3)
path = REPO_ROOT / "figures" / "part3" / "q3_1_caption_lengths.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(path)
print(f"\nsaved {path.relative_to(REPO_ROOT)}")

# how the skeleton's loaders batch captions of different lengths
vocab = get_vocab(DEFAULT_CONFIG["min_count"])
make_deterministic(0)
train_loader, _, _ = caption_loaders(data, vocab.encode, vocab.pad_id, 64, mean, std)
images, captions = next(iter(train_loader))
print(f"\none training mini-batch: images {tuple(images.shape)}, captions {tuple(captions.shape)}")
for row in captions[:3].tolist():
    words = []
    for i in row:
        words.append(vocab.tokens[i])
    print("  ", " ".join(words))

# one epoch: how much of a mini-batch is padding
pads = 0
total = 0
for _, captions in train_loader:
    targets = captions[:, 1:]
    pads += (targets == vocab.pad_id).sum().item()
    total += targets.numel()
print(f"{100 * pads / total:.1f}% of the target positions in the training mini-batches are <pad> "
      "(ignored by the loss)")
