"""Q3.1: the tokenizer and the vocabulary. Prints the vocabulary size and the <unk> rate in the
validation captions for a few frequency thresholds, the caption lengths, and one padded mini-batch;
saves the length histogram to figures/part3/q3_1_caption_lengths.pdf.

    python scripts/part3/q3_1_vocab.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

import matplotlib.pyplot as plt
import torch

from data import caption_loaders
from experiment import get_data, make_deterministic
from part3.caption import DEFAULT_CONFIG, get_vocab
from part3.vocab import Vocabulary, tokenize, word_counts
from results import REPO_ROOT

data, mean, std = get_data()
counts = word_counts(data["train"]["captions"])
val_tokens = [t for captions in data["validation"]["captions"] for c in captions for t in tokenize(c)]

print("example:", data["train"]["captions"][0][0], "->", tokenize(data["train"]["captions"][0][0]))
print(f"{len(counts)} distinct tokens in the training captions\n")
print("| min count | vocabulary size (with the 4 special tokens) | <unk> in val captions (%) |")
print("|---|---|---|")
for min_count in (1, 2, 3, 5, 10):
    vocab = Vocabulary.from_captions(data["train"]["captions"], min_count)
    unk = sum(t not in vocab.ids for t in val_tokens) / len(val_tokens)
    chosen = " (chosen)" if min_count == DEFAULT_CONFIG["min_count"] else ""
    print(f"| {min_count}{chosen} | {len(vocab)} | {100 * unk:.2f} |")

# caption lengths in tokens (without <bos> and <eos>)
print("\n| split | mean | median | 95% at most | max |\n|---|---|---|---|---|")
lengths = {}
for split in ("train", "validation"):
    lengths[split] = torch.tensor([len(tokenize(c)) for captions in data[split]["captions"]
                                   for c in captions])
    x = lengths[split].float()
    print(f"| {split} | {x.mean():.2f} | {x.median():.0f} | {x.quantile(0.95):.0f} | {x.max():.0f} |")

fig, ax = plt.subplots(figsize=(6, 3))
histogram = torch.bincount(lengths["train"])           # computed with torch, matplotlib only draws
ax.bar(range(len(histogram)), (100 * histogram / histogram.sum()).tolist(), width=0.9)
ax.set_xlabel("caption length (tokens, punctuation included)")
ax.set_ylabel("training captions (%)")
ax.set_xlim(0, 31)
fig.tight_layout()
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
    print("  ", " ".join(vocab.tokens[i] for i in row))
pads = total = 0
for _, captions in train_loader:            # one epoch: how much of a mini-batch is padding
    pads += (captions[:, 1:] == vocab.pad_id).sum().item()
    total += captions[:, 1:].numel()
print(f"{100 * pads / total:.1f}% of the target positions in the training mini-batches are <pad> "
      "(ignored by the loss)")
