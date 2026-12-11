# Q4.1: where the Transformer looks. For a few test images, the chosen Transformer (seed 0) writes its
# greedy caption; for each generated word we show the cross-attention of the last block over the
# 8 x 8 image regions (averaged over the heads), upsampled to the 64 x 64 image.
# Run scripts/part4/q4_1_transformer.py first. Then:
#     python scripts/part4/q4_1_attention.py

import json
import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from experiment import get_data
from load_data import CLASSES
from part3.caption import get_vocab, load_trained_captioner
from results import REPO_ROOT, RESULTS_DIR, load_results

EXPERIMENT = "part4/q4_1_transformer"
# the run chosen by q4_1_transformer.py
with open(RESULTS_DIR / "part4" / "q4_1_choice.json") as f:
    RUN = json.load(f)["run_name"]
CLASSES_SHOWN = ["airplane", "bus", "cat", "giraffe"]     # the first test image of each
WORDS_SHOWN = 6                                           # first generated words per image

result = None
for r in load_results(EXPERIMENT):
    if r["run_name"] == RUN and r["seed"] == 0:
        result = r
model = load_trained_captioner(result)
vocab = get_vocab(result["config"]["min_count"])
data, mean, std = get_data()
labels = data["test"]["labels"]


# Greedy caption of one image, with the cross-attention map (H, W) of every generated token.
@torch.no_grad()
def caption_with_attention(image):
    state = model.start(image.unsqueeze(0))
    token = torch.tensor([vocab.bos_id])
    words = []
    maps = []
    for _ in range(30):
        scores, state = model.step(token, state)
        token = scores.argmax(dim=1)
        word = vocab.tokens[token.item()]
        if word == "<eos>":
            break
        words.append(word)
        # the attention of the last position, the one that produced this word
        maps.append(model.cross_attention_maps()[0, -1])
    return words, maps


# drawn at its size in the report: the full text width, one tile = 0.88 inches, fonts about 7 pt
TILE = 0.88
rows = len(CLASSES_SHOWN)
columns = WORDS_SHOWN + 1
fig, axes = plt.subplots(rows, columns, figsize=(TILE * columns, (TILE + 0.15) * rows))
for row, name in enumerate(CLASSES_SHOWN):
    # the first test image of this class
    i = (labels == CLASSES.index(name)).nonzero()[0].item()
    pixels = data["test"]["images"][i].float() / 255                 # (3, 64, 64) in [0, 1]
    standardized = (pixels - mean.view(3, 1, 1)) / std.view(3, 1, 1)
    words, maps = caption_with_attention(standardized)
    print(f"test {i} ({name}): {' '.join(words)}")

    axes[row, 0].imshow(pixels.permute(1, 2, 0))
    axes[row, 0].set_title(f"test {i} ({name})", fontsize=7, pad=2)
    for col in range(1, WORDS_SHOWN + 1):
        ax = axes[row, col]
        if col - 1 < len(words):
            # 8 x 8 attention -> 64 x 64, drawn over the image
            attention = F.interpolate(maps[col - 1][None, None], size=(64, 64), mode="bilinear",
                                      align_corners=False)[0, 0]
            ax.imshow(pixels.permute(1, 2, 0))
            ax.imshow(attention, cmap="jet", alpha=0.5)
            ax.set_title(words[col - 1], fontsize=7.5, pad=2)
    for ax in axes[row]:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")
fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.96, wspace=0.04, hspace=0.2)
path = REPO_ROOT / "figures" / "part4" / "q4_1_attention.pdf"
path.parent.mkdir(parents=True, exist_ok=True)
# 300 dpi so the 64 x 64 images keep their pixels at this size
fig.savefig(path, dpi=300)
print(f"saved {path.relative_to(REPO_ROOT)}")
