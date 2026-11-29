"""Q2.1 data facts: the size of each split, the number of images per class, and the training
set's per-channel mean and std used for normalization.

    python scripts/part2/dataset_stats.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

import torch

from experiment import get_data
from load_data import CLASSES, SPLITS

data, mean, std = get_data()

for split in SPLITS:
    labels = data[split]["labels"]
    per_class = torch.bincount(labels, minlength=len(CLASSES))
    print(f"{split:>10}: {len(labels)} images, per class {per_class.tolist()}")
print("classes:", ", ".join(CLASSES))
print("train mean (R, G, B):", [round(m, 4) for m in mean.tolist()])
print("train std  (R, G, B):", [round(s, 4) for s in std.tolist()])
