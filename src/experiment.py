"""Building blocks shared by every training run in Parts 2 and 3: seeding, the data with its
normalization statistics, and the optimizer and learning-rate schedule chosen in a config dict."""

import functools
import os

# Needed for deterministic matrix products on a GPU; must be set before the GPU is first used.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from data import channel_stats
from load_data import load_coco_dominant10
from train import set_seed


def make_deterministic(seed):
    """Seed all random number generators (the skeleton's set_seed) and make PyTorch use only
    deterministic algorithms, so the same seed on the same machine gives the same numbers."""
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


@functools.cache
def get_data():
    """The dataset and the per-channel (mean, std) of the TRAINING images, loaded once."""
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])
    return data, mean, std


def make_optimizer(config, parameters):
    """config["optimizer"] is "sgd", "adam" or "adamw"; also uses lr, momentum, weight_decay."""
    name = config["optimizer"]
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=config["lr"], momentum=config["momentum"],
                               weight_decay=config["weight_decay"])
    if name == "adam":
        return torch.optim.Adam(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=config["lr"], weight_decay=config["weight_decay"])
    raise ValueError(f"unknown optimizer {name!r}")


def make_scheduler(config, optimizer):
    """config["schedule"] is "none", "cosine" (lr goes smoothly down to 0 over config["epochs"])
    or "step" (lr is multiplied by config["gamma"] every config["step_size"] epochs).
    The skeleton's train() steps the scheduler once per epoch."""
    name = config["schedule"]
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["step_size"],
                                               gamma=config["gamma"])
    raise ValueError(f"unknown schedule {name!r}")
