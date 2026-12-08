# Things every training run of Parts 2 and 3 needs: seeding, the data with its normalization
# statistics, and the optimizer and learning-rate schedule chosen in a config dict.

import os

# needed for deterministic matrix products on a GPU (must be set before the GPU is first used)
if "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch

from data import channel_stats
from load_data import load_coco_dominant10
from train import set_seed

# the dataset is loaded only once, by the first call to get_data()
loaded_data = None


# Seed every random generator and make PyTorch deterministic, so a seed always gives the same run.
def make_deterministic(seed):
    set_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


# The dataset and the per-channel mean and std of the training images.
def get_data():
    global loaded_data
    if loaded_data is None:
        data = load_coco_dominant10()
        mean, std = channel_stats(data["train"]["images"])
        loaded_data = (data, mean, std)
    return loaded_data


# Build the optimizer named in config["optimizer"] ("sgd", "adam" or "adamw").
def make_optimizer(config, parameters):
    name = config["optimizer"]
    lr = config["lr"]
    weight_decay = config["weight_decay"]

    if name == "sgd":
        return torch.optim.SGD(parameters, lr=lr, momentum=config["momentum"],
                               weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")


# Build the learning-rate schedule named in config["schedule"] ("none", "cosine" or "step").
def make_scheduler(config, optimizer):
    name = config["schedule"]

    if name == "none":
        return None
    # cosine: the lr goes smoothly down to 0 over all the epochs
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    # step: the lr is multiplied by gamma every step_size epochs
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["step_size"],
                                               gamma=config["gamma"])
    raise ValueError(f"unknown schedule {name!r}")
