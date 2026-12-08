# Train and evaluate one classification model (Part 2) with the skeleton's train().
# Usage: run_seeds(config) trains seeds 0, 1, 2 and prints mean ± std, e.g. with
#     {"experiment": "part2/q2_2_mlp_search", "run_name": "d2_w512", "model": {"name": "mlp", "depth": 2}}
# Keys left out of a config take their value from DEFAULT_CONFIG.

import torch
import torch.nn.functional as F

from data import image_loaders
from experiment import get_data, make_deterministic, make_optimizer, make_scheduler
from metrics import accuracy
from part2.models import build_model
from results import REPO_ROOT, checkpoint_path, mean_std, save_result
from train import count_parameters, get_device, train

DEFAULT_SEEDS = (0, 1, 2)

DEFAULT_CONFIG = {
    "experiment": None,       # required: folder in results/ and checkpoints/
    "run_name": None,         # required: one name per configuration
    "model": None,            # required: a spec for build_model
    "optimizer": "sgd",       # "sgd", "adam" or "adamw"
    "lr": 0.01,
    "momentum": 0.0,          # SGD only
    "weight_decay": 0.0,
    "schedule": "none",       # "none", "cosine" or "step"
    "step_size": 10,          # "step" only
    "gamma": 0.1,             # "step" only
    "epochs": 50,             # maximum number of epochs
    "patience": 10,           # stop after this many epochs without a better val accuracy (None = never)
    "batch_size": 64,
    "grad_clip": None,        # None = no gradient clipping
    "normalize": True,        # standardize pixels with the training set's mean and std
    "flip": False,            # randomly flip training images left-right
    "permute": None,          # Q2.4: a seed for one fixed random order of the pixel positions
}


# Fill in the missing keys of a config from DEFAULT_CONFIG (stops on an unknown or missing key).
def full_config(config):
    unknown = []
    for key in config:
        if key not in DEFAULT_CONFIG:
            unknown.append(key)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")

    full = dict(DEFAULT_CONFIG)
    for key in config:
        full[key] = config[key]

    for key in ["experiment", "run_name", "model"]:
        if full[key] is None:
            raise KeyError(f"the config needs {key!r}")
    return full


# The predicted class of every image in a loader, as a tensor on the CPU.
@torch.no_grad()
def predict(model, loader):
    model.eval()
    device = next(model.parameters()).device
    predictions = []
    for images, _ in loader:
        scores = model(images.to(device))
        predictions.append(scores.argmax(dim=1).cpu())
    return torch.cat(predictions)


# Train one model with one seed, test the epoch with the best val accuracy, and save everything.
def run_experiment(config, seed, verbose=True):
    config = full_config(config)
    data, mean, std = get_data()

    # Q2.4: the same pixel order for every image of every split
    if config["permute"] is not None:
        # imported here because inductive_biases imports this file
        from part2.inductive_biases import permute_data, pixel_permutation
        data = permute_data(data, pixel_permutation(config["permute"]))

    make_deterministic(seed)

    if config["normalize"]:
        loaders = image_loaders(data, config["batch_size"], mean, std, flip=config["flip"])
    else:
        loaders = image_loaders(data, config["batch_size"], flip=config["flip"])
    train_loader, val_loader, test_loader = loaders

    model = build_model(config["model"]).to(get_device())
    optimizer = make_optimizer(config, model.parameters())
    scheduler = make_scheduler(config, optimizer)

    # cross-entropy of one mini-batch, for train()
    def loss_fn(model, batch):
        images, labels = batch
        return F.cross_entropy(model(images), labels)

    # validation accuracy, for train() to pick the best epoch
    def val_score_fn(model):
        return accuracy(predict(model, val_loader), data["validation"]["labels"])

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=config["epochs"], scheduler=scheduler,
                    patience=config["patience"], grad_clip=config["grad_clip"], verbose=verbose)

    # train() has put back the weights of the best validation epoch: test those
    test_predictions = predict(model, test_loader)
    checkpoint = checkpoint_path(config["experiment"], config["run_name"], seed)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    best = history["best_epoch"]         # counts from 1
    result = {
        "experiment": config["experiment"],
        "run_name": config["run_name"],
        "seed": seed,
        "config": config,
        "metrics": {
            "train_loss": history["train_loss"],      # one value per epoch
            "val_acc": history["val_score"],          # one value per epoch
            "epoch_seconds": history["seconds"],      # one value per epoch
            "best_epoch": best,
            "best_val_acc": history["val_score"][best - 1],
            "test_acc": accuracy(test_predictions, data["test"]["labels"]),
        },
        "test_predictions": test_predictions.tolist(),   # for the confusion matrix
        "num_params": count_parameters(model),
        "device": str(get_device()),
        "torch_version": torch.__version__,
        "checkpoint": str(checkpoint.relative_to(REPO_ROOT)),
    }
    path = save_result(result)
    if verbose:
        print(f"saved {path.relative_to(REPO_ROOT)}")
    return result


# Run the experiment once per seed, then print the mean ± std of the val and test accuracy.
def run_seeds(config, seeds=DEFAULT_SEEDS, verbose=True):
    results = []
    for seed in seeds:
        print(f"=== {config['experiment']} / {config['run_name']} / seed {seed} ===")
        results.append(run_experiment(config, seed, verbose))

    val_accs = []
    test_accs = []
    for result in results:
        val_accs.append(100 * result["metrics"]["best_val_acc"])
        test_accs.append(100 * result["metrics"]["test_acc"])
    val_mean, val_std = mean_std(val_accs)
    test_mean, test_std = mean_std(test_accs)

    print(f"{config['run_name']}, seeds {list(seeds)}: val {val_mean:.2f} ± {val_std:.2f}%, "
          f"test {test_mean:.2f} ± {test_std:.2f}%")
    return results


# Rebuild the model of a saved result and load its trained weights.
def load_trained_model(result):
    model = build_model(result["config"]["model"])
    checkpoint = checkpoint_path(result["experiment"], result["run_name"], result["seed"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()
