"""Q2.4 (and Q2.5): probes of what a classifier assumes about images. Model-agnostic, so the
same functions are reused for the CNN.

    pixel_permutation(seed)            one fixed random order of the 64 x 64 pixel positions
    permute_data(data, permutation)    the dataset with that order applied to every image
    shift_images(images, k)            move images k pixels to the right (left edge = 0)
    shifted_accuracies(result, shifts) test accuracy of a saved model on shifted test images
    initial_model(result)              the same model with the random weights it STARTED from
    show_weight_images(...)            draw weight vectors of 3 * 64 * 64 numbers as images
"""

import matplotlib.pyplot as plt
import torch

from data import image_datasets
from experiment import get_data, make_deterministic
from metrics import accuracy
from part2.classify import load_trained_model
from part2.models import build_model
from results import REPO_ROOT

HEIGHT = WIDTH = 64


def pixel_permutation(seed):
    """A fixed random permutation of the 64 * 64 pixel POSITIONS (the 3 channels of a pixel
    move together), from its own random generator so it doesn't touch the training seeds."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(HEIGHT * WIDTH, generator=generator)


def permute_data(data, permutation):
    """A copy of the dataset dict in which every image (all splits) has its pixels reordered.
    The per-channel mean and std don't change: every channel keeps the same pixel values."""
    permuted = {}
    for split, d in data.items():
        images = d["images"]                                     # (N, 3, 64, 64)
        flat = images.flatten(start_dim=2)                       # (N, 3, 4096)
        permuted[split] = {**d, "images": flat[:, :, permutation].view_as(images)}
    return permuted


def shift_images(images, k, circular=False):
    """Shift (N, C, H, W) images k pixels to the right. The k columns that come in on the left
    are 0, which after normalization is the average colour of the training set. With
    circular=True they are the k columns that went out on the right (no content is lost, as in
    the cyclic shift S of Q1.1)."""
    if k == 0:
        return images
    if circular:
        return torch.roll(images, shifts=k, dims=-1)
    shifted = torch.zeros_like(images)
    shifted[..., k:] = images[..., :-k]
    return shifted


@torch.no_grad()
def shifted_accuracies(result, shifts, circular=False):
    """Test accuracy of the checkpoint of a saved result on the (normalized) test images
    shifted by each k in `shifts` (see shift_images). Returns a list, one accuracy per shift."""
    data, mean, std = get_data()
    model = load_trained_model(result)
    test = image_datasets(data, mean, std)["test"]
    images, labels = test.images, data["test"]["labels"]
    accuracies = []
    for k in shifts:
        predictions = torch.cat([model(batch).argmax(dim=1)
                                 for batch in shift_images(images, k, circular).split(256)])
        accuracies.append(accuracy(predictions, labels))
    return accuracies


def initial_model(result):
    """The model of a saved result with its INITIAL random weights. run_experiment builds the
    model right after make_deterministic(seed), so doing the same gives exactly the same start.
    trained weights - initial weights = what training changed (the random start is removed)."""
    make_deterministic(result["seed"])
    return build_model(result["config"]["model"]).eval()


def show_weight_images(weights, titles, filename, columns=8):
    """Draw each row of `weights` (n, 3 * 64 * 64) as a 64 x 64 colour image. Each image is
    rescaled to [0, 1] on its own (min -> black, max -> white), so only its pattern matters,
    not its overall size. Saves to figures/<filename> and returns the path."""
    n = len(weights)
    rows = (n + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(1.6 * columns, 1.8 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, w, title in zip(axes.flat, weights, titles):
        image = w.detach().view(3, HEIGHT, WIDTH)
        image = (image - image.min()) / (image.max() - image.min())
        ax.imshow(image.permute(1, 2, 0))                   # (3, H, W) -> (H, W, 3) for imshow
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    path = REPO_ROOT / "figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
