# Q2.4 (and Q2.5): tests of what a classifier assumes about images, such as permuting the
# pixels, shifting the test images, and drawing first-layer weights as images.
# Nothing here depends on the model, so the same functions are used for the MLP and the CNN.

import matplotlib.pyplot as plt
import torch

from data import image_datasets
from experiment import get_data, make_deterministic
from metrics import accuracy
from part2.classify import load_trained_model
from part2.models import build_model
from results import REPO_ROOT

HEIGHT = 64
WIDTH = 64


# A fixed random order of the 64 * 64 pixel positions (the 3 channels of a pixel move together).
def pixel_permutation(seed):
    # its own random generator, so the training seeds are not touched
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(HEIGHT * WIDTH, generator=generator)


# A copy of the dataset where the pixels of every image (all splits) are put in that order.
def permute_data(data, permutation):
    permuted = {}
    for split in data:
        images = data[split]["images"]                  # (N, 3, 64, 64)
        flat = images.flatten(start_dim=2)              # (N, 3, 4096)
        permuted_images = flat[:, :, permutation].view_as(images)

        # same dict as before, only with the new images
        permuted[split] = dict(data[split])
        permuted[split]["images"] = permuted_images
    return permuted


# Shift (N, C, H, W) images k pixels to the right.
# The k new columns on the left are 0 (the average colour after normalization), or with
# circular=True the k columns that went out on the right (the cyclic shift of Q1.1).
def shift_images(images, k, circular=False):
    if k == 0:
        return images
    if circular:
        return torch.roll(images, shifts=k, dims=-1)
    shifted = torch.zeros_like(images)
    shifted[..., k:] = images[..., :-k]
    return shifted


# Test accuracy of a saved model on the test images shifted by each k in `shifts`.
@torch.no_grad()
def shifted_accuracies(result, shifts, circular=False):
    data, mean, std = get_data()
    model = load_trained_model(result)
    test = image_datasets(data, mean, std)["test"]
    images = test.images
    labels = data["test"]["labels"]

    accuracies = []
    for k in shifts:
        shifted = shift_images(images, k, circular)

        # predict in batches of 256 images
        predictions = []
        for batch in shifted.split(256):
            predictions.append(model(batch).argmax(dim=1))
        predictions = torch.cat(predictions)

        accuracies.append(accuracy(predictions, labels))
    return accuracies


# The model of a saved result with the random weights it started from, before training.
def initial_model(result):
    # run_experiment builds the model right after make_deterministic(seed), so this gives the same start
    make_deterministic(result["seed"])
    model = build_model(result["config"]["model"])
    return model.eval()


# Draw each row of `weights` (n, 3 * 64 * 64) as a 64 x 64 colour image and save the figure.
# Each image is `tile` inches wide, its size in the report, and `titles` can be None (no titles).
def show_weight_images(weights, titles, filename, columns=8, tile=0.44):
    n = len(weights)
    rows = (n + columns - 1) // columns
    title_height = 0
    if titles is not None:
        title_height = 0.13
    fig, axes = plt.subplots(rows, columns, figsize=(tile * columns, (tile + title_height) * rows), squeeze=False)
    axes = axes.flatten()
    for ax in axes:
        ax.axis("off")

    for i in range(n):
        image = weights[i].detach().view(3, HEIGHT, WIDTH)
        # rescale each image to [0, 1] on its own, so only its pattern matters
        image = (image - image.min()) / (image.max() - image.min())
        # imshow wants (H, W, 3)
        axes[i].imshow(image.permute(1, 2, 0))
        if titles is not None:
            axes[i].set_title(titles[i], fontsize=6.5, pad=1.5)

    # almost no margins: the figure is placed at its real size in the report
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.06, hspace=0.06)
    if titles is not None:
        fig.subplots_adjust(top=1 - 0.1 / rows, hspace=0.25)
    path = REPO_ROOT / "figures" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    # 300 dpi: at the default 100 dpi the 64 x 64 images would be stored with fewer pixels than they have
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path
