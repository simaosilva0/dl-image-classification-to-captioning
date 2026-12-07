"""Q3.2: train and evaluate one captioner with the skeleton's train(), as part2/classify.py does for
the classifiers.

    from part3.caption import run_seeds
    run_seeds({"experiment": "part3/q3_2_captioner", "run_name": "cnn_gru"})   # seeds 0, 1, 2

Keys left out of a config take their value from DEFAULT_CONFIG.
"""

import functools
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import ImageDataset, caption_loaders
from experiment import get_data, make_deterministic, make_optimizer, make_scheduler
from metrics import bleu4
from part2.models import build_model
from part3.models import Captioner
from part3.vocab import Vocabulary, tokenize
from results import REPO_ROOT, checkpoint_path, mean_std, save_result
from train import count_parameters, get_device, train

DEFAULT_SEEDS = (0, 1, 2)
MAX_LENGTH = 30     # a generated caption stops here if <eos> has not come (99% of the training
                    # captions have at most 20 tokens)

DEFAULT_CONFIG = {
    "experiment": None,       # required
    "run_name": None,         # required
    "min_count": 5,           # Q3.1: tokens seen fewer times in the training captions -> <unk>
    "encoder": {"name": "cnn", "channels": [32, 64, 128, 256]},   # Q2.5's CNN (a build_model spec)
    "pretrained": None,       # e.g. "part2/q2_5_cnn_search/cnn_32-64-128-256": the encoder starts
                              # from that classifier's checkpoint with the same seed (Q3.3)
    "freeze_encoder": False,  # Q3.3: keep the encoder fixed
    "embed_dim": 256,
    "hidden_dim": 512,
    "dropout": 0.3,
    # the training protocol of Part 2 (Q2.2), plus gradient clipping for the RNN
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.0,          # SGD only
    "weight_decay": 0.0,
    "schedule": "cosine",
    "step_size": 10,          # "step" schedule only
    "gamma": 0.1,             # "step" schedule only
    "epochs": 50,
    "patience": 10,           # stop after this many epochs without a better val BLEU-4
    "batch_size": 64,
    "grad_clip": 5.0,
}


def full_config(config):
    """Fill in the missing keys from DEFAULT_CONFIG. Stops on a misspelled or missing key."""
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"unknown config keys: {sorted(unknown)}")
    config = {**DEFAULT_CONFIG, **config}
    for key in ("experiment", "run_name"):
        if config[key] is None:
            raise KeyError(f"the config needs {key!r}")
    return config


@functools.cache
def get_vocab(min_count):
    """The vocabulary of the training captions (Q3.1), built once."""
    data, _, _ = get_data()
    return Vocabulary.from_captions(data["train"]["captions"], min_count)


def references(split):
    """The 5 reference captions of every image of a split, tokenized with our tokenizer."""
    data, _, _ = get_data()
    return [[tokenize(caption) for caption in captions] for captions in data[split]["captions"]]


def image_loader(split, batch_size):
    """One item per image, in dataset order (not shuffled): the images to caption."""
    data, mean, std = get_data()
    return DataLoader(ImageDataset(data[split]["images"], data[split]["labels"], mean, std),
                      batch_size=batch_size)


def build_captioner(config, vocab_size, seed=None):
    """The captioner of a config. With config["pretrained"] and a seed, the encoder starts from
    the weights that Part 2 saved for that classifier and seed."""
    encoder = build_model(config["encoder"])
    if config["pretrained"] is not None and seed is not None:
        experiment, run_name = config["pretrained"].rsplit("/", 1)
        encoder.load_state_dict(torch.load(checkpoint_path(experiment, run_name, seed),
                                           map_location="cpu", weights_only=True))
    return Captioner(encoder, vocab_size, config["embed_dim"], config["hidden_dim"],
                     config["dropout"], config["freeze_encoder"])


def caption_loss(model, images, captions, pad_id, reduction="mean"):
    """Token-level cross-entropy with teacher forcing. Each row of `captions` is
    <bos> w1 ... wL <eos> <pad> ... <pad>: the GRU reads every position but the last and must
    predict the token that follows. Targets equal to <pad> are left out (ignore_index), so the
    padding never counts in the loss or in its gradient."""
    logits = model(images, captions[:, :-1])     # reads:   <bos> w1 ... wL  <eos> <pad> ...
    targets = captions[:, 1:]                    # predicts: w1  w2 ... <eos> <pad> <pad> ...
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad_id,
                           reduction=reduction)


@torch.no_grad()
def mean_token_loss(model, loader, pad_id):
    """Cross-entropy per real token over a whole caption loader (exp of it: the perplexity)."""
    model.eval()
    device = next(model.parameters()).device
    total, count = 0.0, 0
    for images, captions in loader:
        images, captions = images.to(device), captions.to(device)
        total += caption_loss(model, images, captions, pad_id, reduction="sum").item()
        count += (captions[:, 1:] != pad_id).sum().item()
    return total / count


@torch.no_grad()
def greedy_decode(model, images, vocab, max_length=MAX_LENGTH):
    """Greedy decoding: start from <bos> and feed back the most probable token at every step,
    until every caption has produced <eos> (or max_length tokens). Returns B lists of tokens."""
    h = model.start(images)
    tokens = torch.full((len(images),), vocab.bos_id, device=images.device)
    finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
    generated = []
    for _ in range(max_length):
        scores, h = model.step(tokens, h)
        tokens = scores.argmax(dim=1)
        generated.append(tokens)
        finished |= tokens == vocab.eos_id
        if finished.all():
            break
    return [vocab.decode(row) for row in torch.stack(generated, dim=1).tolist()]


@torch.no_grad()
def generate(model, loader, vocab):
    """One greedy caption (a list of tokens) for every image of an image loader, in order."""
    model.eval()
    device = next(model.parameters()).device
    return [caption for images, _ in loader
            for caption in greedy_decode(model, images.to(device), vocab)]


def run_experiment(config, seed, verbose=True):
    """Train one captioner with one seed, keep the epoch with the best val BLEU-4, test it, save
    it all. Returns the result dict that is also saved as JSON."""
    config = full_config(config)
    data, mean, std = get_data()
    vocab = get_vocab(config["min_count"])
    make_deterministic(seed)

    train_loader, val_loader, test_loader = caption_loaders(
        data, vocab.encode, vocab.pad_id, config["batch_size"], mean, std)
    val_images = image_loader("validation", config["batch_size"])
    val_references = references("validation")

    model = build_captioner(config, len(vocab), seed).to(get_device())
    optimizer = make_optimizer(config, [p for p in model.parameters() if p.requires_grad])

    def loss_fn(model, batch):
        images, captions = batch
        return caption_loss(model, images, captions, vocab.pad_id)

    val_loss, val_bleu = [], []                  # one value per epoch, for the curves
    def val_score_fn(model):
        val_loss.append(mean_token_loss(model, val_loader, vocab.pad_id))
        val_bleu.append(bleu4(generate(model, val_images, vocab), val_references))
        return val_bleu[-1]                      # the epoch with the best val BLEU-4 is kept

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=config["epochs"], scheduler=make_scheduler(config, optimizer),
                    patience=config["patience"], grad_clip=config["grad_clip"], verbose=verbose)

    # train() has put back the weights of the best validation epoch: test those
    val_captions = generate(model, val_images, vocab)
    test_captions = generate(model, image_loader("test", config["batch_size"]), vocab)
    checkpoint = checkpoint_path(config["experiment"], config["run_name"], seed)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    best = history["best_epoch"]                 # counts from 1
    result = {
        "experiment": config["experiment"],
        "run_name": config["run_name"],
        "seed": seed,
        "config": config,
        "metrics": {
            "train_loss": history["train_loss"],  # per epoch: mean over the mini-batches
            "val_loss": val_loss,                 # per epoch: mean over the val tokens
            "val_bleu": val_bleu,                 # per epoch
            "epoch_seconds": history["seconds"],
            "best_epoch": best,
            "best_val_bleu": val_bleu[best - 1],
            "val_perplexity": math.exp(val_loss[best - 1]),
            "test_bleu": bleu4(test_captions, references("test")),
            "test_perplexity": math.exp(mean_token_loss(model, test_loader, vocab.pad_id)),
        },
        "val_captions": [" ".join(caption) for caption in val_captions],     # .split() gives the tokens back
        "test_captions": [" ".join(caption) for caption in test_captions],
        "vocab_size": len(vocab),
        "num_params": count_parameters(model),                     # the trained ones
        "num_params_total": sum(p.numel() for p in model.parameters()),
        "device": str(get_device()),
        "torch_version": torch.__version__,
        "checkpoint": str(checkpoint.relative_to(REPO_ROOT)),
    }
    path = save_result(result)
    if verbose:
        print(f"saved {path.relative_to(REPO_ROOT)}")
    return result


def run_seeds(config, seeds=DEFAULT_SEEDS, verbose=True):
    """run_experiment once per seed, then print the mean ± std of the val and test BLEU-4."""
    results = []
    for seed in seeds:
        print(f"=== {config['experiment']} / {config['run_name']} / seed {seed} ===")
        results.append(run_experiment(config, seed, verbose))
    val_mean, val_std = mean_std([r["metrics"]["best_val_bleu"] for r in results])
    test_mean, test_std = mean_std([r["metrics"]["test_bleu"] for r in results])
    print(f"{config['run_name']}, seeds {list(seeds)}: val BLEU-4 {val_mean:.2f} ± {val_std:.2f}, "
          f"test BLEU-4 {test_mean:.2f} ± {test_std:.2f}")
    return results


def load_trained_captioner(result):
    """Rebuild the captioner of a saved result and load its checkpoint (Q3.3, Q3.4)."""
    model = build_captioner(result["config"], result["vocab_size"])
    checkpoint = checkpoint_path(result["experiment"], result["run_name"], result["seed"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()
