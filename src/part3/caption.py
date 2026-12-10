# Q3.2: train and evaluate one captioner with the skeleton's train(), like part2/classify.py does
# for the classifiers. Usage: run_seeds({"experiment": "part3/example", "run_name": "gru"})
# trains seeds 0, 1, 2. Keys left out of a config take their value from DEFAULT_CONFIG.

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import ImageDataset, caption_loaders
from experiment import get_data, make_deterministic, make_optimizer, make_scheduler
from metrics import bleu4
from part2.models import build_model
from part3.models import Captioner
from part4.models import PretrainedResNet, TransformerCaptioner
from part3.vocab import Vocabulary, tokenize
from results import REPO_ROOT, checkpoint_path, mean_std, save_result
from train import count_parameters, get_device, train

DEFAULT_SEEDS = (0, 1, 2)
# a generated caption stops here if <eos> has not come (99% of the training captions have at most 20 tokens)
MAX_LENGTH = 30

DEFAULT_CONFIG = {
    "experiment": None,       # required
    "run_name": None,         # required
    "min_count": 5,           # Q3.1: tokens seen fewer times in the training captions -> <unk>
    "encoder": {"name": "cnn", "channels": [32, 64, 128, 256]},   # Q2.5's CNN (a build_model spec)
    "pretrained": None,       # e.g. "part2/q2_5_cnn_search/cnn_32-64-128-256": the encoder starts
                              # from that classifier's checkpoint with the same seed (Q3.3)
    "freeze_encoder": False,  # Q3.3: keep the encoder fixed
    "feature_norm": "layernorm",  # "layernorm": f goes through a LayerNorm before h_0, or "none"
    "init_hidden": "linear",  # h_0 = W X + b (X = f after feature_norm), or "none": h_0 = X
    "init_activation": "none",  # the function around h_0: "none", "tanh" or "relu"
    "image_every_step": False,  # the image also enters every GRU step, next to the word embedding
    "rnn": "gru",             # the decoder: "gru" or "lstm"
    "decoder": "rnn",         # Q4.1: "rnn" (the GRU/LSTM above) or "transformer"
    "num_layers": 3,          # transformer only: decoder blocks
    "num_heads": 4,           # transformer only: attention heads
    "ff_dim": 1024,           # transformer only: hidden size of the feed-forward layer
    "embed_dim": 256,
    "hidden_dim": 256,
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

# the vocabularies built so far, by min_count (each one is built only once)
vocab_cache = {}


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

    for key in ["experiment", "run_name"]:
        if full[key] is None:
            raise KeyError(f"the config needs {key!r}")
    return full


# The vocabulary of the training captions (Q3.1).
def get_vocab(min_count):
    if min_count not in vocab_cache:
        data, _, _ = get_data()
        vocab_cache[min_count] = Vocabulary.from_captions(data["train"]["captions"], min_count)
    return vocab_cache[min_count]


# The 5 reference captions of every image of a split, tokenized with our tokenizer.
def references(split):
    data, _, _ = get_data()
    all_refs = []
    for captions in data[split]["captions"]:
        refs = []
        for caption in captions:
            refs.append(tokenize(caption))
        all_refs.append(refs)
    return all_refs


# A loader with one item per image, in dataset order (not shuffled): the images to caption.
def image_loader(split, batch_size):
    data, mean, std = get_data()
    dataset = ImageDataset(data[split]["images"], data[split]["labels"], mean, std)
    return DataLoader(dataset, batch_size=batch_size)


# The captioner of a config. With a pretrained encoder and a seed, it starts from that Part 2 checkpoint.
def build_captioner(config, vocab_size, seed=None):
    # keys added in Part 4 take their default value in older results
    full = dict(DEFAULT_CONFIG)
    full.update(config)
    # every run saved before feature_norm existed used the LayerNorm
    if "feature_norm" not in config:
        full["feature_norm"] = "layernorm"
    config = full
    if config["encoder"]["name"] in ("resnet18", "resnet50"):
        # Q4.2: a torchvision ResNet pretrained on ImageNet (its weights, not ours)
        _, mean, std = get_data()
        encoder = PretrainedResNet(config["encoder"]["name"], mean, std)
    else:
        encoder = build_model(config["encoder"])
    if config["pretrained"] is not None and seed is not None:
        experiment, run_name = config["pretrained"].rsplit("/", 1)
        path = checkpoint_path(experiment, run_name, seed)
        encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if config["decoder"] == "transformer":
        # Q4.1: embed_dim is the model size d_model; hidden_dim is not used
        return TransformerCaptioner(encoder, vocab_size, config["embed_dim"], config["num_layers"],
                                    config["num_heads"], config["ff_dim"], config["dropout"],
                                    config["freeze_encoder"])
    return Captioner(encoder, vocab_size, config["embed_dim"], config["hidden_dim"],
                     config["dropout"], config["freeze_encoder"],
                     config["init_hidden"], config["init_activation"], config["image_every_step"],
                     config["rnn"], config["feature_norm"])


# Token-level cross-entropy with teacher forcing (the <pad> targets are ignored).
# Each row of `captions` is <bos> w1 ... wL <eos> <pad> ... <pad>: the GRU reads every position
# but the last and must predict the token that follows.
def caption_loss(model, images, captions, pad_id, reduction="mean"):
    inputs = captions[:, :-1]     # <bos> w1 ... wL  <eos> <pad> ...
    targets = captions[:, 1:]     # w1  w2 ... <eos> <pad> <pad> ...
    logits = model(images, inputs)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=pad_id,
                           reduction=reduction)


# Cross-entropy per real token over a whole caption loader (its exp is the perplexity).
@torch.no_grad()
def mean_token_loss(model, loader, pad_id):
    model.eval()
    device = next(model.parameters()).device
    total = 0.0
    count = 0
    for images, captions in loader:
        images = images.to(device)
        captions = captions.to(device)
        total += caption_loss(model, images, captions, pad_id, reduction="sum").item()
        count += (captions[:, 1:] != pad_id).sum().item()
    return total / count


# Greedy decoding of a batch of images: always feed back the most probable token. Returns lists of tokens.
@torch.no_grad()
def greedy_decode(model, images, vocab, max_length=MAX_LENGTH):
    h = model.start(images)
    image = model.step_image(images)       # None unless the image enters every step
    tokens = torch.full((len(images),), vocab.bos_id, device=images.device)
    finished = torch.zeros(len(images), dtype=torch.bool, device=images.device)
    generated = []
    for step in range(max_length):
        scores, h = model.step(tokens, h, image)
        tokens = scores.argmax(dim=1)
        generated.append(tokens)
        # stop when every caption has produced <eos>
        finished = finished | (tokens == vocab.eos_id)
        if finished.all():
            break

    # (B, steps) -> one list of tokens per image
    generated = torch.stack(generated, dim=1).tolist()
    captions = []
    for row in generated:
        captions.append(vocab.decode(row))
    return captions


# One greedy caption (a list of tokens) for every image of an image loader, in order.
@torch.no_grad()
def generate(model, loader, vocab):
    model.eval()
    device = next(model.parameters()).device
    captions = []
    for images, _ in loader:
        batch_captions = greedy_decode(model, images.to(device), vocab)
        for caption in batch_captions:
            captions.append(caption)
    return captions


# Train one captioner with one seed, keep the epoch with the best val BLEU-4, test it and save everything.
def run_experiment(config, seed, verbose=True):
    config = full_config(config)
    data, mean, std = get_data()
    vocab = get_vocab(config["min_count"])
    make_deterministic(seed)

    train_loader, val_loader, test_loader = caption_loaders(
        data, vocab.encode, vocab.pad_id, config["batch_size"], mean, std)
    val_images = image_loader("validation", config["batch_size"])
    val_references = references("validation")

    model = build_captioner(config, len(vocab), seed).to(get_device())
    # only the parameters that are trained (not a frozen encoder)
    trained_parameters = []
    for p in model.parameters():
        if p.requires_grad:
            trained_parameters.append(p)
    optimizer = make_optimizer(config, trained_parameters)

    # loss of one mini-batch, for train()
    def loss_fn(model, batch):
        images, captions = batch
        return caption_loss(model, images, captions, vocab.pad_id)

    # one value per epoch, for the curves
    val_loss = []
    val_bleu = []

    # val loss and BLEU-4 after each epoch; train() keeps the epoch with the best BLEU-4
    def val_score_fn(model):
        val_loss.append(mean_token_loss(model, val_loader, vocab.pad_id))
        val_bleu.append(bleu4(generate(model, val_images, vocab), val_references))
        return val_bleu[-1]

    history = train(model, optimizer, loss_fn, train_loader, val_score_fn,
                    epochs=config["epochs"], scheduler=make_scheduler(config, optimizer),
                    patience=config["patience"], grad_clip=config["grad_clip"], verbose=verbose)

    # train() has put back the weights of the best validation epoch: test those
    val_captions = generate(model, val_images, vocab)
    test_captions = generate(model, image_loader("test", config["batch_size"]), vocab)
    checkpoint = checkpoint_path(config["experiment"], config["run_name"], seed)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)

    # the captions are saved as strings (.split() gives the tokens back)
    val_strings = []
    for caption in val_captions:
        val_strings.append(" ".join(caption))
    test_strings = []
    for caption in test_captions:
        test_strings.append(" ".join(caption))

    num_params_total = 0
    for p in model.parameters():
        num_params_total += p.numel()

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
        "val_captions": val_strings,
        "test_captions": test_strings,
        "vocab_size": len(vocab),
        "num_params": count_parameters(model),    # the trained ones
        "num_params_total": num_params_total,
        "device": str(get_device()),
        "torch_version": torch.__version__,
        "checkpoint": str(checkpoint.relative_to(REPO_ROOT)),
    }
    path = save_result(result)
    if verbose:
        print(f"saved {path.relative_to(REPO_ROOT)}")
    return result


# Run the experiment once per seed, then print the mean ± std of the val and test BLEU-4.
def run_seeds(config, seeds=DEFAULT_SEEDS, verbose=True):
    results = []
    for seed in seeds:
        print(f"=== {config['experiment']} / {config['run_name']} / seed {seed} ===")
        results.append(run_experiment(config, seed, verbose))

    val_bleus = []
    test_bleus = []
    for result in results:
        val_bleus.append(result["metrics"]["best_val_bleu"])
        test_bleus.append(result["metrics"]["test_bleu"])
    val_mean, val_std = mean_std(val_bleus)
    test_mean, test_std = mean_std(test_bleus)

    print(f"{config['run_name']}, seeds {list(seeds)}: val BLEU-4 {val_mean:.2f} ± {val_std:.2f}, "
          f"test BLEU-4 {test_mean:.2f} ± {test_std:.2f}")
    return results


# Rebuild the captioner of a saved result and load its trained weights (Q3.3, Q3.4).
def load_trained_captioner(result):
    model = build_captioner(result["config"], result["vocab_size"])
    checkpoint = checkpoint_path(result["experiment"], result["run_name"], result["seed"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()
