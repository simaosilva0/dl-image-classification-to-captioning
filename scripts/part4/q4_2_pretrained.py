# Q4.2: a pretrained image encoder. A ResNet-50 trained on ImageNet (torchvision), frozen, replaces our
# Q2.5 CNN under both of our decoders: the GRU of Q3.2 (h_0 from the pooled 2048 features) and the
# Transformer of Q4.1 (cross-attention to the 7 x 7 grid). Everything else is unchanged. Seeds 0, 1, 2.
# The table compares the four encoder/decoder pairs: BLEU-4 and perplexity, class mention accuracy
# (does the caption name the class of the image?), parameters, and training time.
# Run scripts/part4/q4_1_transformer.py first (its chosen run is TRANSFORMER below). Then:
#     python scripts/part4/q4_2_pretrained.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from load_data import CLASSES
from metrics import class_mention_accuracy
from part3.caption import DEFAULT_SEEDS, run_experiment
from part3.explore import changed, final_model, train_run
from results import load_results, mean_std

EXPERIMENT = "part4/q4_2_pretrained"
RNN = ("part4/q4_1_transformer", "gru")       # our CNN + GRU (Q3.2), retrained by q4_1_transformer.py
TRANSFORMER = ("part4/q4_1_transformer", sys.argv[1] if len(sys.argv) > 1 else "L3_p0.1")

RESNET = {"encoder": {"name": "resnet50"}, "pretrained": None, "freeze_encoder": True}


# The results of a run name of an experiment, one per seed.
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# Train the seeds of a run that have no results yet, and return its results.
def train(run_name, changes):
    for seed in DEFAULT_SEEDS:
        done = False
        for result in runs_of(EXPERIMENT, run_name):
            if result["seed"] == seed:
                done = True
        if not done:
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            for key in changes:
                config[key] = changes[key]
            run_experiment(config, seed)
    return runs_of(EXPERIMENT, run_name)


# the GRU decoder of Q3.2 (its final model) on the ResNet
resnet_gru = train_run(EXPERIMENT, "resnet50_gru", changed(final_model()["settings"], RESNET))

# the Transformer decoder chosen in Q4.1 on the ResNet
transformer_config = runs_of(*TRANSFORMER)[0]["config"]
changes = dict(RESNET)
for key in ["decoder", "embed_dim", "num_layers", "num_heads", "ff_dim", "dropout"]:
    changes[key] = transformer_config[key]
resnet_transformer = train("resnet50_transformer", changes)

data, _, _ = get_data()
labels = data["test"]["labels"]
rows = [
    ("our CNN (Q2.5) + GRU", runs_of(*RNN)),
    ("our CNN (Q2.5) + Transformer", runs_of(*TRANSFORMER)),
    ("ResNet-50 (ImageNet) + GRU", resnet_gru),
    ("ResNet-50 (ImageNet) + Transformer", resnet_transformer),
]
print("\n| encoder + decoder | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity "
      "| test class mention (%) | trained params | total params | s per epoch | training time (min) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, runs in rows:
    line = f"| {name} "
    for key in ["best_val_bleu", "test_bleu", "val_perplexity", "test_perplexity"]:
        m, s = mean_std([r["metrics"][key] for r in runs])
        line += f"| {m:.2f} ± {s:.2f} "
    mention = []
    for r in runs:
        captions = [caption.split() for caption in r["test_captions"]]
        mention.append(100 * class_mention_accuracy(captions, labels))
    m, s = mean_std(mention)
    line += f"| {m:.1f} ± {s:.1f} "
    seconds = [sum(r["metrics"]["epoch_seconds"]) / len(r["metrics"]["epoch_seconds"]) for r in runs]
    minutes = [sum(r["metrics"]["epoch_seconds"]) / 60 for r in runs]
    line += f"| {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {mean_std(seconds)[0]:.1f} | {mean_std(minutes)[0]:.1f} |"
    print(line)

# greedy captions of seed 0 for the 8 test images of the Q3.2 figure, our CNN vs the ResNet (GRU)
print("\n| test image | class | our CNN + GRU | ResNet-50 + GRU |\n|---|---|---|---|")
ours = [r for r in runs_of(*RNN) if r["seed"] == 0][0]
theirs = [r for r in resnet_gru if r["seed"] == 0][0]
for i in [9, 3, 1, 8, 2, 6, 0, 11]:
    print(f"| {i} | {CLASSES[labels[i]]} "
          f"| {ours['test_captions'][i]} | {theirs['test_captions'][i]} |")
