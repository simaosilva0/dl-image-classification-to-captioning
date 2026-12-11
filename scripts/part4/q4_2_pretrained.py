# Q4.2: a pretrained image encoder. A ResNet-50 trained on ImageNet (torchvision), frozen, replaces our
# Q2.5 CNN under both of our decoders: the RNN of Q3.2 (h_0 from the pooled 2048 features) and the
# Transformer of Q4.1 (cross-attention to the 7 x 7 grid). Everything else is unchanged. Seeds 0, 1, 2.
# The table compares the four encoder/decoder pairs: BLEU-4 and perplexity, class mention accuracy
# (does the caption name the class of the image?), parameters, and training time.
# Run scripts/part4/q4_1_transformer.py first (it saves its chosen Transformer). Then:
#     python scripts/part4/q4_2_pretrained.py

import json
import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from load_data import CLASSES
from metrics import class_mention_accuracy
from part3.explore import changed, final_model, settings, train_run
from results import RESULTS_DIR, load_results, mean_std

EXPERIMENT = "part4/q4_2_pretrained"
RNN = ("part4/q4_1_transformer", "gru")       # our CNN + GRU (Q3.2), retrained by q4_1_transformer.py
# the Transformer chosen by q4_1_transformer.py
with open(RESULTS_DIR / "part4" / "q4_1_choice.json") as f:
    TRANSFORMER = ("part4/q4_1_transformer", json.load(f)["run_name"])

RESNET = {"encoder": {"name": "resnet50"}, "pretrained": None, "freeze_encoder": True}


# The results of a run name of an experiment, one per seed.
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# the RNN decoder of Q3.2 (its final model) on the ResNet; h_0 = LayerNorm(f) needs 256 features,
# so a linear layer maps the 2048 ResNet features to the 256 of the hidden state
resnet_rnn_settings = changed(final_model()["settings"], RESNET)
resnet_rnn_settings["init_hidden"] = "linear"
resnet_gru = train_run(EXPERIMENT, "resnet50_gru", resnet_rnn_settings)

# the Transformer decoder chosen in Q4.1 on the ResNet
transformer_settings = settings(runs_of(TRANSFORMER[0], TRANSFORMER[1])[0]["config"])
resnet_transformer = train_run(EXPERIMENT, "resnet50_transformer", changed(transformer_settings, RESNET))

data, _, _ = get_data()
labels = data["test"]["labels"]
rows = [
    ("our CNN (Q2.5) + GRU", runs_of(RNN[0], RNN[1])),
    ("our CNN (Q2.5) + Transformer", runs_of(TRANSFORMER[0], TRANSFORMER[1])),
    ("ResNet-50 (ImageNet) + GRU", resnet_gru),
    ("ResNet-50 (ImageNet) + Transformer", resnet_transformer),
]
print("\n| encoder + decoder | val BLEU-4 | test BLEU-4 | val perplexity | test perplexity "
      "| test class mention (%) | trained params | total params | s per epoch | training time (min) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, runs in rows:
    line = f"| {name} "
    for key in ["best_val_bleu", "test_bleu", "val_perplexity", "test_perplexity"]:
        values = []
        for run in runs:
            values.append(run["metrics"][key])
        mean, std = mean_std(values)
        line += f"| {mean:.2f} ± {std:.2f} "

    # how often the test captions name the class of the image
    mention = []
    for run in runs:
        captions = []
        for caption in run["test_captions"]:
            captions.append(caption.split())
        mention.append(100 * class_mention_accuracy(captions, labels))
    mean, std = mean_std(mention)
    line += f"| {mean:.1f} ± {std:.1f} "

    # time per epoch and total training time
    seconds = []
    minutes = []
    for run in runs:
        epoch_seconds = run["metrics"]["epoch_seconds"]
        seconds.append(sum(epoch_seconds) / len(epoch_seconds))
        minutes.append(sum(epoch_seconds) / 60)
    seconds_mean, _ = mean_std(seconds)
    minutes_mean, _ = mean_std(minutes)
    line += f"| {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {seconds_mean:.1f} | {minutes_mean:.1f} |"
    print(line)

# greedy captions of seed 0 for the 8 test images of the Q3.2 figure, our CNN vs the ResNet (GRU)
print("\n| test image | class | our CNN + GRU | ResNet-50 + GRU |\n|---|---|---|---|")
# the seed 0 run of each
for run in runs_of(RNN[0], RNN[1]):
    if run["seed"] == 0:
        ours = run
for run in resnet_gru:
    if run["seed"] == 0:
        theirs = run
for i in [9, 3, 1, 8, 2, 6, 0, 11]:
    print(f"| {i} | {CLASSES[labels[i]]} "
          f"| {ours['test_captions'][i]} | {theirs['test_captions'][i]} |")
