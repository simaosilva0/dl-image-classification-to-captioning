# Q3.3: MLP vs CNN encoder, and frozen vs jointly trained, over seeds 0, 1, 2, with the final
# captioner of Q3.2 (the winner of scripts/part3/q3_2_explore_*.py). The CNN runs are the three
# candidates of the last exploration step (frozen, fine-tuned, scratch); only the MLP runs are
# trained here, with the same decoder.
#     python scripts/part3/q3_3_analysis.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from metrics import class_mention_accuracy
from part3.explore import changed, final_model, load_choice, runs_of, settings, train_run
from results import mean_std

EXPERIMENT = "part3/q3_3_encoders"                 # where the new MLP runs are saved
MLP = {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}
CNN_PRE = "part2/q2_5_cnn_search/cnn_32-64-128-256"
MLP_PRE = "part2/q2_2_best/d3_w256_relu_p0.3"


# "mean ± std" of a list of numbers.
def mean_std_text(values):
    mean, std = mean_std(values)
    return f"{mean:.2f} ± {std:.2f}"


# The name of an encoder setup from its settings: "scratch", "pretrained_frozen" or "pretrained_finetuned".
def start_of(run_settings):
    if run_settings["pretrained"] is None:
        return "scratch"
    if run_settings["freeze_encoder"]:
        return "pretrained_frozen"
    return "pretrained_finetuned"


# the MLP runs: the final decoder with the Q2.2 MLP as encoder
final = final_model()
base = changed(final["settings"], {"encoder": MLP})
mlp_setups = {
    "scratch": {"pretrained": None, "freeze_encoder": False},
    "pretrained_frozen": {"pretrained": MLP_PRE, "freeze_encoder": True},
    "pretrained_finetuned": {"pretrained": MLP_PRE, "freeze_encoder": False},
}
# label -> (experiment, run name, Part 2 classifier or None)
rows = {}
for start in mlp_setups:
    run_name = f"mlp_{start}"
    train_run(EXPERIMENT, run_name, changed(base, mlp_setups[start]))
    pretrained = mlp_setups[start]["pretrained"]
    rows[run_name] = (EXPERIMENT, run_name, pretrained)

# the CNN runs: the candidates of the last exploration step
for name, experiment, run_name in load_choice("encoder")["candidates"]:
    run_settings = settings(runs_of(experiment, run_name)[0]["config"])
    start = start_of(run_settings)
    rows[f"cnn_{start}"] = (experiment, run_name, run_settings["pretrained"])

data, _, _ = get_data()
test_labels = data["test"]["labels"]

print("| encoder | trained params | total params | val BLEU-4 | test BLEU-4 | test perplexity "
      "| class mention (%) | encoder test acc (%) |")
print("|---|---|---|---|---|---|---|---|")
LABELS = ["mlp_scratch", "mlp_pretrained_frozen", "mlp_pretrained_finetuned",
          "cnn_scratch", "cnn_pretrained_frozen", "cnn_pretrained_finetuned"]
for label in LABELS:
    experiment, run_name, pretrained = rows[label]
    runs = runs_of(experiment, run_name)
    if len(runs) != 3:
        raise RuntimeError(f"{experiment}/{run_name}: found {len(runs)} seeds")

    # collect the numbers of each seed
    val_bleus = []
    test_bleus = []
    test_perplexities = []
    mentions = []
    for run in runs:
        val_bleus.append(run["metrics"]["best_val_bleu"])
        test_bleus.append(run["metrics"]["test_bleu"])
        test_perplexities.append(run["metrics"]["test_perplexity"])
        captions = []
        for caption in run["test_captions"]:
            captions.append(caption.split())
        mentions.append(100 * class_mention_accuracy(captions, test_labels))

    # the test accuracy of the Part 2 classifier the encoder started from
    accuracy = "n/a"
    if pretrained is not None:
        classifier_experiment, classifier_run = pretrained.rsplit("/", 1)
        accuracies = []
        for run in runs_of(classifier_experiment, classifier_run):
            accuracies.append(100 * run["metrics"]["test_acc"])
        accuracy = mean_std_text(accuracies)

    line = f"| {label} | {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {mean_std_text(val_bleus)} | {mean_std_text(test_bleus)} | {mean_std_text(test_perplexities)} "
    line += f"| {mean_std_text(mentions)} | {accuracy} |"
    print(line)
