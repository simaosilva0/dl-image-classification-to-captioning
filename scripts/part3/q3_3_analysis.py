# Q3.3: MLP vs CNN encoder, and frozen vs jointly trained, over seeds 0, 1, 2.
# (a) val/test BLEU-4, test perplexity, parameters. (b) class mention accuracy of the test captions,
# next to the encoder's classification accuracy (Part 2). Trains only the runs that are missing.
#     python scripts/part3/q3_3_analysis.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from metrics import class_mention_accuracy
from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_captioner"            # the CNN runs already exist there
CNN = {"name": "cnn", "channels": [32, 64, 128, 256]}
MLP = {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}

# the Part 2 classifiers the pretrained encoders start from (experiment/run name)
CNN_PRE = "part2/q2_5_cnn_search/cnn_32-64-128-256"
MLP_PRE = "part2/q2_2_best/d3_w256_relu_p0.3"

# run name -> (config changes, the Part 2 classifier it starts from or None)
RUNS = {
    "mlp_scratch":              ({"encoder": MLP}, None),
    "mlp_pretrained_frozen":    ({"encoder": MLP, "pretrained": MLP_PRE, "freeze_encoder": True}, MLP_PRE),
    "mlp_pretrained_finetuned": ({"encoder": MLP, "pretrained": MLP_PRE}, MLP_PRE),
    "cnn_scratch":              ({}, None),
    "cnn_pretrained_frozen":    ({"pretrained": CNN_PRE, "freeze_encoder": True}, CNN_PRE),
    "cnn_pretrained_finetuned": ({"pretrained": CNN_PRE}, CNN_PRE),
}


# The results of one run name of an experiment, one per seed (sorted by seed).
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# "mean ± std" of a list of numbers.
def mean_std_text(values):
    mean, std = mean_std(values)
    return f"{mean:.2f} ± {std:.2f}"


data, _, _ = get_data()
test_labels = data["test"]["labels"]

print("| encoder | trained params | total params | val BLEU-4 | test BLEU-4 | test perplexity "
      "| class mention (%) | encoder test acc (%) |")
print("|---|---|---|---|---|---|---|---|")

for run_name in RUNS:
    changes, pretrained = RUNS[run_name]

    # train the seeds that are missing
    done = []
    for result in runs_of(EXPERIMENT, run_name):
        done.append(result["seed"])
    for seed in DEFAULT_SEEDS:
        if seed not in done:
            config = {"experiment": EXPERIMENT, "run_name": run_name}
            for key in changes:
                config[key] = changes[key]
            run_experiment(config, seed)

    # the numbers of each seed
    runs = runs_of(EXPERIMENT, run_name)
    val_bleus = []
    test_bleus = []
    test_perplexities = []
    mentions = []
    for run in runs:
        val_bleus.append(run["metrics"]["best_val_bleu"])
        test_bleus.append(run["metrics"]["test_bleu"])
        test_perplexities.append(run["metrics"]["test_perplexity"])
        # the saved captions are strings, the metric wants lists of tokens
        captions = []
        for caption in run["test_captions"]:
            captions.append(caption.split())
        mentions.append(100 * class_mention_accuracy(captions, test_labels))

    # test accuracy of the Part 2 classifier the encoder starts from
    if pretrained is None:
        encoder_acc = "n/a"
    else:
        experiment, name = pretrained.rsplit("/", 1)
        accs = []
        for run in runs_of(experiment, name):
            accs.append(100 * run["metrics"]["test_acc"])
        encoder_acc = mean_std_text(accs)

    line = f"| {run_name} | {runs[0]['num_params']:,} | {runs[0]['num_params_total']:,} "
    line += f"| {mean_std_text(val_bleus)} | {mean_std_text(test_bleus)} "
    line += f"| {mean_std_text(test_perplexities)} | {mean_std_text(mentions)} | {encoder_acc} |"
    print(line)
