"""Q3.3: MLP vs CNN encoder, and frozen vs jointly trained, over seeds 0, 1, 2.

Q3.3(a): val/test BLEU-4, test perplexity, parameters. Q3.3(b): class mention accuracy on the
test captions, next to the encoder's classification accuracy (Part 2) and the BLEU-4.
Needs the Part 2 checkpoints (q2_2_best and q2_5_cnn_search) for the pretrained encoders.

    python scripts/part3/q3_3_analysis.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from metrics import class_mention_accuracy
from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_2_captioner"            # the CNN runs already exist there
CNN = {"name": "cnn", "channels": [32, 64, 128, 256]}
MLP = {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}
CNN_PRE = "part2/q2_5_cnn_search/cnn_32-64-128-256"
MLP_PRE = "part2/q2_2_best/d3_w256_relu_p0.3"

# run name -> (config changes, Part 2 experiment/run of the classifier or None)
RUNS = {
    "mlp_scratch":              ({"encoder": MLP}, None),
    "mlp_pretrained_frozen":    ({"encoder": MLP, "pretrained": MLP_PRE, "freeze_encoder": True}, MLP_PRE),
    "mlp_pretrained_finetuned": ({"encoder": MLP, "pretrained": MLP_PRE}, MLP_PRE),
    "cnn_scratch":              ({}, None),
    "cnn_pretrained_frozen":    ({"pretrained": CNN_PRE, "freeze_encoder": True}, CNN_PRE),
    "cnn_pretrained_finetuned": ({"pretrained": CNN_PRE}, CNN_PRE),
}


def runs_of(experiment, run_name):
    return [r for r in load_results(experiment) if r["run_name"] == run_name]


def fmt(values, digits=2):
    m, s = mean_std(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


data, _, _ = get_data()
test_labels = data["test"]["labels"]

print("| encoder | trained params | total params | val BLEU-4 | test BLEU-4 | test perplexity "
      "| class mention (%) | encoder test acc (%) |")
print("|---|---|---|---|---|---|---|---|")
for run_name, (changes, pre) in RUNS.items():
    done = {r["seed"] for r in runs_of(EXPERIMENT, run_name)}
    for seed in DEFAULT_SEEDS:
        if seed not in done:
            run_experiment({"experiment": EXPERIMENT, "run_name": run_name, **changes}, seed)
    rs = sorted(runs_of(EXPERIMENT, run_name), key=lambda r: r["seed"])
    m = [r["metrics"] for r in rs]
    mention = [100 * class_mention_accuracy([c.split() for c in r["test_captions"]], test_labels)
               for r in rs]
    if pre is None:
        acc = "n/a"
    else:
        experiment, name = pre.rsplit("/", 1)
        acc = fmt([100 * r["metrics"]["test_acc"] for r in runs_of(experiment, name)])
    print(f"| {run_name} | {rs[0]['num_params']:,} | {rs[0]['num_params_total']:,} "
          f"| {fmt([x['best_val_bleu'] for x in m])} | {fmt([x['test_bleu'] for x in m])} "
          f"| {fmt([x['test_perplexity'] for x in m])} | {fmt(mention)} | {acc} |")