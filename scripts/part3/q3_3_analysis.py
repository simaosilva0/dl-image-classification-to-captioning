"""Q3.3: MLP vs CNN encoder, and frozen vs jointly trained, over seeds 0, 1, 2, with the final
captioner design of Q3.2 (the defaults of part3/caption.py). The CNN runs are the ones already
trained in Q3.2; only the MLP runs are trained here.

    python scripts/part3/q3_3_analysis.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from metrics import class_mention_accuracy
from part3.caption import DEFAULT_SEEDS, run_experiment
from results import load_results, mean_std

EXPERIMENT = "part3/q3_3_encoders"                 # where the new MLP runs are saved
H0 = "part3/q3_2_explore_h0"
ENC = "part3/q3_2_explore_encoder"
MLP = {"name": "mlp", "depth": 3, "width": 256, "activation": "relu", "dropout": 0.3}
CNN_PRE = "part2/q2_5_cnn_search/cnn_32-64-128-256"
MLP_PRE = "part2/q2_2_best/d3_w256_relu_p0.3"

# label -> (experiment, run name, config changes (None = already trained), Part 2 classifier)
RUNS = {
    "mlp_scratch":              (EXPERIMENT, "mlp_scratch", {"encoder": MLP}, None),
    "mlp_pretrained_frozen":    (EXPERIMENT, "mlp_pretrained_frozen",
                                 {"encoder": MLP, "pretrained": MLP_PRE, "freeze_encoder": True}, MLP_PRE),
    "mlp_pretrained_finetuned": (EXPERIMENT, "mlp_pretrained_finetuned",
                                 {"encoder": MLP, "pretrained": MLP_PRE}, MLP_PRE),
    "cnn_scratch":              (ENC, "scratch", None, None),
    "cnn_pretrained_frozen":    (H0, "linear_256_none", None, CNN_PRE),
    "cnn_pretrained_finetuned": (ENC, "finetuned", None, CNN_PRE),
}


def runs_of(experiment, run_name):
    return sorted((r for r in load_results(experiment) if r["run_name"] == run_name),
                  key=lambda r: r["seed"])


def fmt(values, digits=2):
    m, s = mean_std(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


data, _, _ = get_data()
test_labels = data["test"]["labels"]

print("| encoder | trained params | total params | val BLEU-4 | test BLEU-4 | test perplexity "
      "| class mention (%) | encoder test acc (%) |")
print("|---|---|---|---|---|---|---|---|")
for label, (experiment, run_name, changes, pre) in RUNS.items():
    if changes is not None:                         # train only the missing seeds
        done = {r["seed"] for r in runs_of(experiment, run_name)}
        for seed in DEFAULT_SEEDS:
            if seed not in done:
                run_experiment({"experiment": experiment, "run_name": run_name, **changes}, seed)
    rs = runs_of(experiment, run_name)
    assert len(rs) == len(DEFAULT_SEEDS), f"{experiment}/{run_name}: found {len(rs)} seeds"
    m = [r["metrics"] for r in rs]
    mention = [100 * class_mention_accuracy([c.split() for c in r["test_captions"]], test_labels)
               for r in rs]
    if pre is None:
        acc = "n/a"
    else:
        exp_p, name_p = pre.rsplit("/", 1)
        acc = fmt([100 * r["metrics"]["test_acc"] for r in runs_of(exp_p, name_p)])
    print(f"| {label} | {rs[0]['num_params']:,} | {rs[0]['num_params_total']:,} "
          f"| {fmt([x['best_val_bleu'] for x in m])} | {fmt([x['test_bleu'] for x in m])} "
          f"| {fmt([x['test_perplexity'] for x in m])} | {fmt(mention)} | {acc} |")