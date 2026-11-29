"""Where runs are saved, and how to turn them into a mean ± std table. Shared by Parts 2 and 3.

Each run (one config, one seed) saves:
    results/<experiment>/<run_name>__seed<seed>.json       committed to git
    checkpoints/<experiment>/<run_name>__seed<seed>.pt     the trained weights, NOT committed

<experiment> starts with the part, e.g. "part2/q2_1_lr_search".
"""

import json
import math
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"


def result_path(experiment, run_name, seed):
    return RESULTS_DIR / experiment / f"{run_name}__seed{seed}.json"


def checkpoint_path(experiment, run_name, seed):
    return CHECKPOINTS_DIR / experiment / f"{run_name}__seed{seed}.pt"


def save_result(result):
    """Write one run's result dict as JSON and return the file's path."""
    path = result_path(result["experiment"], result["run_name"], result["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return path


def load_results(experiment):
    """All result dicts of an experiment, sorted by run name, then seed."""
    results = []
    for path in (RESULTS_DIR / experiment).glob("*.json"):
        with open(path) as f:
            results.append(json.load(f))
    results.sort(key=lambda r: (r["run_name"], r["seed"]))
    return results


def mean_std(values):
    """Mean and sample standard deviation (divides by n - 1) of a list of numbers.
    With a single value the std is undefined, so it is nan."""
    x = torch.tensor(values, dtype=torch.float64)
    if len(values) < 2:
        return x.mean().item(), math.nan
    return x.mean().item(), x.std().item()


def group_by_run_name(results):
    """{run_name: [the results of each seed]}."""
    groups = {}
    for r in results:
        groups.setdefault(r["run_name"], []).append(r)
    return groups


def summary_table(experiment):
    """Markdown table, one row per run name: val and test accuracy (%) as mean ± std over the
    seeds, plus which seeds, the best epoch of each seed, and the number of parameters."""
    lines = ["| run | seeds | val acc (%) | test acc (%) | best epochs | params |",
             "|---|---|---|---|---|---|"]
    for run_name, runs in group_by_run_name(load_results(experiment)).items():
        val_mean, val_std = mean_std([100 * r["metrics"]["best_val_acc"] for r in runs])
        test_mean, test_std = mean_std([100 * r["metrics"]["test_acc"] for r in runs])
        seeds = ",".join(str(r["seed"]) for r in runs)
        best_epochs = ",".join(str(r["metrics"]["best_epoch"]) for r in runs)
        lines.append(f"| {run_name} | {seeds} | {val_mean:.2f} ± {val_std:.2f} | "
                     f"{test_mean:.2f} ± {test_std:.2f} | {best_epochs} | {runs[0]['num_params']:,} |")
    return "\n".join(lines)


def best_run_name(experiment):
    """The run name with the highest MEAN validation accuracy over its seeds. Test accuracy is
    never used to choose."""
    best_name, best_val = None, -1.0
    for run_name, runs in group_by_run_name(load_results(experiment)).items():
        val_mean, _ = mean_std([r["metrics"]["best_val_acc"] for r in runs])
        if val_mean > best_val:
            best_name, best_val = run_name, val_mean
    return best_name
