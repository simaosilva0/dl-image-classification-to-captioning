# Saving and loading the results of each run, and summarizing them in tables.
# Each run (one config, one seed) saves results/<experiment>/<run_name>__seed<seed>.json,
# and its weights go to checkpoints/<experiment>/<run_name>__seed<seed>.pt (not in git).

import json
import math
from pathlib import Path

import torch

# folders, relative to the root of the repository
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"


# Path of the JSON file of one run.
def result_path(experiment, run_name, seed):
    file_name = run_name + "__seed" + str(seed) + ".json"
    return RESULTS_DIR / experiment / file_name


# Path of the saved weights of one run.
def checkpoint_path(experiment, run_name, seed):
    file_name = run_name + "__seed" + str(seed) + ".pt"
    return CHECKPOINTS_DIR / experiment / file_name


# Save the result of a run as JSON and return the path of the file.
def save_result(result):
    path = result_path(result["experiment"], result["run_name"], result["seed"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    return path


# Used to sort the results by run name, then by seed.
def run_name_and_seed(result):
    return (result["run_name"], result["seed"])


# Load every result of an experiment, sorted by run name and seed.
def load_results(experiment):
    results = []
    for path in (RESULTS_DIR / experiment).glob("*.json"):
        with open(path) as f:
            results.append(json.load(f))
    results.sort(key=run_name_and_seed)
    return results


# Mean and sample standard deviation of a list of numbers (the std is nan for a single value).
def mean_std(values):
    x = torch.tensor(values, dtype=torch.float64)
    mean = x.mean().item()
    if len(values) < 2:
        return mean, math.nan
    std = x.std().item()
    return mean, std


# Group the results in a dict {run_name: list with the result of each seed}.
def group_by_run_name(results):
    groups = {}
    for result in results:
        name = result["run_name"]
        if name not in groups:
            groups[name] = []
        groups[name].append(result)
    return groups


# Markdown table with the val and test accuracy (mean ± std over the seeds) of each run.
def summary_table(experiment):
    lines = []
    lines.append("| run | seeds | val acc (%) | test acc (%) | best epochs | params |")
    lines.append("|---|---|---|---|---|---|")

    groups = group_by_run_name(load_results(experiment))
    for run_name, runs in groups.items():
        # collect the numbers of each seed
        val_accs = []
        test_accs = []
        seeds = []
        best_epochs = []
        for run in runs:
            val_accs.append(100 * run["metrics"]["best_val_acc"])
            test_accs.append(100 * run["metrics"]["test_acc"])
            seeds.append(str(run["seed"]))
            best_epochs.append(str(run["metrics"]["best_epoch"]))

        val_mean, val_std = mean_std(val_accs)
        test_mean, test_std = mean_std(test_accs)
        num_params = runs[0]["num_params"]

        line = f"| {run_name} | {','.join(seeds)} "
        line += f"| {val_mean:.2f} ± {val_std:.2f} | {test_mean:.2f} ± {test_std:.2f} "
        line += f"| {','.join(best_epochs)} | {num_params:,} |"
        lines.append(line)

    return "\n".join(lines)


# Name of the run with the best mean validation accuracy (the test set is never used to choose).
def best_run_name(experiment):
    best_name = None
    best_val = -1.0
    groups = group_by_run_name(load_results(experiment))
    for run_name, runs in groups.items():
        val_accs = []
        for run in runs:
            val_accs.append(run["metrics"]["best_val_acc"])
        val_mean, _ = mean_std(val_accs)

        if val_mean > best_val:
            best_name = run_name
            best_val = val_mean
    return best_name
