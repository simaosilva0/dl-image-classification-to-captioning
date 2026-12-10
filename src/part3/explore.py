# Q3.2 exploration: what the step scripts (scripts/part3/q3_2_explore_*.py) have in common.
# Each step trains a few variants of the previous step's winner (seeds 0, 1, 2, validation only),
# prints a table, picks a winner with the rule of choose_winner and saves it in
# results/part3/q3_2_choices/<step>.json, so the next step starts from it.

import json
import shutil

from part3.caption import DEFAULT_CONFIG, DEFAULT_SEEDS, run_experiment
from results import RESULTS_DIR, checkpoint_path, load_results, mean_std, result_path

CHOICES_DIR = RESULTS_DIR / "part3" / "q3_2_choices"
FROZEN_CNN = "part2/q2_5_cnn_search/cnn_32-64-128-256"     # our Q2.5 classifier
# the steps in order; the winner of the last one is the final model of Q3.2
STEPS = ["h0", "image", "embedding", "rnn", "dropout", "encoder"]


# The full settings of a run: every key of the config except its experiment and run name.
def settings(config):
    full = dict(DEFAULT_CONFIG)
    for key in config:
        full[key] = config[key]
    # every run saved before feature_norm existed used the LayerNorm
    if "feature_norm" not in config:
        full["feature_norm"] = "layernorm"
    del full["experiment"]
    del full["run_name"]
    return full


# A copy of some settings with a few keys changed.
def changed(base, changes):
    new = dict(base)
    for key in changes:
        new[key] = changes[key]
    return new


# The results of a run name of an experiment, one per seed (sorted by seed).
def runs_of(experiment, run_name):
    runs = []
    for result in load_results(experiment):
        if result["run_name"] == run_name:
            runs.append(result)
    return runs


# Move the result and checkpoint of one seed to a "replaced" folder next to them (nothing is deleted).
def move_aside(experiment, run_name, seed):
    for path in [result_path(experiment, run_name, seed), checkpoint_path(experiment, run_name, seed)]:
        if path.exists():
            target = path.parent / "replaced" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(target))


# Make sure a run has a result for every seed with exactly these settings. A saved seed with the
# same settings is reused; one with other settings is moved aside and trained again.
def train_run(experiment, run_name, run_settings):
    config = {"experiment": experiment, "run_name": run_name}
    for key in run_settings:
        config[key] = run_settings[key]
    for seed in DEFAULT_SEEDS:
        path = result_path(experiment, run_name, seed)
        if path.exists():
            with open(path) as f:
                saved = json.load(f)
            if settings(saved["config"]) == run_settings:
                continue
            print(f"{run_name}, seed {seed}: saved with other settings, training it again")
            move_aside(experiment, run_name, seed)
        run_experiment(config, seed)
    return runs_of(experiment, run_name)


# Mean and std of one metric over the runs of a candidate.
def stat(runs, key):
    values = []
    for run in runs:
        values.append(run["metrics"][key])
    return mean_std(values)


# The winner of a step. candidates is a list of (row name, experiment, run name), the reference first.
#   1. a candidate ties with the best mean val BLEU-4 if it is less than the best one's std below it
#   2. a tie is dropped if another tie has a lower val perplexity by more than both stds
#   3. among the ties left: the fewest trained parameters, then the earliest in the list (the reference)
def choose_winner(candidates):
    runs = {}
    for name, experiment, run_name in candidates:
        runs[name] = runs_of(experiment, run_name)

    # 1. the best mean BLEU-4 and the candidates that tie with it
    best_mean = None
    best_std = None
    for name, _, _ in candidates:
        mean, std = stat(runs[name], "best_val_bleu")
        if best_mean is None or mean > best_mean:
            best_mean = mean
            best_std = std
    tied = []
    for name, _, _ in candidates:
        mean, _ = stat(runs[name], "best_val_bleu")
        if best_mean - mean < best_std:
            tied.append(name)

    # 2. drop the ties whose perplexity is clearly worse than another tie's
    kept = []
    for name in tied:
        ppl, ppl_std = stat(runs[name], "val_perplexity")
        clearly_worse = False
        for other in tied:
            other_ppl, other_std = stat(runs[other], "val_perplexity")
            gap = ppl - other_ppl
            if gap > ppl_std and gap > other_std:
                clearly_worse = True
        if not clearly_worse:
            kept.append(name)

    # 3. the fewest trained parameters; on equal counts the earlier one in the list stays
    winner = kept[0]
    for name in kept:
        if runs[name][0]["num_params"] < runs[winner][0]["num_params"]:
            winner = name

    for candidate in candidates:
        if candidate[0] == winner:
            return candidate


# Print the table of a step, with the winner marked.
def print_table(title, candidates, winner):
    print(f"\n{title}")
    print("| variant | val BLEU-4 | val perplexity | best epochs | trained params |")
    print("|---|---|---|---|---|")
    for name, experiment, run_name in candidates:
        runs = runs_of(experiment, run_name)
        bleu_mean, bleu_std = stat(runs, "best_val_bleu")
        ppl_mean, ppl_std = stat(runs, "val_perplexity")
        epochs = []
        for run in runs:
            epochs.append(str(run["metrics"]["best_epoch"]))
        row_name = name
        if name == winner[0]:
            row_name = f"**{name}** (chosen)"
        line = f"| {row_name} | {bleu_mean:.2f} ± {bleu_std:.2f} | {ppl_mean:.2f} ± {ppl_std:.2f} "
        line += f"| {','.join(epochs)} | {runs[0]['num_params']:,} |"
        print(line)
    print(f"winner: {winner[0]} ({winner[1]}/{winner[2]})")


# Save the winner of a step, with its settings and every candidate it was compared with.
def save_choice(step, winner, candidates):
    name, experiment, run_name = winner
    runs = runs_of(experiment, run_name)
    compared = []
    for candidate in candidates:
        compared.append(list(candidate))
    choice = {
        "step": step,
        "name": name,
        "experiment": experiment,
        "run_name": run_name,
        "settings": settings(runs[0]["config"]),
        "candidates": compared,
    }
    CHOICES_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHOICES_DIR / (step + ".json"), "w") as f:
        json.dump(choice, f, indent=2)


# The saved winner of a step (run that step's script first).
def load_choice(step):
    path = CHOICES_DIR / (step + ".json")
    if not path.exists():
        raise FileNotFoundError(f"no winner saved for step {step!r}: run scripts/part3/q3_2_explore_{step}.py first")
    with open(path) as f:
        return json.load(f)


# The final model of Q3.2: the winner of the last step.
def final_model():
    return load_choice(STEPS[-1])
