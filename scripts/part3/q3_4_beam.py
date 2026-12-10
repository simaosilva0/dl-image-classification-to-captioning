# Q3.4a: greedy decoding vs beam search (beam sizes 1, 3, 5), with the finished captions ranked
# by their log-probability or by their log-probability divided by their length.
# The captioner is the final model of Q3.2 (all its seeds), chosen by scripts/part3/q3_2_explore_*.py; its
# checkpoints must be on this machine. For each seed and setting we save the val and test BLEU-4, the
# average caption length and the distinct words and bigrams (results/part3/q3_4_beam/), then print a
# table with the mean ± std over the seeds. The decoding setting is chosen on validation.
#     python scripts/part3/q3_4_beam.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from metrics import bleu4, distinct_ngrams
from part3.beam import generate_beam
from part3.caption import generate, get_vocab, image_loader, load_trained_captioner, references
from part3.explore import final_model
from results import REPO_ROOT, load_results, mean_std, result_path, save_result
from train import get_device

EXPERIMENT = "part3/q3_4_beam"
# our best captioner: the final model of Q3.2
CAPTIONER_EXPERIMENT = final_model()["experiment"]
CAPTIONER_RUN = final_model()["run_name"]
BEAM_SIZES = [1, 3, 5]
SPLITS = ["validation", "test"]


# Name of a decoding setting, e.g. "beam 3, length-normalized".
def setting_name(beam_size, length_norm):
    if length_norm:
        return f"beam {beam_size}, length-normalized"
    return f"beam {beam_size}, log-prob"


# BLEU-4, mean length and distinct words and bigrams of a list of captions.
def caption_stats(captions, refs):
    total_length = 0
    for caption in captions:
        total_length += len(caption)
    return {
        "bleu": bleu4(captions, refs),
        "mean_length": total_length / len(captions),
        "distinct_1": distinct_ngrams(captions, 1),
        "distinct_2": distinct_ngrams(captions, 2),
    }


# Run every setting on val and test with one trained captioner (one seed) and save the result.
def decode_one_seed(captioner):
    vocab = get_vocab(captioner["config"]["min_count"])
    model = load_trained_captioner(captioner).to(get_device())
    result = {
        "experiment": EXPERIMENT,
        "run_name": captioner["run_name"],
        "seed": captioner["seed"],
        "settings": {},
    }
    for beam_size in BEAM_SIZES:
        for length_norm in [False, True]:
            result["settings"][setting_name(beam_size, length_norm)] = {}

    for split in SPLITS:
        loader = image_loader(split, 64)
        refs = references(split)
        greedy = generate(model, loader, vocab)
        for beam_size in BEAM_SIZES:
            print(f"  {split}, beam {beam_size}", flush=True)
            captions = generate_beam(model, loader, vocab, beam_size)

            # check: beam search with one beam must be greedy decoding
            if beam_size == 1:
                same = 0
                for i in range(len(greedy)):
                    if captions[False][i] == greedy[i]:
                        same += 1
                print(f"  beam 1 = greedy for {same} / {len(greedy)} {split} images")

            for length_norm in [False, True]:
                stats = caption_stats(captions[length_norm], refs)
                strings = []
                for caption in captions[length_norm]:
                    strings.append(" ".join(caption))
                stats["captions"] = strings
                result["settings"][setting_name(beam_size, length_norm)][split] = stats

    path = save_result(result)
    print(f"saved {path.relative_to(REPO_ROOT)}")


# "mean ± std" of a list of numbers, with the given number of decimals.
def mean_std_text(values, digits=2):
    mean, std = mean_std(values)
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


# decode with every seed of the captioner that has no results yet
captioners = []
for result in load_results(CAPTIONER_EXPERIMENT):
    if result["run_name"] == CAPTIONER_RUN:
        captioners.append(result)
for captioner in captioners:
    if not result_path(EXPERIMENT, CAPTIONER_RUN, captioner["seed"]).exists():
        print(f"=== {CAPTIONER_RUN}, seed {captioner['seed']} ===")
        decode_one_seed(captioner)

results = []
for result in load_results(EXPERIMENT):
    if result["run_name"] == CAPTIONER_RUN:
        results.append(result)
seeds = []
for result in results:
    seeds.append(str(result["seed"]))
print(f"\n{CAPTIONER_RUN}, seeds {','.join(seeds)} (length and distinct n-grams on test)\n")

print("| decoding | val BLEU-4 | test BLEU-4 | mean length | distinct words | distinct bigrams |")
print("|---|---|---|---|---|---|")
for beam_size in BEAM_SIZES:
    for length_norm in [False, True]:
        name = setting_name(beam_size, length_norm)
        val_bleus = []
        test_bleus = []
        lengths = []
        distinct_1 = []
        distinct_2 = []
        for result in results:
            val = result["settings"][name]["validation"]
            test = result["settings"][name]["test"]
            val_bleus.append(val["bleu"])
            test_bleus.append(test["bleu"])
            lengths.append(test["mean_length"])
            distinct_1.append(test["distinct_1"])
            distinct_2.append(test["distinct_2"])

        line = f"| {name} | {mean_std_text(val_bleus)} | {mean_std_text(test_bleus)} "
        line += f"| {mean_std_text(lengths)} "
        line += f"| {mean_std_text(distinct_1, 0)} | {mean_std_text(distinct_2, 0)} |"
        print(line)
