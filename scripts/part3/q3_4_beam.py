"""Q3.4a: greedy decoding vs beam search (beam sizes 1, 3, 5), with the finished captions ranked
by their log-probability or by their log-probability divided by their length.

The captioner is CAPTIONER (all its seeds), trained by scripts/part3/q3_2_captioner.py; its
checkpoints must be on this machine. For each seed and setting we save the val and test BLEU-4, the
average caption length and the distinct words and bigrams (results/part3/q3_4_beam/), then print a
table with the mean ± std over the seeds. The decoding setting is chosen on validation.

    python scripts/part3/q3_4_beam.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))   # so we can import from src/

from metrics import bleu4, distinct_ngrams
from part3.beam import generate_beam
from part3.caption import generate, get_vocab, image_loader, load_trained_captioner, references
from results import REPO_ROOT, load_results, mean_std, result_path, save_result
from train import get_device

EXPERIMENT = "part3/q3_4_beam"
CAPTIONER = ("part3/q3_2_captioner", "cnn_pretrained_frozen")   # our best captioner (Q3.2/Q3.3)
BEAM_SIZES = (1, 3, 5)
SPLITS = ("validation", "test")


def setting_name(beam_size, length_norm):
    if length_norm:
        return f"beam {beam_size}, length-normalized"
    return f"beam {beam_size}, log-prob"


def caption_stats(captions, refs):
    lengths = [len(caption) for caption in captions]
    return {
        "bleu": bleu4(captions, refs),
        "mean_length": sum(lengths) / len(lengths),
        "distinct_1": distinct_ngrams(captions, 1),
        "distinct_2": distinct_ngrams(captions, 2),
    }


def decode_one_seed(captioner):
    """Run every setting on val and test with one trained captioner and save the result."""
    vocab = get_vocab(captioner["config"]["min_count"])
    model = load_trained_captioner(captioner).to(get_device())
    result = {"experiment": EXPERIMENT, "run_name": captioner["run_name"],
              "seed": captioner["seed"], "settings": {}}
    for split in SPLITS:
        loader = image_loader(split, 64)
        refs = references(split)
        greedy = generate(model, loader, vocab)
        for beam_size in BEAM_SIZES:
            print(f"  {split}, beam {beam_size}", flush=True)
            captions = generate_beam(model, loader, vocab, beam_size)
            if beam_size == 1:
                # check: beam search with one beam must be greedy decoding
                same = sum(a == b for a, b in zip(captions[False], greedy))
                print(f"  beam 1 = greedy for {same} / {len(greedy)} {split} images")
            for length_norm in (False, True):
                name = setting_name(beam_size, length_norm)
                setting = result["settings"].setdefault(name, {})
                setting[split] = caption_stats(captions[length_norm], refs)
                setting[split]["captions"] = [" ".join(c) for c in captions[length_norm]]
    path = save_result(result)
    print(f"saved {path.relative_to(REPO_ROOT)}")


def fmt(values, digits=2):
    m, s = mean_std(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


experiment, run_name = CAPTIONER
captioners = [r for r in load_results(experiment) if r["run_name"] == run_name]
for captioner in captioners:
    if not result_path(EXPERIMENT, run_name, captioner["seed"]).exists():
        print(f"=== {run_name}, seed {captioner['seed']} ===")
        decode_one_seed(captioner)

results = [r for r in load_results(EXPERIMENT) if r["run_name"] == run_name]
seeds = ",".join(str(r["seed"]) for r in results)
print(f"\n{run_name}, seeds {seeds} (length and distinct n-grams on test)\n")
print("| decoding | val BLEU-4 | test BLEU-4 | mean length | distinct words | distinct bigrams |")
print("|---|---|---|---|---|---|")
for beam_size in BEAM_SIZES:
    for length_norm in (False, True):
        name = setting_name(beam_size, length_norm)
        val = [r["settings"][name]["validation"] for r in results]
        test = [r["settings"][name]["test"] for r in results]
        print(f"| {name} | {fmt([s['bleu'] for s in val])} | {fmt([s['bleu'] for s in test])} "
              f"| {fmt([s['mean_length'] for s in test])} "
              f"| {fmt([s['distinct_1'] for s in test], 0)} | {fmt([s['distinct_2'] for s in test], 0)} |")
