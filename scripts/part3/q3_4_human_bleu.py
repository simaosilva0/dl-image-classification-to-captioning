# Q3.4 / Q4.2: a scale for BLEU-4. Scores each human test caption against the other four references
# of its image, and our captioners the same way (against four references, leaving out one at a time),
# so both numbers are comparable. Also scores the beam 5 captions of Q3.4 on this scale.
# Reads saved captions only; trains nothing.
#     python scripts/part3/q3_4_human_bleu.py

import sys
from pathlib import Path

# so we can import from src/
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from experiment import get_data
from metrics import bleu4
from part3.explore import final_model, runs_of
from part3.vocab import tokenize
from results import mean_std


# The four references of every image that are left after taking out reference number left_out.
def other_references(captions, left_out):
    refs = []
    for image_captions in captions:
        image_refs = []
        for j in range(len(image_captions)):
            if j != left_out:
                image_refs.append(tokenize(image_captions[j]))
        refs.append(image_refs)
    return refs


# BLEU-4 of some generated captions against four references, averaged over the 5 ways to leave one out.
def bleu_four_refs(hyps, captions):
    total = 0
    for left_out in range(5):
        total += bleu4(hyps, other_references(captions, left_out))
    return total / 5


data, _, _ = get_data()
captions = data["test"]["captions"]

# each human caption against the other four
scores = []
for left_out in range(5):
    hyps = []
    for image_captions in captions:
        hyps.append(tokenize(image_captions[left_out]))
    scores.append(bleu4(hyps, other_references(captions, left_out)))
human = sum(scores) / 5
print(f"human captions: {human:.2f} BLEU-4 against the other four references")

# our captioners, scored the same way (greedy test captions of every seed)
final = final_model()
models = [
    ("our CNN + GRU (Q3.2)", final["experiment"], final["run_name"]),
    ("our frozen CNN + GRU (Q4.1, Q4.2)", "part4/q4_1_transformer", "gru_frozen"),
    ("our CNN + Transformer (Q4.1)", "part4/q4_1_transformer", "L2_p0.3"),
    ("ResNet-50 + GRU (Q4.2)", "part4/q4_2_pretrained", "resnet50_gru"),
    ("ResNet-50 + Transformer (Q4.2)", "part4/q4_2_pretrained", "resnet50_transformer"),
]
for name, experiment, run_name in models:
    values = []
    for run in runs_of(experiment, run_name):
        hyps = []
        for caption in run["test_captions"]:
            hyps.append(caption.split())
        values.append(bleu_four_refs(hyps, captions))
    mean, std = mean_std(values)
    print(f"{name}: {mean:.2f} ± {std:.2f} BLEU-4 against four references")

# the beam 5 captions of the Q3.2 captioner (Q3.4), scored the same way
values = []
for run in runs_of("part3/q3_4_beam", final["run_name"]):
    hyps = []
    for caption in run["settings"]["beam 5, log-prob"]["test"]["captions"]:
        hyps.append(caption.split())
    values.append(bleu_four_refs(hyps, captions))
mean, std = mean_std(values)
print(f"our CNN + GRU (Q3.2) with beam 5: {mean:.2f} ± {std:.2f} BLEU-4 against four references")
