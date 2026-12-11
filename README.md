# From Image Classification to Image Captioning

Deep Learning course project (IST, 2026-27), group 9: Tomás Martins, Simão Silva and Simão Silveira.

The report is `deliverable/report.pdf`.

Part 2 trains a linear classifier, an MLP and a CNN on 10 image classes. Part 3 uses the CNN as the encoder of a captioner with a GRU decoder. Part 4 (bonus) tries a Transformer decoder and a pretrained ResNet-50 encoder. Everything is in PyTorch.

## Setup

Python 3.10 or newer. Run everything from the root of this folder.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # only if you have no NVIDIA GPU
pip install -r requirements.txt
python src/load_data.py                          # downloads the dataset (about 80 MB) to src/data/
python scripts/part2/example_linear.py --quick   # a 2-epoch run to check that everything works
```

Part 2 runs fine on a laptop CPU. Parts 3 and 4 need a GPU to finish in reasonable time (the free one on Google Colab is enough).

## Reproducing the report

Every training run saves a JSON file under `results/`, and these files are included. The scripts marked "reads results" only read them, so they print the report's numbers right away without training. The other scripts train the models again.

Model weights are not included, as the statement asks. Some scripts load weights saved by an earlier one, so to rebuild everything from zero, run the scripts in the order of the tables below, on one machine.

Every result is the mean ± std over seeds 0, 1 and 2, and hyperparameters, architectures and the early-stopping epoch were all chosen on the validation set. Another GPU or PyTorch version can change the last digits.

### Part 2

| In the report | Script |
|---|---|
| Q2.1 split sizes, channel mean and std | `scripts/part2/dataset_stats.py` |
| Table 1 (left) | `scripts/part2/q2_1_lr_search.py`, then `q2_1_report.py` |
| Q2.2 protocol | `scripts/part2/q2_2_protocol.py` |
| Q2.2 grid search | `scripts/part2/q2_2_mlp_search.py` |
| Q2.2 best MLP | `scripts/part2/q2_2_best_mlp.py` |
| Table 1 (right) | `scripts/part2/q2_2_report.py` (reads results) |
| Table 2 | `scripts/part2/q2_3_ablation.py` |
| Figure 1, per-class accuracies | `scripts/part2/q2_3_confusion.py` (reads results) |
| Figure 2, MLP shift and permutation | `scripts/part2/q2_4_mlp.py` |
| Table 3 | `scripts/part2/q2_5_cnn_search.py` and `q2_5_circular.py` |
| Table 4, Figure 3 | `scripts/part2/q2_5_cnn.py` |

### Part 3

| In the report | Script |
|---|---|
| Q3.1 vocabulary, Figure 4 | `scripts/part3/q3_1_vocab.py` |
| Table 5 | `scripts/part3/q3_2_explore_h0.py`, `_image.py`, `_embedding.py`, `_rnn.py`, `_dropout.py`, `_encoder.py`, in this order |
| Table 6, Figures 5 and 6 | `scripts/part3/q3_2_captioner.py` (reads results) |
| Table 7 | `scripts/part3/q3_3_analysis.py` |
| Table 8 | `scripts/part3/q3_4_beam.py` |
| Q3.4 and Q4.2 human BLEU-4 scale | `scripts/part3/q3_4_human_bleu.py` (reads results) |

Each Q3.2 step tries a few changes to the model kept by the step before it, and keeps the one with the best mean validation BLEU-4 (`choose_winner` in `src/part3/explore.py`).

### Part 4

| In the report | Script |
|---|---|
| Table 9 | `scripts/part4/q4_1_transformer.py` |
| Figure 7 | `scripts/part4/q4_1_attention.py` |
| Table 10 | `scripts/part4/q4_2_pretrained.py` (downloads the ResNet-50 weights, about 100 MB) |

`python scripts/aggregate.py <experiment>` prints the mean ± std table of any experiment, e.g. `python scripts/aggregate.py part2/q2_2_mlp_search`.

## Folders

```
src/              shared code
  load_data.py, data.py, train.py, metrics.py   the course skeleton, unchanged
  experiment.py, results.py, plots.py            seeding, saving and loading results, plots
  part2/          MLP and CNN, training a classifier, shift and permutation tests
  part3/          vocabulary, encoders and decoders, captioner training, beam search
  part4/          Transformer decoder and ResNet-50 encoder
scripts/          one or more scripts per question
results/          one JSON per run (config, learning curves, test scores)
figures/          the figures of the report
materials/        the project statement and the original skeleton
```

Parts 2 and 3 use only `torch`, `matplotlib` and `tqdm` besides the skeleton. Part 4 also uses `torchvision` for the pretrained ResNet-50, which the statement allows in the bonus.
