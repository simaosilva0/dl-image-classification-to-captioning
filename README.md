# From Image Classification to Image Captioning

Course project for Deep Learning (IST, 2026-27), group 9: Tomás Martins, Simão Silva and Simão Silveira.

We go from classifying images to describing them in English. Part 2 trains a linear classifier, an MLP and a CNN on 10 classes. Part 3 uses the CNN as the encoder of a captioner with a GRU decoder, in the style of Show and Tell (Vinyals et al., 2015). Part 4 (bonus) replaces the GRU with a small Transformer decoder and then our CNN with a pretrained ResNet-50. Parts 2 and 3 are written from scratch in PyTorch.

## Dataset

COCO-Dominant10-64 is a subset of MS-COCO with only images where one object category dominates the scene. Each example has:

- a 64×64 RGB image (12,288 pixel values)
- a class label out of 10: airplane, bus, cat, dog, elephant, giraffe, horse, motorcycle, train, truck
- five captions in English, written by different people

| Split | Images | Per class | Captions |
|---|---|---|---|
| Train | 6,500 | 650 | 32,500 |
| Validation | 1,000 | 100 | 5,000 |
| Test | 1,000 | 100 | 5,000 |

`src/load_data.py` downloads the data from Hugging Face (about 80 MB, at a fixed revision) the first time it is used and keeps it in `src/data/`. Some of the Flickr image licenses are NonCommercial, so the data is for course use only.

## Setup

Python 3.10 or newer. Without an NVIDIA GPU, install the CPU build of PyTorch first, since it is much smaller:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # only without a GPU
pip install -r requirements.txt
python src/load_data.py                          # downloads the dataset and prints the split sizes
python scripts/part2/example_linear.py --quick   # 2 epochs, seed 0: checks that training and saving work
```

Part 2 runs on a laptop CPU. Parts 3 and 4 are much faster on a GPU (the free one on Google Colab is enough). Run every script from the root of the repository.

## Reproducing the report

Each script prints the numbers of its table and saves its figure under `figures/`. Every training run also saves one JSON file under `results/` (described below). These JSON files are in the repository, so the scripts that only read results (marked "reads results") give the report's numbers without training anything.

The trained weights are not in the repository: the statement does not allow checkpoints in the submission. Several scripts need weights from an earlier script (the Q2.4 weight images, the Q2.5 shift test, the Q3.2 encoder, beam search, the attention maps). So to rebuild everything from zero, run the scripts on one machine in the order below. The Part 3 and Part 4 scripts reuse a run that is already saved with the same settings; the Part 2 scripts train their runs again and overwrite them.

### Part 2: classification

| In the report | Script |
|---|---|
| Q2.1 split sizes, images per class, channel mean and std | `scripts/part2/dataset_stats.py` |
| Table 1 (left): learning rate of the linear classifier | `scripts/part2/q2_1_lr_search.py`, then `q2_1_report.py` for the test accuracy |
| Q2.2 protocol (optimizer, learning rate, schedule) | `scripts/part2/q2_2_protocol.py` |
| Q2.2 search over depth, width and dropout | `scripts/part2/q2_2_mlp_search.py` |
| Q2.2 best MLP over 3 seeds | `scripts/part2/q2_2_best_mlp.py` |
| Table 1 (right): learning curves of the linear classifier and the best MLP | `scripts/part2/q2_2_report.py` (reads results) |
| Table 2: ablation of the best MLP | `scripts/part2/q2_3_ablation.py` |
| Figure 1 and the per-class accuracies | `scripts/part2/q2_3_confusion.py` (reads results) |
| Figure 2, the MLP shift test and the permuted MLP | `scripts/part2/q2_4_mlp.py` |
| Table 3: CNN search | `scripts/part2/q2_5_cnn_search.py`, and `q2_5_circular.py` for the circular padding row |
| Table 4 and Figure 3: linear vs MLP vs CNN, shift and permutation | `scripts/part2/q2_5_cnn.py` |

`q2_4_mlp.py` needs the checkpoints of `q2_1_lr_search.py` and `q2_2_best_mlp.py`, and `q2_5_cnn.py` needs those of `q2_4_mlp.py` and `q2_5_cnn_search.py`.

### Part 3: captioning

| In the report | Script |
|---|---|
| Q3.1 vocabulary size, `<unk>` rate, Figure 4 | `scripts/part3/q3_1_vocab.py` |
| Table 5: the six selection steps of Q3.2 | `scripts/part3/q3_2_explore_h0.py`, `_image.py`, `_embedding.py`, `_rnn.py`, `_dropout.py`, `_encoder.py`, in this order |
| Table 6, Figures 5 and 6: the final captioner | `scripts/part3/q3_2_captioner.py` (reads results) |
| Table 7: MLP vs CNN encoder, frozen vs trained, class mention | `scripts/part3/q3_3_analysis.py` |
| Table 8: greedy decoding vs beam search | `scripts/part3/q3_4_beam.py` |
| Q3.4 and Q4.2: BLEU-4 of a human caption against the other four references, and of our captioners (greedy, and beam 5 for Q3.4) scored the same way | `scripts/part3/q3_4_human_bleu.py` (reads results) |

The Q3.2 steps start from the Q2.5 CNN (`checkpoints/part2/q2_5_cnn_search/`). Each step trains a few changes to the model chosen by the step before it, with seeds 0, 1 and 2, and saves the one it keeps in `results/part3/q3_2_choices/` for the next step. The rule is in `choose_winner` in `src/part3/explore.py`: the option with the highest mean validation BLEU-4 wins. `q3_3_analysis.py` needs the Q2.2 MLP checkpoints for its MLP encoders.

### Part 4: bonus

| In the report | Script |
|---|---|
| Table 9: Transformer decoders and the GRU | `scripts/part4/q4_1_transformer.py` |
| Figure 7: cross-attention maps | `scripts/part4/q4_1_attention.py` |
| Table 10: ResNet-50 encoder under both decoders | `scripts/part4/q4_2_pretrained.py` |

Run `q4_1_transformer.py` first, since the other two load the Transformer it chooses. `q4_2_pretrained.py` downloads the ImageNet weights of ResNet-50 from torchvision (about 100 MB) the first time.

## Repository layout

```
src/                       code shared by the scripts
  load_data.py             skeleton (unchanged): download and load the dataset as tensors
  data.py                  skeleton (unchanged): datasets and DataLoaders
  train.py                 skeleton (unchanged): train(), set_seed, count_parameters, get_device
  metrics.py               skeleton (unchanged): accuracy, confusion matrix, BLEU-4, class mention, ...
  experiment.py            seeding, the data with its training-set statistics, optimizer and lr schedule
  results.py               where results and checkpoints go, loading runs, mean ± std tables
  plots.py                 learning curves (training loss and validation accuracy per epoch)
  part2/
    models.py              MLP (depth 0 is the linear classifier) and CNN
    classify.py            run_experiment and run_seeds: config -> train -> test -> save
    inductive_biases.py    pixel permutation, shifted images, first-layer weights as images
  part3/
    vocab.py               tokenizer, vocabulary and encode
    models.py              encoders and the GRU/LSTM decoder
    caption.py             training a captioner, perplexity, greedy decoding, BLEU-4
    beam.py                beam search, with and without length normalization
    explore.py             what the Q3.2 selection steps have in common, and choose_winner
  part4/
    models.py              Transformer decoder blocks and the ResNet-50 encoder
scripts/                   one or more scripts per question (see the tables above)
  aggregate.py             prints the mean ± std table of any experiment
results/<part>/<experiment>/   one JSON per run (in the repository)
figures/<part>/                the figures of the report (in the repository)
checkpoints/                   trained weights (not in the repository)
materials/                     the project statement and the original skeleton
```

## Running a Part 2 experiment

An experiment is a plain dict. Keys that are left out take their value from `DEFAULT_CONFIG` in `src/part2/classify.py`, and a misspelled key stops the run with an error.

```python
from part2.classify import run_experiment, run_seeds

config = {
    "experiment": "part2/q2_2_mlp_search",   # folder under results/ and checkpoints/
    "run_name": "d2_w512_relu_p0.2",         # one name per configuration
    "model": {"name": "mlp", "depth": 2, "width": 512, "activation": "relu", "dropout": 0.2},
    "optimizer": "adam",                     # sgd, adam or adamw
    "lr": 1e-3,
    "schedule": "cosine",                    # none, cosine or step
    "epochs": 50,                            # at most
    "patience": 10,                          # early stopping
    "batch_size": 64,
    "normalize": True,                       # standardize with the training set's channel statistics
    "flip": False,                           # random horizontal flips of the training images
}
run_seeds(config)                            # seeds 0, 1, 2; prints val/test mean ± std
run_experiment(config, seed=0)               # a single run
```

A run loads the data and computes `channel_stats` on the training images only, seeds everything, builds the model, the optimizer and the schedule, and calls the skeleton's `train()` with validation accuracy as the score. `train()` stops early and puts back the weights of the best validation epoch. That model is tested once, and the checkpoint and the JSON are saved. Part 3 works the same way, with `src/part3/caption.py` and validation BLEU-4 as the score.

## Results format

One JSON per run, at `results/<experiment>/<run_name>__seed<seed>.json`:

```
experiment, run_name, seed
config              the full config, with the defaults filled in (enough to run it again)
metrics
  train_loss        per epoch, mean over the batches
  val_acc           per epoch
  epoch_seconds     per epoch
  best_epoch        the epoch whose weights were kept, counting from 1
  best_val_acc      validation accuracy at best_epoch
  test_acc          test accuracy of those weights
test_predictions    the predicted class of each test image (for the confusion matrix)
num_params, device, torch_version
checkpoint          checkpoints/<experiment>/<run_name>__seed<seed>.pt
```

The Part 3 and Part 4 files have the same layout, with BLEU-4 and perplexity in place of accuracy. `python scripts/aggregate.py <experiment>` prints one row per run name with the mean ± std over the seeds.

## Seeds and model selection

- Every result is the mean ± std over seeds 0, 1 and 2. The std is the sample standard deviation (divided by n − 1).
- The same seed on the same machine gives the same JSON, apart from the timings. Another machine, a GPU instead of a CPU, or another PyTorch version can change the last digits, so each JSON records `device` and `torch_version`.
- Hyperparameters, architectures and the early-stopping epoch are chosen on validation only. Every run saves its test score, but we only read it for the final models.
- The shift tests move the test images right by 0, 1, 2, 3, 4, 6, 8, 12, 16, 24 and 32 pixels and fill the empty strip with zeros (`q2_5_cnn.py` also does circular shifts). The pixel permutation is the same for the MLP and the CNN.

## Libraries and the skeleton

Parts 2 and 3 use only `torch`, `matplotlib` for the plots, `tqdm` and the skeleton code (whose loader also needs `pyarrow` and `Pillow`). All the statistics are computed with PyTorch tensors, without numpy. Part 4 also uses `torchvision.models` for the pretrained ResNet-50, which the statement allows in the bonus.

The four skeleton files were moved from the root into `src/` without any change. `load_data.py` keeps the dataset next to itself, so the data now goes to `src/data/`. The skeleton was committed as it came in `30756da`, and `git diff -M 30756da HEAD --stat -- '*.py'` shows the four files as pure renames.
