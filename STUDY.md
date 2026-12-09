# Study notes

What each part of our code does and why we built it that way, in plain words, so any of us can explain it in the discussion.

1. [Folder layout](#1-folder-layout)
2. [The MLP and the linear classifier](#2-the-mlp-and-the-linear-classifier)
3. [Saving results and mean ± std](#3-saving-results-and-mean--std)
4. [Shared training tools](#4-shared-training-tools)
5. [Training one classifier](#5-training-one-classifier)
6. [Scripts](#6-scripts)
7. [Learning-curve plots](#7-learning-curve-plots)
8. [Q2.1: choosing the learning rate and reporting the linear baseline](#8-q21-choosing-the-learning-rate-and-reporting-the-linear-baseline)
9. [Q2.2: choosing the training protocol](#9-q22-choosing-the-training-protocol)
10. [Q2.3: which design choices matter](#10-q23-which-design-choices-matter)
11. [Q2.4: what an MLP assumes about images](#11-q24-what-an-mlp-assumes-about-images)
12. [Q3.2: the captioner, chosen in 6 steps](#12-q32-the-captioner-chosen-in-6-steps)
13. [Common mistakes](#common-mistakes)
## 1. Folder layout

The skeleton files and our shared code live in `src/`, code for one part lives in `src/part2/` or `src/part3/`, and the scripts that produce report numbers live in `scripts/part2/` and `scripts/part3/`.

### Theory
- Python finds `import experiment` by searching a list of folders called `sys.path`. Every script adds `src/` to that list in its first lines, so it can import our code and the skeleton.
- An empty `__init__.py` makes `src/part2/` a package, so `from part2.models import MLP` works.
- Git only tracks files, never empty folders, so an empty folder gets an empty `.gitkeep` file until real files arrive.

### Decisions
- **The skeleton files moved to `src/` unchanged.** The statement says we must report any change to the skeleton. `git diff -M 30756da` shows them as renames with 100% similarity, which proves we didn't edit them. Turning `src/` into one package would have meant editing their imports.
- **The dataset is cached in `src/data/`.** `load_data.py` saves the data next to itself, so moving the file moved the cache. `.gitignore` keeps it out of git.
- **Results and figures are split by part** (`results/part2/`, `figures/part2/`), so each part's tables and plots are easy to find.

### Report text (Q2.4)
- **Weights:** one figure with the linear templates on top and the 16 most-changed MLP hidden units below (`q2_4_linear_templates.pdf`, `q2_4_mlp_units.pdf`, copied to the report's `figures/`). Nothing in an MLP pushes its weights to be smooth or local.
- **Shift:** a table of the best MLP's test accuracy for shifts of 0 to 32 pixels (zero-filled), which must match the left panel of `q2_5_shift.pdf`. Accuracy falls because each pixel position has its own weights, so the MLP is not translation equivariant.
- **Permutation:** 30.27 ± 0.81 test and 34.73 ± 0.23 val on permuted pixels vs 29.10 ± 1.06 and 34.27 ± 0.61 on the original, no difference beyond the seed std. Permuting the input by a matrix P is absorbed by W' = W P^T, so the MLP treats the image as an unordered set of numbers and has no spatial bias.

### Open issue: two versions of the "best MLP"
- `q2_2_mlp_search` (grid) gives 35.60 / 30.17 for depth 3, width 256, dropout 0.3. `q2_2_best` trains the identical config and gives 34.27 / 29.10 (the numbers in the Q2.5 table and the "original" row of Q2.4).
- Same config and seeds should give the same numbers on the same machine, so one of the two runs was probably trained on a different device or software version. A drift of about 1 point is within the seed std, but a grader may notice the mismatch.
- Fix: rerun `q2_2_best_mlp.py` on the RTX 5070 machine and check that it reproduces 35.60 / 30.17. Then cite one experiment for the MLP everywhere (Q2.2, Q2.3, Q2.4, Q2.5) and state the device.

### Where the checkpoints are
- Checkpoints are not committed, so the weight images and the shift table can only be produced on the machine that trained the models. `q2_4_mlp.py` skips them elsewhere. Retraining on another machine gives slightly different models, so the report should say so.

## 2. The MLP and the linear classifier

`src/part2/models.py` has the `MLP` class: an image goes in, 10 scores (one per class) come out, and the highest score is the prediction. `depth`, `width`, `activation` and `dropout` are configurable.

### Theory
- **Linear classifier (`depth=0`).** Each class has its own 12,288 weights, one per pixel value. A class's score is "multiply each pixel by its weight and add it all up". Tiny example with 4 pixels `[0.9, 0.1, 0.8, 0.2]` and cat weights `[1, -1, 1, -1]`: cat score = 0.9 − 0.1 + 0.8 − 0.2 = 1.4. Because there is one weight per pixel, a class's weights can be shown as a 64×64 picture, its "template" (Q2.4).
- **Activation (ReLU) between layers.** Without it, two layers collapse into one: "multiply by 2, then by 3" is just "multiply by 6". ReLU turns negative numbers into 0, which stops that collapse, so extra layers can learn more complex patterns.
- **Dropout.** During training, a random share of neurons (e.g. 20%) outputs 0 at every step, so the network can't depend on any single one. That reduces overfitting. It's off at test time.
- **No softmax at the end.** `cross_entropy` applies softmax itself, and for predicting we only need the biggest score, which softmax doesn't change.
- **Parameters.** A layer from `a` inputs to `b` outputs has `a × b` weights plus `b` biases. Linear model: 12,288 × 10 + 10 = 122,890. Almost all of an MLP's parameters sit in its first layer (12,288 × width), which is why a small CNN can have far fewer (Q2.5).

### Decisions
- **`depth=0` gives the linear model**, so Q2.1 and Q2.2 use the same class and the same training code. Hidden layers (`depth ≥ 1`) are for Q2.2 onwards.
- **The same width in every hidden layer.** That keeps the Q2.2 search small (depth × width). A list of different widths would be more flexible but much harder to search and report.
- **Models are built from a dict** (`build_model({"name": "mlp", "depth": 2, ...})`). The dict is saved in each result JSON, so the JSON alone can rebuild the model. `build_model` copies the dict first, because `pop("name")` would otherwise delete `"name"` from the config we save.
- **`MODELS`** maps a name to a class. Adding the CNN is one line.

## 3. Saving results and mean ± std

`src/results.py` decides where each run's files go, loads them back, and builds the "mean ± std over seeds" table.

### Theory
- **Seeds.** The seed fixes the random starting weights, the order of the training images and which neurons dropout switches off. Different seeds give slightly different accuracy (e.g. 30%, 32%, 31%), so one run can't tell a real improvement from luck. We use seeds 0, 1 and 2.
- **Mean ± std.** Mean = the average (31). Std = how far the runs typically are from the average (about 1). If model A gets 31 ± 1 and model B gets 31.5 ± 1, the difference is inside the noise. If B gets 36 ± 1, it's a real improvement. This is how Q2.3 is judged.
- **Dividing by n − 1.** This "sample" std gives a slightly larger, more honest spread when there are very few runs, like our 3. It's PyTorch's default. With a single run there is no spread to measure, so we return `nan`.

### Decisions
- **One JSON per run**, e.g. `results/part2/q2_1_lr_search/sgd_lr0.01__seed1.json`. Three people can add runs without editing each other's files.
- **JSONs are committed, checkpoints are not.** The statement forbids submitting model weights, and JSONs are tiny.
- **Statistics with torch**, because numpy is not allowed.
- **`best_run_name` picks a winner by mean validation accuracy**, never test, so every search script chooses the same way (see section 8).

## 4. Shared training tools

`src/experiment.py` has what every run needs in both parts: seeding, the data with its normalization statistics, and the optimizer and learning-rate schedule picked by name in a config.

### Theory
- **Normalization from the training set only.** Each colour channel is rescaled with `(pixel − mean) / std`, so values are centred around 0 with a spread of 1, which helps training. The mean and std come only from the training images. Validation and test stand in for "new images", so letting them shape the statistics would leak information from them.
- **Determinism.** `set_seed` makes the "random" numbers repeat, and `use_deterministic_algorithms(True)` forbids the few PyTorch operations that vary slightly between runs. Same seed + same machine = same numbers.
- **Optimizer.** After each batch: new weight = old weight − learning rate × gradient. SGD is exactly that. Momentum keeps part of the previous step. Adam adapts the step size for each weight. Weight decay pulls weights slightly towards 0 to reduce overfitting.
- **Learning rate and schedule.** The learning rate is the step size: too big jumps around, too small is slow. A schedule shrinks it during training. Cosine goes smoothly to 0 (0.1, 0.085, 0.05, 0.015 over 4 epochs), step drops it suddenly every few epochs, and none keeps it constant.

### Decisions
- **These live in `src/`, not `src/part2/`,** because Part 3 needs the same seeding, data and optimizers. Classification-only code goes in `src/part2/classify.py`.
- **`get_data` is cached**, so running 3 seeds loads the 100 MB dataset only once.
- **An unknown optimizer or schedule name stops the run**, so a typo can't silently train with something else.

## 5. Training one classifier

`src/part2/classify.py` takes a config and a seed, trains the model with the skeleton's `train()`, keeps the epoch with the best validation accuracy, tests it once, and saves the JSON and the weights. `run_seeds` repeats that for seeds 0, 1, 2.

### Theory
- **Train, validation, test.** Train = practice exercises (the model learns from them). Validation = the mock exam (we use it to choose the epoch, learning rate, depth...). Test = the real exam, taken once at the end. Choosing anything by test accuracy would make the test score dishonest.
- **One training step.** For each batch of 64 images: predict, measure the loss, compute the gradients, move the weights. One epoch = one pass over all 6,500 training images.
- **Cross-entropy.** It looks at the probability the model gives to the correct class. "Cat 0.9" when the answer is cat gives a small loss (0.1). "Cat 0.1" gives a big one (2.3).
- **Early stopping.** Validation accuracy usually rises, then stalls while training loss keeps falling: the model starts memorizing (overfitting). `patience=10` stops after 10 epochs without improvement, and `train()` puts back the weights of the best validation epoch. Those weights are the ones we test.
- **`predict`.** It takes the class with the highest score (`argmax`). `model.eval()` turns dropout off, and `@torch.no_grad()` skips the bookkeeping needed for gradients, because we're not training.

### Decisions
- **`DEFAULT_CONFIG`.** A config only lists what it changes, but the saved JSON holds the full config, so every run can be rerun exactly.
- **A misspelled config key stops the run.** Otherwise `lerning_rate` would be silently ignored and you'd train with the default without knowing.
- **The seed is set before the model is built**, so the starting weights depend on the seed.
- **The JSON stores the test predictions**, so the Q2.3 confusion matrix can be made from git without the weights.
- **`normalize` and `flip` are config options**, because input normalization and data augmentation are Q2.3 factors the statement suggests.

## 6. Scripts

Each file in `scripts/` picks a config and runs it, so every number in the report comes from a script anyone can rerun. `scripts/part2/dataset_stats.py` prints the Q2.1 data facts, `scripts/part2/example_linear.py` is a template experiment, and `scripts/aggregate.py` prints the mean ± std table of any experiment.

### Theory
- **`bincount`** counts how often each label from 0 to 9 appears: 650 per class in train and 100 in validation and test, so the classes are balanced. With 10 balanced classes, random guessing scores 10%.

### Decisions
- **`sys.path.insert(0, .../"src")` at the top of each script.** `parents[2]` climbs from `scripts/part2/` to the repo root (`parents[1]` for `scripts/aggregate.py`). Without it, Python can't find our modules.
- **`--quick`** runs 2 epochs with 1 seed to check the setup, and writes to a separate `_quick` experiment so it never overwrites real results.

## 7. Learning-curve plots

`src/plots.py` has `plot_learning_curves`, which draws the training loss (left) and the validation accuracy (right) per epoch for one configuration, one line per seed, with a dot on the epoch whose weights were kept. Figures go to `figures/`, as PDF for the report.

### Theory
- **Reading the two curves.** Training loss keeps going down for the whole run: the model keeps improving on the images it trains on. Validation accuracy rises for about 5 epochs and then goes flat and jumpy. When training keeps improving and validation doesn't, the model has started memorizing the training images (overfitting).
- **Lines of different lengths.** Early stopping ends each seed at a different epoch. With patience 10, a seed whose best epoch was 9 stops at 19.
- **The dot is partly luck.** Validation accuracy jumps by 1 to 2% between epochs, so the best epoch is the top of a noisy curve. That is one reason the test score ends up below the validation score.

### Decisions
- **One line per seed instead of an average.** The seeds stop at different epochs, so there is nothing clean to average after the first one stops, and three lines also show the noise.
- **The same colour for a seed in both plots**, so you can follow one run across them.
- **`plt.close(fig)`** frees the figure, so a script that draws many plots doesn't keep using more memory.

## 8. Q2.1: choosing the learning rate and reporting the linear baseline

`scripts/part2/q2_1_lr_search.py` trains the linear model with plain SGD at 6 learning rates (0.0001 to 0.03), 3 seeds each, and prints the winner on validation. `scripts/part2/q2_1_report.py` reads those results, prints the final numbers and saves `figures/part2/q2_1_linear_curves.pdf`. Result: lr = 0.0003, validation 32.07 ± 0.71%, test 26.93 ± 0.90% over seeds 0, 1, 2. Random guessing would get 10%.

### Theory
- **Learning rates spaced by about ×3.** A good learning rate could be 0.0001 or 0.01, which is 100 times apart. Evenly spaced values (0.01, 0.02, 0.03) would spend every try in one small region. Multiplying by about 3 each time covers a wide range in 6 runs.
- **Too big and too small.** At 0.01 and 0.03 the steps overshoot and accuracy stays around 25%. At 0.0001 it still reaches 31.5%, but its best epochs are 22, 38 and 30, so it is slow. 0.0003 has the best mean and gets there faster.
- **The winner should sit inside the range tried.** If the best had been 0.0001, the smallest value, we would need to try smaller ones before trusting it.
- **Differences inside the noise.** 0.0001, 0.0003 and 0.001 give 31.5, 32.1 and 31.6, each with a std of about 0.7. Those gaps are smaller than the spread between seeds, so the report should say the top three are about equal and 0.0003 was picked for its slightly higher mean.
- **Test below validation (27% vs 32%).** Both the epoch and the learning rate were chosen by looking at validation, so the validation score is the best of many tries and is a little optimistic. Test was never used to choose, so it is the honest number, and the report gives it as the result. Part of the gap may also come from the two sets simply containing different images.

### Decisions
- **Plain SGD without momentum.** Q2.1 asks for mini-batch SGD, the simplest optimizer.
- **50 epochs at most, patience 10.** Even the slowest learning rate found its best epoch before epoch 40.
- **3 seeds already in the search.** The linear model is fast (about 2 minutes for all 18 runs), and the seeds show how noisy the comparison is.
- **Search and report are separate scripts.** The search trains, and the report only reads JSONs, so changing the figure doesn't mean retraining.
- **`best_run_name` in `src/results.py`.** Both Q2.1 scripts need "the run with the best mean validation accuracy". With two copies of that code, fixing one could leave the scripts disagreeing about the winner. Silveira can reuse it for the MLP search.

## 9. Q2.2: choosing the training protocol

Before tuning the MLP's shape (depth, width, dropout), we fixed the training protocol: optimizer, learning rate, schedule, maximum epochs and patience. Every MLP and CNN run then uses it, so differences between models come from the models and not from how they were trained. We tried 3 candidates on one fixed MLP (depth 2, width 512, ReLU, dropout 0.2, 6,559,754 parameters) over seeds 0, 1, 2. Result, validation accuracy: Adam lr 1e-3 with cosine 34.83 ± 1.19%, Adam lr 3e-4 with cosine 34.70 ± 0.44%, Adam lr 1e-3 with no schedule 32.97 ± 0.15%. We chose **Adam, lr 1e-3, cosine, at most 50 epochs, patience 10, batch size 64, normalized inputs, no weight decay.**

### Theory
- **Why fix the protocol first.** If every model had its own optimizer and schedule, a better accuracy could mean a better model or just a better-tuned training run, and we couldn't tell which. A shared protocol makes the comparisons in Q2.2, Q2.3 and Q2.5 fair ("same budget for all runs", as the statement asks).
- **Why Adam for the MLP.** Adam adapts the step size of each weight, so it works with much less learning-rate tuning than plain SGD. The linear model in Q2.1 used plain SGD because that is what the question asks for. For the MLP we are free to choose.
- **Why a schedule helps.** With a constant learning rate, the weights keep bouncing around the best point. Cosine shrinks the learning rate smoothly to 0 over the 50 epochs, so the last epochs make small, careful steps. It only helps if training lasts long enough for the learning rate to come down.
- **Reading the table.**
  - Cosine vs none (34.8 vs 33.0): the gap of about 2 points is larger than the spread between seeds, so decaying the learning rate probably helps. It is a "likely", not a proof, because with seed 0 alone the gap looked like 2.8, which shows how noisy one seed is.
  - lr 1e-3 vs 3e-4 (34.8 ± 1.2 vs 34.7 ± 0.4): a tie, because the difference is far smaller than the spread.
- **Fast overfitting.** The best epochs are 29, 11, 11 for lr 1e-3 with cosine and 5, 5, 3 for lr 3e-4. The model reaches its best validation accuracy early and then starts memorizing: the training loss falls to about 0.5 while validation accuracy stays around 32-35%. A 6.5M-parameter network is very large for 6,500 images, almost all of it in the first layer (12,288 × 512). This is why the search that follows focuses on regularization (dropout, weight decay, flips) and not on the optimizer.
- **The MLP is only a little better than the linear model.** Validation 34.8% vs 32.1% for the linear baseline, and test 28.5% vs 26.9%. This is plausible: flat pixels of small, cluttered 64×64 images carry little structure that an MLP can use, which is the motivation for the CNN in Q2.5.

### Decisions
- **Chosen on validation only.** Lr 3e-4 has the best *test* accuracy (30.2%), but test was not used to choose. Validation cannot separate the two learning rates, so we kept 1e-3 as the tie-break. Switching because test looked better would make the test score dishonest.
- **First on seed 0, then on 3 seeds.** One seed is enough to check that training works (loss falls, accuracy beats the linear model, seconds per epoch). The decision itself needs 3 seeds, because the learning-rate comparison was inside the noise. The seed-0 runs get overwritten by the identical numbers of the 3-seed run, since the same seed on the same machine is deterministic.
- **Only 3 candidates.** The protocol should be sensible, not perfect. A larger search belongs to the MLP shape, which is the actual question of Q2.2.
- **Same protocol for the CNN.** Tommy's CNN reuses it, so the MLP vs CNN comparison in Q2.5 is not affected by different training settings.
- **Run on the RTX 5070** (about 0.4 s per epoch, float results can differ slightly from the CPU). The Q2.1 linear baseline was trained on a CPU, so the report states the device of each table, or the baseline is rerun on the GPU (about 2 minutes) for a like-for-like comparison.
- **Everything we tried is reported**, including the two candidates we did not choose, because the statement wants the search to be described.

## 10. Q2.3: which design choices matter

`scripts/part2/q2_3_ablation.py` takes the best MLP (depth 3, width 256, ReLU, dropout 0.3) and changes one factor at a time, with the same protocol and seeds 0, 1, 2. It writes to `part2/q2_3_ablation`. `scripts/part2/q2_3_confusion.py` reads the test predictions of the best MLP and draws the per-class accuracy and the confusion matrix (`figures/part2/q2_3_confusion.pdf`).

| Variant | Val acc (%) | Test acc (%) |
|---|---|---|
| baseline (Adam, no flips, normalized) | 35.60 ± 0.75 | 30.17 ± 0.06 |
| horizontal flips | 34.90 ± 0.40 | 30.23 ± 1.00 |
| AdamW, weight decay 0.01 | 34.20 ± 1.15 | 27.97 ± 1.17 |
| AdamW, weight decay 0.1 | 35.03 ± 0.93 | 28.60 ± 0.87 |
| raw [0, 1] pixels (no normalization) | 28.50 ± 0.79 | 25.90 ± 0.70 |

### Theory
- **One factor at a time.** Each variant differs from the baseline in a single setting. If two things changed at once, we couldn't say which one caused a difference.
- **What counts as a real difference.** A change matters only if it is larger than the spread between seeds (the std). Flips (-0.7 val) and weight decay (-0.6 to -1.4 val) are about the size of the std, so they are noise. Removing normalization costs 7.1 validation points, far more than any std, so it is real.
- **Why normalization matters.** Raw pixels in [0, 1] are all positive and not centred, so the first layer's inputs have a large common offset and the gradients are badly scaled. Training is slower (best epochs 23-30 vs 13-17) and ends lower.
- **Why flips and weight decay don't help here.** Dropout 0.3 and the narrow width already regularize the network. Our reading is that the limit is the information in flat pixels, not the amount of regularization. This is an interpretation, not something we tested.
- **Confusion matrix.** Entry (row = true class, column = predicted class) counts how often a class is predicted as another. Normalizing each row by its sum gives, per true class, the share predicted as each class, so the diagonal is the per-class accuracy.
- **Per-class results (3 seeds summed, 300 images per class).** Airplane is easiest (61.3%). Horse (9.3%) and dog (13.0%) are near chance (10%). The main confusions are dog -> cat (96 of 300), dog -> giraffe (74), motorcycle -> cat (56) and horse -> elephant (55). Confusions between unrelated objects suggest the MLP relies on colour and background more than on shape. We did not test this directly.

### Decisions
- **Baseline = the grid winner.** The ablation baseline reproduces the Q2.2 grid result (35.60 / 30.17), so the two tables agree.
- **Everything varied is reported**, including variants that did not help, because the statement wants the search described.
- **AdamW for weight decay.** In Adam, weight decay is mixed into the gradient and gets rescaled by the adaptive step size. AdamW applies it directly to the weights, which is what weight decay is meant to do.
- **Confusion matrix from stored predictions.** `classify.py` saves the test predictions in each JSON, so the script needs no checkpoints and runs on any machine.
- **Summed over seeds.** Adding the 3 confusion matrices gives 300 test images per class, so the percentages are less noisy than from one seed.
- **The confusion script reads `part2/q2_2_mlp_search`**, the grid run, not `part2/q2_2_best`. See the open issue in section 11.

## 11. Q2.4: what an MLP assumes about images

The helpers are in Tommy's `src/part2/inductive_biases.py`, shared with the CNN in Q2.5, and `"permute"` in the config turns the pixel shuffling on. `scripts/part2/q2_4_mlp.py` uses them for the MLP: it draws what the first layer learned, tests the best MLP (`part2/q2_2_best`) on shifted test images, and retrains it on shuffled pixels. Drawing the weights and the shift test need the checkpoints, so they only run on the machine that trained the model; the script skips them elsewhere. `q2_5_cnn.py` repeats the shift and permutation tests with the CNN and plots the shift curves of the linear model, the MLP and the CNN together.

### Theory
- **Inductive bias.** The assumptions a model makes before it sees any data. An MLP gives every pixel its own weight and treats the image as a list of 12,288 unrelated numbers: it doesn't know which pixels are neighbours. A CNN assumes that neighbouring pixels belong together and that a pattern means the same thing wherever it appears (Q1.1).
- **Shift test.** We move the test images right by 0 to 32 pixels and fill the empty strip with 0, the average colour after normalization. An object that moves lands on different weights, so a model that learned "this pixel matters" should lose accuracy.
- **Permutation test.** One fixed random order of the 4,096 pixel positions is applied to every image in train, validation and test. The three colour values of a pixel move together. The image looks like static to a person, but an MLP loses nothing it uses: every pixel still has its own weight, only in a different place. So an MLP retrained on permuted images should reach the same accuracy. A CNN should get much worse, because its filters read neighbours and the neighbours are now random pixels.
- **Mean and std don't change under the permutation.** The mean of a channel is an average over all its pixels, and the order of a list doesn't change its average, so the same normalization still applies.

### Results so far
- **Permutation (GPU, 3 seeds).** The best MLP gets 29.10 ± 1.06% test on normal images and 30.27 ± 0.81% on permuted ones, the same within the noise. The CNN drops from 63.83 ± 1.07% to 32.30 ± 0.44%, about what the MLP gets.
- **Linear templates (`figures/part2/q2_4_linear_templates.pdf`).** Raw weights look like noise, because the random starting weights are about 6 times larger than what SGD changed. After subtracting the starting weights, the templates show colour layouts: blue sky for airplane, green and brown ground for elephant and giraffe, warm indoor colours for cat. The models mostly recognise the background and the colours, not the shape of the object.
- **Shift.** In CPU test runs, accuracy fell only a little over the first 8 pixels (linear 26.9% to 24.2%) and kept falling up to 32 pixels. That follows from the templates: broad colour regions barely change when the image moves by an eighth of its width. The report uses the GPU curves from `q2_5_shift.pdf`.

### Decisions
- **Zeros in the empty strip.** It is the realistic version, like a camera that moved. `q2_5_cnn.py` also shows the circular shift, which matches Q1.1 exactly because nothing is lost.
- **Shifts of 0 to 32 pixels to the right.** Small shifts show that an MLP barely reacts to a nudge, and the big ones show the trend. The same list is used for every model, so the curves line up.
- **The permutation has its own seed (`"permute": 0`, a separate `torch.Generator`).** Every training seed, and the CNN, then sees exactly the same shuffle.
- **`permute_data` returns a copy.** `get_data` keeps one copy of the dataset in memory for the whole program. Shuffling that copy would silently shuffle every later run too.
- **We plot the learned change, not the raw weights.** Runs are deterministic, so `initial_model` (seed again, then build the model again) gives back the exact starting weights. A check on the linear model: the trained weights correlate 0.988 with them and 0.0 with the starting weights of another seed.
- **For the MLP we draw the 16 hidden units whose weights changed most.** With 256 units, the strongest ones are the most readable, and the first 16 would be an arbitrary choice.
- **The permuted run is a normal run** in `results/part2/q2_4_permuted/`, called `permuted_<run name>`. The script trains it only if it isn't there yet.

## 11. Q2.5 extra: circular padding

`q2_5_cnn.py` showed that the CNN loses only a little under a circular shift, but it still loses some (63.8% to 56.3% at 32 pixels). `scripts/part2/q2_5_circular.py` checks where that loss comes from: it retrains the chosen CNN (`cnn_32-64-128-256`, same config and seeds) with `padding_mode="circular"` (a new `CNN` argument, default `"zeros"`) and tests both on circularly shifted test images. Results in `results/part2/q2_5_cnn_circular/`.

### Theory
- **Circular padding.** The border is filled with the pixels of the opposite side instead of zeros, so the image behaves like a cylinder. Each convolution is then exactly the circulant matrix of Q1.1, and exactly equivariant to the cyclic shift.
- **What is left: the 2x2 max poolings.** With stride 2 a pooling is only equivariant to even shifts. After 3 poolings the network is exactly invariant only to shifts that are multiples of 8 pixels (8, 16, 24, 32). A quick check on an untrained network: the output changes by 1e-8 for a shift of 8 and by 3e-3 for a shift of 3.

### Results (RTX 3060 Ti, 3 seeds)
| padding | val acc (%) | test acc (%) | test, circular shift 8 / 16 / 32 px (%) |
|---|---|---|---|
| zeros (the one in the report) | 67.30 ± 0.70 | 64.33 ± 1.56 | 61.40 / 58.53 / 56.30 * |
| circular | 63.73 ± 1.14 | 58.97 ± 1.76 | 58.97 / 58.97 / 58.97 |

\* The zero-padding val/test accuracies are from the current `results/part2/q2_5_cnn_search/` (Simão's re-run). The shifted accuracies of that row come from Tommy's earlier run (63.83% unshifted), because they need the checkpoints of the run, which are not in the repo.

- **The theory holds.** With circular padding, shifts of 8, 16, 24 and 32 pixels give exactly the unshifted accuracy, std included. Other shifts (1, 3, 5, ...) only move it by about ±0.5 points, from the pooling.
- **But full invariance costs about 5 points.** Zero padding tells the network where the border is, which gives it position information, and in these photos position helps: the main object tends to be in the centre, sky at the top, ground at the bottom. Circular padding throws that away and also mixes unrelated left and right edges.
- **The two curves cross at about 16 pixels.** Real test images are not shifted, so the accuracy that matters is the unshifted one.

### Decisions
- **The report keeps the zero-padding CNN.** It was chosen on validation, and circular padding is worse there. This is an extra experiment that explains the shift curve, one sentence in the report.
- **Same config, seeds and protocol**, so the only difference between the two networks is the padding.
- **Shifts 0 to 8 one by one, then 12, 16, 24, 32**, to show the multiples-of-8 pattern.

## 12. Q3.2: the captioner, chosen in 6 steps

We started from a simple baseline and changed **one thing per step**, keeping the best option before moving on. Each option runs with seeds 0, 1, 2 and is compared on **validation only**. The scripts are `scripts/part3/q3_2_explore_<step>.py` and the results are in `results/part3/q3_2_explore_<step>/`. Steps 2 to 6 compare against the step-1 winner, so their reference row is `q3_2_explore_h0/linear_256_none`.

**Baseline:** the frozen Q2.5 CNN (`cnn_32-64-128-256`) → its 256 features f → LayerNorm → h_0 = LayerNorm(f) → GRU (1 layer, memory 256), embedding 256, dropout 0.3 → Linear 256 → 2184 words. Trained with teacher forcing and token-level cross-entropy, the Part 2 protocol (Adam 1e-3, cosine, 50 epochs, patience 10, batch 64), gradient clipping 5, and the epoch with the best val BLEU-4.

**Choice rule:** the best mean val BLEU-4. An option less than one std below the best is a tie; ties go to the lower val perplexity (if the gap is larger than the stds), then to fewer trained parameters, then to the reference.

### Results (RTX 3060 Ti, 3 seeds, validation)
| step | run | what it is | val BLEU-4 | val perplexity | trained params |
|---|---|---|---|---|---|
| 1. h_0 | `ln_256_none` | **baseline**: h_0 = LayerNorm(f) | 16.31 ± 0.37 | 11.76 ± 0.40 | 1,515,656 |
| | `linear_256_none` | h_0 = W LayerNorm(f) + b, 256 → 256 (**chosen: the final model**) | **17.16 ± 0.38** | 11.60 ± 0.10 | 1,581,448 |
| | `linear_512_none` | h_0 = W LayerNorm(f) + b, 256 → 512 (memory 512) | 16.62 ± 0.19 | 12.40 ± 0.10 | 2,994,312 |
| | `linear_256_tanh` | tanh(W LayerNorm(f) + b), 256 → 256 | 16.53 ± 0.04 | 11.43 ± 0.05 | 1,581,448 |
| | `linear_256_relu` | ReLU(W LayerNorm(f) + b), 256 → 256 | 16.66 ± 0.18 | 11.64 ± 0.18 | 1,581,448 |
| 2. image | `h0_and_every_step` | the image in h_0 and also at every step, next to the word embedding | 16.85 ± 0.53 | 11.78 ± 0.08 | 1,843,848 |
| 3. embedding | `embed_128` | embedding 128 | 16.88 ± 0.24 | 12.23 ± 0.41 | 1,203,592 |
| | `embed_512` | embedding 512 | 16.68 ± 0.28 | 11.77 ± 0.22 | 2,337,160 |
| 4. RNN | `lstm` | LSTM instead of GRU (c_0 = 0) | 16.10 ± 0.65 | 11.47 ± 0.34 | 1,713,032 |
| 5. dropout | `dropout_0.2` | dropout 0.2 | 16.96 ± 0.47 | 11.78 ± 0.20 | 1,581,448 |
| | `dropout_0.5` | dropout 0.5 | 16.88 ± 0.49 | 12.80 ± 1.89 | 1,581,448 |
| 6. encoder | `finetuned` | the CNN starts from Q2.5 and trains with the decoder | 17.13 ± 0.64 | 12.06 ± 0.24 | 1,969,864 |
| | `scratch` | the CNN starts from random weights and trains with the decoder | 16.23 ± 0.55 | 11.82 ± 0.07 | 1,969,864 |

- **Step 1:** the Linear helps (+0.85 over the baseline). Memory 256 beats 512, which overfits faster (best epochs 2, 2, 10). A function around h_0 (tanh, ReLU) does not help.
- **Steps 2 to 5:** no variant beats the reference. Four of them tie on BLEU-4 (the image at every step, embedding 128, dropout 0.2 and 0.5), but none wins the tie-break. The image at every step and embedding 128 have a clearly worse perplexity. Dropout 0.2 and 0.5 also tie on perplexity and have the same parameters, so the reference stays.
- **Step 6:** finetuned ties on BLEU-4 (17.13 vs 17.16) but has a worse perplexity (12.06 vs 11.60), so **frozen** stays. It is also simpler: 388,416 fewer trained parameters. From scratch is about 1 point worse. These are also the frozen vs jointly-trained runs of Q3.3(a)(ii).

### The final model on the test set
**Final model:** `q3_2_explore_h0/linear_256_none`. This is the frozen Q2.5 CNN → LayerNorm → h_0 = W LayerNorm(f) + b (256 → 256), with the image only in h_0, a GRU with memory 256, embedding 256 and dropout 0.3. It is the default of `DEFAULT_CONFIG` in `src/part3/caption.py`. Only this model is evaluated on test, by `scripts/part3/q3_2_captioner.py` (no training; it also makes `figures/part3/q3_2_curves.pdf` and `q3_2_examples.pdf`).

| | validation | test |
|---|---|---|
| BLEU-4 | 17.16 ± 0.38 | 15.29 ± 0.33 |
| perplexity | 11.60 ± 0.10 | 11.95 ± 0.04 |

### For Q3.3 and Q3.4
- The checkpoints are on Tommy's GPU PC, not in the repo.
- `q3_4_beam.py` already loads the final model.
- `q3_3_analysis.py` still saves to `part3/q3_2_captioner`, a folder that no longer exists. When you run it, it trains its runs from scratch with the final model. The MLP runs must be redone with this model, changing only the encoder.

## Common mistakes

- **Missing newline at the end of a file.** Git shows `\ No newline at end of file` in a diff. Fix it once in VS Code: open Settings (Ctrl + ,) and tick "Files: Insert Final Newline".
- **One blank line before a top-level `class` or `def`.** Python's style guide (PEP 8) uses two. Check that each top-level `class` or `def` has two blank lines above it.
- **Doing only part of a step that has several parts.** In 2c the new script was added but the function it imports was not, so it crashed with `ImportError: cannot import name ...`. When a step lists Part 1, 2, 3, tick them off one by one and run the test at the end.
- **A file in the wrong folder.** In 3a `inductive_bias.py` went into `scripts/part2/` instead of `src/part2/`, so importing it from `src/` code failed with `ModuleNotFoundError`. Code that other code imports goes in `src/`, files you run go in `scripts/`.

