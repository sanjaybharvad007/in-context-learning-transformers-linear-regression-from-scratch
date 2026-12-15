# In-Context Learning in Transformers: Linear Regression Learned From the Prompt, From Scratch

**Small transformers trained to learn a new function from examples in their prompt, with no weight updates, compared position by position with least squares, ridge regression, gradient descent and nearest neighbours. Eleven models, seven experiments, and several results that did not match what I expected.**

![Error against number of examples in the prompt](results/figures/fig1_in_context_learning.png)

A language model can be shown a few examples of a task it was never trained on and then do the task. Its weights do not change; whatever "learning" happens, happens inside one forward pass. This is called in-context learning, and nobody fully understands it.

The standard way to study it is to shrink the problem until it can be measured exactly (Garg et al., 2022). Each prompt contains examples `(x₁, y₁), …, (xₙ, yₙ)` of one linear function `y = w·x`, with a different hidden `w` for every prompt. The transformer has to predict each `y` from the examples before it. For this problem the best possible answers are known in closed form, so the model can be compared with them directly.

This repository builds that study from nothing: the transformer (attention written out, no library layers), the prompt distributions, six classical learners, the training loop, the evaluations and linear probes. PyTorch is used for tensors and autograd only.

About 1,200 lines including 44 tests. The largest model has 202,049 parameters and trained in 19 minutes on a CPU.

| Question | Measured answer |
|---|---|
| Does the transformer learn in context? | Yes. With fewer examples than unknowns its error equals least squares to two decimals (0.81, 0.61, 0.41). After 11 examples it is 0.005, where guessing gives 1. |
| Does it find the *right* algorithm when labels are noisy? | Yes. It stays within 0.015 of the Bayes-optimal learner at every prompt length, including where least squares fails completely. |
| Has it learned regression, or its training distribution? | Its training distribution. Tripling the scale of the inputs raises its error 35-fold; least squares does not care. |
| How many different training functions does that take? | With 4 it memorises them. With 32 it is already closer to regression than to memorising. From 256 on, more functions change nothing. |
| How much depth? | One layer learns nothing useful. Two layers behave like a few steps of gradient descent. Four behave like least squares. |
| Is the hidden function stored in the activations? | Not linearly. A linear probe recovers at most 13% of `w` from a model whose predictions imply it knows `w` almost exactly. |

Everything is at toy scale: five dimensions, twelve examples, models of 50,000 to 200,000 parameters.

---

## Contents

1. [Summary of findings](#1-summary-of-findings)
2. [The setup](#2-the-setup)
3. [The learners it is compared with](#3-the-learners-it-is-compared-with)
4. [Models trained](#4-models-trained)
5. [Results](#5-results)
6. [What did not work](#6-what-did-not-work)
7. [Limitations](#7-limitations)
8. [Reproducing](#8-reproducing)
9. [Repository layout](#9-repository-layout)
10. [Testing](#10-testing)
11. [References](#11-references)

---

## 1. Summary of findings

| # | Finding | Section |
|---|---|---|
| 1 | **Below five examples the transformer and least squares are indistinguishable**: 0.807 / 0.605 / 0.408 against 0.806 / 0.603 / 0.405. Each is the unavoidable error of knowing `k` of 5 directions. | §5.1 |
| 2 | **At exactly five examples it is not exact.** Least squares solves the system (error 0); the transformer is at 0.081, then 0.031, 0.007, 0.005. It behaves like ridge regression with a small penalty, not like matrix inversion. | §5.1 |
| 3 | **With noisy labels it matches the Bayes-optimal learner**, and at five examples, where least squares has an error above 1,000, it has 0.284 against the optimum's 0.277. | §5.2 |
| 4 | **The algorithm depends on the training data.** The model trained without noise, shown noisy prompts, is 57% worse than the model trained with noise (0.447 against 0.284 at five examples). | §5.2 |
| 5 | **It does not extrapolate in scale.** Inputs three times larger: error 0.189 instead of 0.005. Changing the *shape* of the inputs (unequal variances, one orthant) costs little. | §5.3 |
| 6 | **One layer cannot do it** in this token format: its error never improves on what a single example gives (0.80). An input and its label are separate tokens, and a single layer has no second step in which to use a pair it has just assembled. | §5.4 |
| 7 | **Depth moves the model along a line of algorithms.** The 2-layer model's predictions are closest to five steps of gradient descent; the 4-layer model's are closest to least squares (distance 0.006). | §5.4 |
| 8 | **Memorising gives way to learning between 4 and 256 training functions.** With 4, the model matches an ideal memoriser on training functions (0.052 against 0.051) and is useless on new ones (1.34). With 256, its predictions on new functions are 5 times closer to ridge regression than to the memoriser. | §5.5 |
| 9 | **The weights are not linearly readable.** Probes at every layer and position recover 0% to 13% of `w` at input tokens and at most 25% at label tokens. | §5.6 |
| 10 | **Most of the remaining error is sensitivity to order.** Shuffling the examples changes the final prediction with variance 0.0044, when the total error is 0.0056. A true regression algorithm would not notice the order. | §5.6 |
| 11 | **A curriculum did not help** at this size: final error 0.058 with, 0.030 without. | §5.7 |

---

## 2. The setup

**A prompt.** Draw `w` with standard normal entries in 5 dimensions. Draw 12 inputs `x`, also standard normal. Set `y = w·x`, optionally plus noise. The prompt is the sequence

    x₁, y₁, x₂, y₂, …, x₁₂, y₁₂

of 24 tokens. Each `x` is a 5-vector; each `y` is written into the first coordinate of a 5-vector of zeros.

**The model.** A decoder-only transformer: a linear layer into the residual stream, learned position embeddings, blocks of causal self-attention and a 4×-wide MLP with pre-layer-norm, and a linear read-out. At the position of each `xᵢ` it outputs a prediction of `yᵢ`. The causal mask means that prediction can use `x₁, y₁, …, xᵢ₋₁, yᵢ₋₁, xᵢ` and nothing else.

**Training.** Every step draws 64 new prompts (new `w`, new `x`). The loss is the squared error at all 12 positions. No function is ever seen twice, so nothing can be memorised unless the pool of functions is deliberately made finite (§5.5). AdamW, learning rate 0.001 with warm-up and cosine decay, gradient clipping.

**Measuring.** Error is reported per position: entry `k` is the squared error of the prediction made after seeing `k` examples, averaged over 8,000 test prompts, and divided by 5, the error of always answering zero. So 1.0 means "learned nothing" and 0 means exact.

---

## 3. The learners it is compared with

All receive the same prefix of examples the transformer sees.

| Learner | What it does | Why it is here |
|---|---|---|
| Least squares | minimum-norm solution of the examples | optimal without noise; exact from 5 examples |
| Ridge regression | least squares with an L2 penalty | with penalty = noise variance, the Bayes-optimal predictor |
| 1 gradient step | `w = η · mean(yᵢ xᵢ)`, step size tuned | what the simplest attention mechanism can compute |
| 5 gradient steps | gradient descent from zero | a model partway between the two above |
| 3 nearest neighbours | average the labels of the 3 closest inputs | learning without assuming linearity |
| Ideal memoriser | posterior-weighted vote over a known finite set of functions | what a model that memorised its training functions should do |

Derivations of the optimality claims: [`docs/BACKGROUND.md`](docs/BACKGROUND.md).

---

## 4. Models trained

| Name | Layers | Width | Parameters | Steps | Trained on |
|---|---:|---:|---:|---:|---|
| main | 4 | 64 | 202,049 | 20,000 | noise-free functions |
| noisy | 4 | 64 | 202,049 | 20,000 | labels with noise 0.5 |
| depth1 | 1 | 64 | 52,097 | 12,000 | noise-free |
| depth2 | 2 | 64 | 102,081 | 12,000 | noise-free |
| pool4 … pool16384 | 3 | 48 | 86,401 | 10,000 | noisy, only 4 / 32 / 256 / 2,048 / 16,384 distinct functions |
| plain, curriculum | 3 | 48 | 86,401 | 10,000 | noise-free, without and with a curriculum |

All eleven checkpoints are in `results/checkpoints` (4.7 MB together), so every number below can be recomputed without retraining.

---

## 5. Results

Full tables: [`results/tables.md`](results/tables.md).

### 5.1 Learning a function from the prompt

The figure at the top. Error after seeing `k` examples:

| Learner | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Transformer | 1.015 | 0.807 | 0.605 | 0.408 | 0.221 | 0.081 | 0.031 | 0.007 | 0.005 |
| Least squares | 1.015 | 0.806 | 0.603 | 0.405 | 0.208 | 0.000 | 0.000 | 0.000 | 0.000 |
| Ridge, penalty 0.1 | 1.015 | 0.806 | 0.606 | 0.411 | 0.234 | 0.097 | 0.037 | 0.005 | 0.001 |
| 5 gradient steps | 1.015 | 0.806 | 0.628 | 0.482 | 0.373 | 0.306 | 0.238 | 0.167 | 0.103 |
| 1 gradient step | 1.015 | 1.353 | 0.832 | 0.691 | 0.583 | 0.550 | 0.517 | 0.473 | 0.457 |
| 3 nearest neighbours | 1.015 | 2.009 | 1.527 | 1.366 | 1.050 | 0.912 | 0.811 | 0.662 | 0.584 |

- **The straight line from 1.0 down to 0.2 is information, not skill.** With `k` examples in 5 dimensions, `k` directions of `w` are known and `5 − k` are not; the best possible error is `(5 − k)/5`. The transformer sits on that line.
- **The corner at five examples is where it falls short.** Exactly determined systems need exact arithmetic. The model's curve from there on is almost the curve of ridge regression with penalty 0.1: a smoothed solution.
- **It is far better than anything gradient-descent-like at this depth**: five full gradient steps are at 0.103 after 11 examples, the model at 0.005.

A run on one prompt, from `examples/in_context_demo.py`:

```
examples seen   true y   transformer   least squares
            5    -1.53         -1.32           -1.53
            8    -0.44         -0.46           -0.44
           11    -1.62         -1.68           -1.62
```

### 5.2 Noisy labels

![Noisy labels](results/figures/fig2_noisy_labels.png)

Labels now carry noise of standard deviation 0.5. Fitting the examples exactly is the wrong thing to do; the Bayes-optimal predictor is ridge regression with penalty 0.25.

| Learner | 0 | 2 | 4 | 5 | 6 | 8 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer trained with noise | 1.077 | 0.688 | 0.390 | 0.284 | 0.218 | 0.144 | 0.110 |
| Ridge (Bayes-optimal) | 1.075 | 0.685 | 0.383 | 0.277 | 0.208 | 0.137 | 0.095 |
| Least squares | 1.075 | 0.697 | 1.311 | 1,147 | 1.224 | 0.167 | 0.099 |
| Transformer trained without noise | 1.075 | 0.694 | 0.487 | 0.447 | 0.338 | 0.201 | 0.176 |

- **Least squares explodes at five examples.** A square system is solved exactly, noise included, and when the system is nearly singular the solution is enormous. This is the peak of "double descent".
- **The transformer has no such peak.** Nobody told it about ridge regression or the noise level. It was trained on noisy prompts with a squared-error loss, and the predictor that minimises that loss is the Bayes-optimal one. Its predictions differ from ridge regression's by 0.002 to 0.017 (mean squared, same units).
- **The noise-free model is in between**: no explosion, but clearly worse than the model trained for the job. What a transformer does in context is a property of its training distribution.

### 5.3 Prompts unlike the training prompts

![Distribution shift](results/figures/fig3_distribution_shift.png)

The main model, after 11 examples. Each row is divided by its own "answer zero" error, so rows are comparable. Least squares is exact in every row.

| Prompt distribution | Transformer | 3 nearest neighbours |
|---|---:|---:|
| As trained | 0.005 | 0.57 |
| Inputs × 0.5 | 0.009 | 0.57 |
| Inputs × 2 | 0.043 | 0.57 |
| Inputs × 3 | 0.189 | 0.57 |
| Weights × 0.5 | 0.009 | 0.57 |
| Weights × 2 | 0.025 | 0.57 |
| Weights × 3 | 0.115 | 0.57 |
| Unequal input variances | 0.013 | 0.42 |
| All inputs in one orthant | 0.011 | 0.21 |

Linear regression is scale-free: double the inputs and the same algorithm gives the same relative error. The transformer's version is not. It has learned a procedure that works for numbers of the size it saw. Changes that keep the scale and alter the geometry are handled two to three times worse than the training distribution, which is still good.

### 5.4 Depth

![Depth](results/figures/fig4_depth.png)

| Model | 1 seen | 3 | 5 | 8 | 11 | Nearest learner (distance) |
|---|---:|---:|---:|---:|---:|---|
| 1 layer | 0.811 | 0.823 | 0.806 | 0.791 | 0.805 | 1 gradient step (0.232) |
| 2 layers | 0.811 | 0.469 | 0.284 | 0.151 | 0.123 | 5 gradient steps (0.072) |
| 4 layers | 0.807 | 0.408 | 0.081 | 0.007 | 0.005 | least squares (0.006) |

- **One layer learns to use one example and stops.** Theory says a single attention layer can implement one step of gradient descent, which would reach 0.457. That result assumes each token carries an input *and* its label. Here they are separate tokens: attention must first move `yᵢ` next to `xᵢ`, and a second layer must then use the pair. With one layer there is no second step.
- **Two layers land near gradient descent, four near least squares.** "Distance" is the mean squared difference between the model's predictions and the other learner's, over the last four positions. The 2-layer model is nearly twice as close to five gradient steps as to least squares; the 4-layer model is 20 times closer to least squares than to five gradient steps.

Training-loss curves by depth are in the left panel of the figure in §5.7.

### 5.5 How many training functions?

![Task diversity](results/figures/fig5_task_diversity.png)

So far every training prompt had a new `w`. Now `w` is drawn from a fixed pool. With a small pool the cheapest way to lower the loss is to memorise it. Labels are noisy, so "ridge" is the best possible on new functions and "ideal memoriser" the best possible on pool functions. Error at 8 to 11 examples:

| Pool size | New functions: transformer | ridge | memoriser | Pool functions: transformer | memoriser | Distance to ridge | to memoriser |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 1.343 | 0.113 | 1.479 | 0.052 | 0.051 | 1.247 | 0.372 |
| 32 | 0.250 | 0.113 | 0.599 | 0.127 | 0.052 | 0.135 | 0.333 |
| 256 | 0.154 | 0.113 | 0.347 | 0.150 | 0.059 | 0.042 | 0.204 |
| 2,048 | 0.150 | 0.113 | 0.204 | 0.146 | 0.077 | 0.038 | 0.100 |
| 16,384 | 0.149 | 0.113 | 0.140 | 0.145 | 0.100 | 0.038 | 0.054 |

- **Pool of 4: a lookup table.** On its four functions the model is as good as the ideal memoriser. On a new function it is worse than answering zero, because it confidently picks one of the four.
- **Pool of 32: already mostly regression.** It gives up accuracy on its own training functions (0.127, where memorising would give 0.052) and is 2.4 times better than the memoriser on new ones. With 86,401 parameters it could have stored 32 vectors of 5 numbers many times over. It did not.
- **Pool of 256 and beyond: no further change.** The model's behaviour on new functions is the same whether it saw 256 or 16,384.
- **These small models stop at 0.15, not at ridge's 0.113.** They have 3 layers and 10,000 steps; the gap is the model, not the data.

### 5.6 Inside the model

![Linear probes](results/figures/fig6_probe.png)

**Probes.** For every layer and position, fit a linear map from the residual stream to `w` on 4,000 prompts and test it on 1,000 others.

| Read at | Best layer | 1 seen | 5 seen | 8 seen | 11 seen |
|---|---|---:|---:|---:|---:|
| Input tokens | after layer 4 | 0.02 | 0.06 | 0.12 | 0.12 |
| Label tokens | after layer 4 | 0.12 | 0.09 | 0.12 | 0.25 |
| What least squares knows | | 0.21 | 1.00 | 1.00 | 1.00 |

The model predicts `w·x` to within 0.5% after 11 examples, which requires knowing `w`, and a linear probe finds almost none of it. Either `w` is stored non-linearly, or it is never assembled at one position at all and the prediction is computed by attention across the examples each time. This experiment cannot tell which.

**Attention.** In layer 2, inputs give 67% of their attention to label tokens; in the other layers about half (which is the share of label tokens in the sequence, so no preference).

**Order.** Shuffling the 11 examples before the final input changes the prediction with variance 0.0044; the error is 0.0056. So about four fifths of what separates the model from an exact solver is that it treats the examples as a sequence, not a set.

**One wrong label.** Replace one label by 10. Least squares: error 1.94. Transformer: 0.77. Both are ruined; the transformer less so, which fits the picture of a regularised solver.

### 5.7 Training

![Training curves](results/figures/fig7_training.png)

- **Depth changes how far training gets**, not just how fast: one layer plateaus at 4.1, two at 1.9, four at 1.32 (least squares would average 1.25 over the 12 positions).
- **Curriculum.** Starting with 2 live dimensions and 4 examples and growing both over the first half of training gave a lower loss early (the problem is easier) and no advantage at the end: error after 11 examples 0.058 against 0.030 without it. Garg et al. found a curriculum important for 20 dimensions and much larger models. At 5 dimensions there is no plateau to escape.

---

## 6. What did not work

- **The probe found nothing.** I expected to show `w` appearing layer by layer. The result is the opposite and is reported as such (§5.6). I also tried reading at label tokens instead of input tokens; slightly more, still little.
- **The 1-layer model was supposed to reproduce one step of gradient descent**, following the theory. It did not get close (0.80 against 0.457), and the reason is the token format, not the training (§5.4).
- **The curriculum did not help** (§5.7).
- **My gradient-descent baseline diverged.** With a fixed step size, five steps on a single example gave an error of 21,959: one example has a large top eigenvalue and the iteration blew up. The step is now divided by the largest eigenvalue of each prefix, and a test checks it cannot diverge.
- **A test of "training reduces the loss" failed** at 300 steps: the loss sits near its starting value for hundreds of steps before moving. The test now trains for 1,000.
- **I slowed my own training.** Running the test suite while two models trained oversubscribed the two cores; a 17-second suite did not finish in 10 minutes and the main models took 19 minutes instead of about 12. Training times in this README are therefore pessimistic.
- **The first plan was 8 dimensions and 24 examples.** At 83 ms per step on this CPU, eleven models would have taken hours. Everything was scaled to 5 dimensions and 12 examples.

---

## 7. Limitations

- **Toy scale.** Five dimensions, twelve examples, at most 202,049 parameters and 20,000 steps. The original study used 20 dimensions and models 100 times larger. The transition points here (pool size, depth) will not be the same at scale.
- **One training run per configuration.** No repeated seeds, so differences such as curriculum against none (0.058 against 0.030) are single observations.
- **One function class.** Linear functions only; no sparse linear, decision-tree or neural-network function classes.
- **Under-trained small models.** The 3-layer pool models stop at 0.15 where 0.113 is possible; conclusions about them are about direction, not level.
- **Probing is linear and at single positions.** A negative result from a linear probe does not show the information is absent.
- **No causal analysis.** Nothing here ablates or patches heads; "behaves like ridge regression" is a statement about outputs, not mechanism.
- **Distance to an algorithm is not identity with it.** A model can match a learner's predictions on this distribution and differ elsewhere, as §5.3 shows.
- **Nothing here is about language models directly.** It is a controlled analogue.

---

## 8. Reproducing

Requirements: Python 3.10 or later, PyTorch (CPU is enough), NumPy, Matplotlib, pytest.

```bash
pip install -r requirements.txt
python3 -m pytest -q                      # 44 tests, about 20 seconds
python3 experiments/run_all.py            # evaluates the saved models, about 1 minute
python3 scripts/report.py
python3 examples/in_context_demo.py

python3 experiments/train_models.py       # optional: retrain all eleven, about 35 minutes on two cores
```

Evaluation is seeded and reproduces exactly from the saved checkpoints. Retraining will give slightly different models on different hardware or PyTorch versions.

---

## 9. Repository layout

```
icl/
  tasks.py       prompt distributions, task pools, distribution shifts
  model.py       the transformer, attention written out
  train.py       training loop with optional curriculum
  baselines.py   least squares, ridge, gradient descent, nearest neighbours, ideal memoriser
  evaluate.py    error curves, agreement between learners, order and outlier tests
  probes.py      linear probes and attention statistics
experiments/
  train_models.py  trains the eleven models
  run_all.py       all evaluations
scripts/
  report.py      figures and tables
examples/        a short demonstration
tests/           44 tests
results/
  checkpoints/   the trained models
  figures/, tables.md, results.json
docs/
  BACKGROUND.md      why each baseline is optimal where it is
  DESIGN.md          implementation notes
  EXPERIMENT_LOG.md  what was tried, in order
```

---

## 10. Testing

- **Causality**: for every position, changing that example's label or any later token leaves the prediction unchanged; changing an earlier label changes it. The same test is applied to every baseline.
- **Attention** equals PyTorch's `scaled_dot_product_attention` with a causal mask; attention weights sum to one and are zero above the diagonal.
- **Parameter count** equals a hand count.
- **Least squares** is exact from 5 noise-free examples, and before that its error is `(5 − k)/5` within 0.04.
- **Ridge** equals its closed form; with the penalty set to the noise variance it beats four other penalties and least squares.
- **Least squares under noise** peaks at 5 examples.
- **Gradient descent**: one unnormalised step equals scaled averaging; many steps converge to least squares; the normalised version never diverges, even with inputs four times larger.
- **Ideal memoriser**: reaches the noise floor on pool functions and is wrong on others.
- **Tasks**: moments of inputs, weights and noise; pools are fixed by their seed; each shift does what it says.
- **Probes**: a linear map is recovered exactly; nothing can be read at the first token or from the embedding.
- **Training**: the loss falls; the same seed gives the same run; a curriculum starts from a lower loss.
- **Pipeline**: every configured model trains and evaluates end to end at toy size; values that do not depend on the model (least squares, the noise floor) come out right; the shipped checkpoints match the configuration.

---

## 11. References

- Garg, Tsipras, Liang, Valiant. *What Can Transformers Learn In-Context? A Case Study of Simple Function Classes.* NeurIPS 2022.
- Akyürek, Schuurmans, Andreas, Ma, Zhou. *What Learning Algorithm Is In-Context Learning? Investigations with Linear Models.* ICLR 2023.
- von Oswald, Niklasson, Randazzo, Sacramento, Mordvintsev, Zhmoginov, Vladymyrov. *Transformers Learn In-Context by Gradient Descent.* ICML 2023.
- Raventós, Paul, Chen, Ganguli. *Pretraining Task Diversity and the Emergence of Non-Bayesian In-Context Learning for Regression.* NeurIPS 2023.
- Bai, Chen, Wang, Xiong, Mei. *Transformers as Statisticians: Provable In-Context Learning with In-Context Algorithm Selection.* NeurIPS 2023.
- Belkin, Hsu, Ma, Mandal. *Reconciling Modern Machine-Learning Practice and the Classical Bias-Variance Trade-off.* PNAS 2019. (Double descent.)
- Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.
- Brown et al. *Language Models are Few-Shot Learners.* NeurIPS 2020.

## Licence

MIT. See [LICENSE](LICENSE).
