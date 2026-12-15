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
