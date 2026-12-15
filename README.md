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
