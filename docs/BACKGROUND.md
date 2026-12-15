# Background: what the best possible answers are

Throughout, `w ~ N(0, I)` in `d` dimensions, inputs `x ~ N(0, I)`, and `y = w·x + ε` with `ε ~ N(0, σ²)`.

## The error of answering zero

`E[y²] = E[(w·x)²] + σ² = d + σ²`. Reported errors are divided by `d`, so "learned nothing" is 1 (or `1 + σ²/d` with noise).

## Without noise: least squares

Given `k < d` examples, the examples determine the component of `w` in the span of `x₁ … x_k` and say nothing about the rest. The minimum-norm solution `ŵ = X⁺y` is the projection of `w` onto that span. A new input `x` is independent of it, so

    E[(w·x − ŵ·x)²] = E[‖w − ŵ‖²] = d − k

Divided by `d`: `(d − k)/d`. No predictor can do better, since the unseen component of `w` is independent of everything observed and has mean zero. From `k = d` on, the system has a unique solution almost surely and the error is 0.

## With noise: ridge regression

The posterior of `w` given the examples is normal with mean

    ŵ = (XᵀX + σ² I)⁻¹ Xᵀ y

which is ridge regression with penalty `σ²`. The posterior mean minimises expected squared error, so this is the best possible predictor. Its error never falls below the noise in the new label, `σ²` (0.05 after dividing by `d` for `σ = 0.5`, `d = 5`).

## Why least squares explodes at k = d under noise

With `k = d` the matrix `X` is square and least squares gives `ŵ = X⁻¹y = w + X⁻¹ε`. The error is `‖X⁻¹ε‖²`, which involves `1/s²` for the smallest singular value `s` of a random square matrix. That has no finite mean: square Gaussian matrices are nearly singular often enough. On either side of `k = d` the problem is better conditioned. This is the "double descent" peak.

## A finite pool of functions

If `w` is known to be one of `w₁ … w_M` with equal prior probability, the posterior after `k` examples is

    p(w_m | data) ∝ exp(−Σᵢ (yᵢ − w_m·xᵢ)² / 2σ²)

and the best prediction is the posterior-weighted average of `w_m·x`. On pool functions this beats ridge regression, because the prior is much sharper. On other functions it is badly wrong, because it insists on answering with a mixture of pool functions. A transformer trained on a small pool can minimise its training loss by implementing either this or ridge regression; which one it implements is the question of §5.5.

## One step of gradient descent

From `w = 0`, one step on the mean squared error of the examples gives

    ŵ = η · (1/k) Σ yᵢ xᵢ

In expectation `(1/k) Σ yᵢ xᵢ = (1/k) Σ xᵢ xᵢᵀ w → w`, so the estimate points the right way and is noisy. A single attention layer can compute exactly this when each token holds both `xᵢ` and `yᵢ`: the query `x` attends to each example with weight `x·xᵢ` and reads off `yᵢ`.
