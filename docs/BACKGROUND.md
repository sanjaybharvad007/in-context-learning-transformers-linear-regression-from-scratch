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
