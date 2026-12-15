# Design

## Tokens

Inputs and labels are separate tokens, as in Garg et al. A label is the vector `(y, 0, …, 0)`. Both go through the same linear read-in; position embeddings (even = input, odd = label) tell them apart. Predictions are read at input positions.

A consequence: the prediction for `yᵢ` is made at the token of `xᵢ`, *before* `yᵢ` appears, so the causal mask alone guarantees that no prediction sees its own label. A test checks this for every position.

## The model

Pre-layer-norm blocks: `h += attention(norm(h))`, `h += mlp(norm(h))`. Attention computes queries, keys and values with one linear layer, masks the future with `−∞` before the softmax, and has an output projection. The MLP is 4× wide with GELU. A final layer norm precedes the read-out. No dropout: the data are infinite.

## Training

- 64 fresh prompts per step.
- AdamW, learning rate 1e-3, 500 steps of linear warm-up, cosine decay to 10%.
- Gradient norm clipped at 1.
- Loss: mean squared error over all 12 positions, unnormalised. Its best possible value without noise is `(5+4+3+2+1)/12 = 1.25`.

## Curriculum

Progress `p` runs from 0 to 1 over the first half of training. Live dimensions `2 + p(d − 2)`, examples `4 + p(n − 4)`, both rounded. Coordinates beyond the live ones are zeroed in `x`, and `y` is recomputed.

## Baselines on prefixes

Each baseline is evaluated on every prefix of the prompt, so its output has the same shape and meaning as the transformer's: entry `i` uses examples `0 … i−1`. Entry 0 is always 0.

Gradient descent divides its step by the largest eigenvalue of `XᵀX/k` for the prefix, computed from the spectral norm of `X`.

## Agreement

"Distance" between two learners is the mean squared difference of their predictions on the same prompts, divided by `d`. It is in the same units as the error, so a distance much smaller than both errors means the two make the same mistakes.

## Probes

Ridge regression (penalty `1e-3 · n`) from the 64-dimensional residual stream at one position to the 5 entries of `w`, fitted on 4,000 prompts and scored by pooled R² on 1,000 others. Fitted separately for every layer and position.

## Parallelism

Models are trained two at a time in separate processes with one thread each.
