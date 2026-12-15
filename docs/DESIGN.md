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
