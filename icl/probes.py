"""Linear probes: can the hidden function be read off the model's activations?"""
import torch


@torch.no_grad()
def fit_linear(features, targets, lam: float = 1e-3):
    """Ridge regression with an intercept. Returns a function that predicts targets."""
    mean_f, mean_t = features.mean(0), targets.mean(0)
    f, t = features - mean_f, targets - mean_t
    weights = torch.linalg.solve(f.T @ f + lam * len(f) * torch.eye(f.shape[1]), f.T @ t)
    return lambda new: (new - mean_f) @ weights + mean_t


def r_squared(pred, target):
    """Share of the variance of the targets that is explained, pooled over their coordinates."""
    return float(1.0 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())


@torch.no_grad()
def weight_probe(model, task, n: int, train_prompts: int = 4000, test_prompts: int = 2000, seed: int = 99, at: str = "inputs"):
    """For every layer and every position, fit a linear map from the residual
    stream to the hidden weight vector w on one set of prompts and score it on
    another. Returns r2[layer][position]; layer 0 is the embedding.

    at="inputs" reads the x tokens (where predictions are made);
    at="labels" reads the y tokens that follow them."""
    offset = {"inputs": 0, "labels": 1}[at]
    g = torch.Generator().manual_seed(seed)
    x_tr, y_tr, w_tr = task.sample(train_prompts, n, g)
    x_te, y_te, w_te = task.sample(test_prompts, n, g)
    states_tr, states_te = model.hidden_states(x_tr, y_tr), model.hidden_states(x_te, y_te)
    out = []
    for h_tr, h_te in zip(states_tr, states_te):
        row = []
        for i in range(n):
            probe = fit_linear(h_tr[:, 2 * i + offset], w_tr)
            row.append(r_squared(probe(h_te[:, 2 * i + offset]), w_te))
        out.append(row)
    return out


@torch.no_grad()
def attention_to_labels(model, task, n: int, prompts: int = 500, seed: int = 5):
    """For each layer: of the attention paid by x positions, the share that goes to y tokens."""
    x, y, _ = task.sample(prompts, n, torch.Generator().manual_seed(seed))
    tokens = model.interleave(x, y)
    h = model.read_in(tokens) + model.position[: tokens.shape[1]]
    shares = []
    for block in model.blocks:
        _, weights = block.attention(block.norm1(h), return_weights=True)
        from_x = weights[:, :, 2::2, :]                       # x positions after the first
        shares.append(float(from_x[..., 1::2].sum(-1).mean()))
        h = block(h)
    return shares
