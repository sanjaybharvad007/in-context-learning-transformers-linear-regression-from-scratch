"""Training: fresh prompts every step, squared error at every position."""
import time

import torch

from .model import Config, Transformer


def train(task, config: Config, steps: int, batch: int = 64, lr: float = 1e-3, seed: int = 0, curriculum: bool = False,
          log_every: int = 500, verbose: bool = False):
    """Returns (model, log). log is a list of {step, loss, seconds}.

    With curriculum=True, prompts start short and in a low-dimensional
    subspace and grow to full size over the first half of training.
    """
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
    model = Transformer(config)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup = min(500, steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * (0.1 + 0.9 * 0.5 * (1 + torch.cos(torch.tensor(3.14159265 * s / steps)).item())))
    log, running, t0 = [], 0.0, time.time()
    for step in range(1, steps + 1):
        n, live = config.max_examples, config.dim
        if curriculum:
            progress = min(1.0, step / (0.5 * steps))
            live = max(2, round(2 + progress * (config.dim - 2)))
            n = max(4, round(4 + progress * (config.max_examples - 4)))
        x, y, w = task.sample(batch, n, g)
        if live < config.dim:                         # confine the problem to the first `live` coordinates
            x = x.clone()
            x[..., live:] = 0.0
            y = torch.einsum("bnd,bd->bn", x, w)
        loss = ((model(x, y) - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % log_every == 0 or step == steps:
            k = log_every if step % log_every == 0 else step % log_every
            log.append({"step": step, "loss": running / k, "seconds": time.time() - t0})
            if verbose:
                print(f"step {step:6d}  loss {running / k:.4f}  {time.time() - t0:.0f} s", flush=True)
            running = 0.0
    return model.eval(), log
