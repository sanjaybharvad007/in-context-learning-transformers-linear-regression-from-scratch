"""Show the trained model learning one function from its prompt.

    python3 examples/in_context_demo.py
"""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from icl import baselines  # noqa: E402
from icl.model import Transformer  # noqa: E402
from icl.tasks import LinearRegression  # noqa: E402

model, _ = Transformer.load(ROOT / "results" / "checkpoints" / "main.pt")
x, y, w = LinearRegression(model.config.dim).sample(1, model.config.max_examples, torch.Generator().manual_seed(42))
with torch.no_grad():
    guess = model(x, y)[0]
ols = baselines.least_squares(x, y)[0]
print("hidden weights:", [round(v, 2) for v in w[0].tolist()])
print("\nexamples seen   true y   transformer   least squares")
for i in range(x.shape[1]):
    print(f"{i:13d}  {y[0, i]:7.2f}  {guess[i]:12.2f}  {ols[i]:14.2f}")
print("\nThe model's weights never change. Everything it knows about this function came from the prompt.")
