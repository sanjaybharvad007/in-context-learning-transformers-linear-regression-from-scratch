"""Train every model the experiments need and save them under results/checkpoints.

    python3 experiments/train_models.py            # about 35 minutes on two cores
    python3 experiments/train_models.py --quick    # tiny runs, for CI
    python3 experiments/train_models.py --only main noisy
"""
import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIM, EXAMPLES, NOISE = 5, 12, 0.5
POOLS = [4, 32, 256, 2048, 16384]

# name -> (task settings, model settings, steps, training settings)
RUNS = {
    "main": ({}, {"width": 64, "layers": 4}, 20000, {}),
    "noisy": ({"noise": NOISE}, {"width": 64, "layers": 4}, 20000, {}),
    "depth1": ({}, {"width": 64, "layers": 1}, 12000, {}),
    "depth2": ({}, {"width": 64, "layers": 2}, 12000, {}),
    "plain": ({}, {"width": 48, "layers": 3}, 10000, {}),
    "curriculum": ({}, {"width": 48, "layers": 3}, 10000, {"curriculum": True}),
    **{f"pool{m}": ({"noise": NOISE, "n_tasks": m}, {"width": 48, "layers": 3}, 10000, {}) for m in POOLS},
}
