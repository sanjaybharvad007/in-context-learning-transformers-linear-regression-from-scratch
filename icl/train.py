"""Training: fresh prompts every step, squared error at every position."""
import time

import torch

from .model import Config, Transformer
