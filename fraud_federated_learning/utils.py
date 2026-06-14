from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_seed(base_seed: int, label: str) -> int:
    offset = sum((index + 1) * ord(char) for index, char in enumerate(label))
    return int(base_seed + offset % 100_000)
