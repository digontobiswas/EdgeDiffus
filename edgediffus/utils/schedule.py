"""Learning-rate schedule: linear warm-up, cosine decay to ``final_ratio``."""
from __future__ import annotations

import math

import torch


def warmup_cosine(optimizer: torch.optim.Optimizer, warmup: int, total: int,
                  final_ratio: float = 0.05) -> torch.optim.lr_scheduler.LambdaLR:
    def f(it: int) -> float:
        if it < warmup:
            return (it + 1) / max(warmup, 1)
        progress = min((it - warmup) / max(total - warmup, 1), 1.0)
        return final_ratio + (1 - final_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)
