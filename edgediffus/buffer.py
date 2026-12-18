"""Replay buffer of on-policy scenes for DAgger-style fine-tuning.

Stores prepared scenes ({"inputs", "raw", "gt"} with a leading batch dim) on
the CPU, one entry per scene, and serves random mini-batches in the same
format so they can be concatenated with fresh data.
"""
from __future__ import annotations

import random
from typing import Dict, List

import torch

PREP_KEYS = ("inputs", "raw", "gt")


class SceneBuffer:
    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.items: List[Dict[str, Dict[str, torch.Tensor]]] = []
        self.rng = random.Random(seed)
        self._next = 0

    def __len__(self) -> int:
        return len(self.items)

    def add(self, prep: Dict) -> None:
        B = prep["gt"]["ego_future"].shape[0]
        for b in range(B):
            item = {g: {k: v[b].detach().cpu() for k, v in prep[g].items() if torch.is_tensor(v)}
                    for g in PREP_KEYS}
            if len(self.items) < self.capacity:
                self.items.append(item)
            else:  # ring buffer: overwrite the oldest
                self.items[self._next] = item
                self._next = (self._next + 1) % self.capacity

    def sample(self, n: int, device: torch.device) -> Dict:
        picks = [self.rng.choice(self.items) for _ in range(n)]
        return {g: {k: torch.stack([p[g][k] for p in picks]).to(device) for k in picks[0][g]}
                for g in PREP_KEYS}


def concat_preps(a: Dict, b: Dict) -> Dict:
    out = {}
    for g in PREP_KEYS:
        out[g] = {k: torch.cat([a[g][k], b[g][k]], dim=0) for k in a[g] if k in b[g]}
    out["meta"] = a.get("meta", {})
    return out


def slice_prep(prep: Dict, n: int) -> Dict:
    out = {g: {k: v[:n] for k, v in prep[g].items() if torch.is_tensor(v)} for g in PREP_KEYS}
    out["meta"] = prep.get("meta", {})
    return out
