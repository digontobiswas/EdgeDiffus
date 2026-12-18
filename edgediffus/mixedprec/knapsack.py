"""Multiple-choice knapsack: pick one option per layer, minimise total
sensitivity subject to total cost <= budget (dynamic programming on a
discretised cost axis; costs are rounded up, so the budget is never exceeded).
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


def solve_mckp(values: Sequence[Sequence[float]], costs: Sequence[Sequence[float]], budget: float,
               resolution: int = 4000) -> Tuple[List[int], float, float]:
    """values[g][o], costs[g][o] for group g option o. Returns (choice per group,
    total value, total cost). Raises if even the cheapest choice is over budget."""
    n_groups = len(values)
    if n_groups == 0:
        return [], 0.0, 0.0
    min_total = sum(min(c) for c in costs)
    if min_total > budget * (1 + 1e-9):
        raise ValueError(f"budget {budget:.4g} is below the cheapest configuration {min_total:.4g}")
    unit = budget / resolution
    INF = float("inf")
    dp = np.full(resolution + 1, INF)
    dp[0] = 0.0
    back = np.zeros((n_groups, resolution + 1), dtype=np.int32)
    for g in range(n_groups):
        new = np.full(resolution + 1, INF)
        arg = np.zeros(resolution + 1, dtype=np.int32)
        for o, (v, c) in enumerate(zip(values[g], costs[g])):
            ci = int(math.ceil(c / unit - 1e-9))
            if ci > resolution:
                continue
            cand = np.full(resolution + 1, INF)
            cand[ci:] = dp[: resolution + 1 - ci] + v
            better = cand < new
            new[better] = cand[better]
            arg[better] = o
        dp = new
        back[g] = arg
    end = int(np.argmin(dp))
    if not np.isfinite(dp[end]):
        raise ValueError("no feasible configuration at this resolution; increase resolution")
    choice = [0] * n_groups
    c = end
    for g in range(n_groups - 1, -1, -1):
        o = int(back[g, c])
        choice[g] = o
        c -= int(math.ceil(costs[g][o] / unit - 1e-9))
    total_v = sum(values[g][choice[g]] for g in range(n_groups))
    total_c = sum(costs[g][choice[g]] for g in range(n_groups))
    return choice, total_v, total_c
