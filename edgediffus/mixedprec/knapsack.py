"""Multiple-choice knapsack: pick one option per layer, minimise total
sensitivity subject to total cost <= budget.

Dynamic programming on a discretised cost axis. Costs are rounded up to whole
units, which alone can make a budget equal to the cheapest configuration look
infeasible (each layer loses up to one unit). The axis therefore gets one unit
of slack per layer, every finishing cell is re-checked against the exact budget
with the true (unrounded) costs, and the all-cheapest configuration is the
fallback. So: any budget >= the cheapest configuration has a solution, and the
returned solution never exceeds the exact budget.
"""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np


def _trace(back: np.ndarray, costs: Sequence[Sequence[float]], end: int, unit: float) -> List[int]:
    n_groups = len(costs)
    choice = [0] * n_groups
    c = end
    for g in range(n_groups - 1, -1, -1):
        o = int(back[g, c])
        choice[g] = o
        c -= int(math.ceil(costs[g][o] / unit - 1e-9))
    return choice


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
    cap = resolution + n_groups                      # slack for the per-layer rounding
    INF = float("inf")
    dp = np.full(cap + 1, INF)
    dp[0] = 0.0
    back = np.zeros((n_groups, cap + 1), dtype=np.int32)
    for g in range(n_groups):
        new = np.full(cap + 1, INF)
        arg = np.zeros(cap + 1, dtype=np.int32)
        for o, (v, c) in enumerate(zip(values[g], costs[g])):
            ci = int(math.ceil(c / unit - 1e-9))
            if ci > cap:
                continue
            cand = np.full(cap + 1, INF)
            cand[ci:] = dp[: cap + 1 - ci] + v
            better = cand < new
            new[better] = cand[better]
            arg[better] = o
        dp = new
        back[g] = arg

    def exact(choice):
        return (sum(values[g][choice[g]] for g in range(n_groups)),
                sum(costs[g][choice[g]] for g in range(n_groups)))

    best = None
    for end in np.argsort(dp, kind="stable"):    # cheapest value first
        if not np.isfinite(dp[end]):
            break
        choice = _trace(back, costs, int(end), unit)
        v, c = exact(choice)
        if c <= budget * (1 + 1e-9):
            best = (choice, v, c)
            break
    cheapest = [int(np.argmin(c)) for c in costs]
    cv, cc = exact(cheapest)
    if best is None or cv < best[1]:
        best = (cheapest, cv, cc)
    return best[0], float(best[1]), float(best[2])
