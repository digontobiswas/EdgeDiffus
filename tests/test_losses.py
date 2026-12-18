import itertools
import math

import numpy as np
import torch

from edgediffus.losses.sinkhorn import sinkhorn_divergence
from edgediffus.mixedprec.knapsack import solve_mckp


def test_sinkhorn_zero_on_identical_sets_and_grows_with_shift():
    torch.manual_seed(0)
    x = torch.randn(3, 6, 20, 2)
    assert sinkhorn_divergence(x, x).abs().max() < 1e-3
    d1 = sinkhorn_divergence(x, x + 0.1).mean()
    d2 = sinkhorn_divergence(x, x + 0.5).mean()
    assert 0 < d1 < d2


def test_sinkhorn_penalises_mode_collapse():
    """A student that averages two driving modes is further from the teacher set
    than one that keeps both modes."""
    t = torch.linspace(0, 1, 20)
    left = torch.stack([t, t * 0.5], -1)
    right = torch.stack([t, -t * 0.5], -1)
    teacher = torch.stack([left] * 3 + [right] * 3)[None]
    keeps = teacher + 0.02 * torch.randn_like(teacher)
    collapsed = torch.stack([torch.stack([t, 0 * t], -1)] * 6)[None]
    assert sinkhorn_divergence(collapsed, teacher) > 5 * sinkhorn_divergence(keeps, teacher)


def test_sinkhorn_gradient_finite():
    x = torch.randn(2, 6, 10, 2, requires_grad=True)
    y = torch.randn(2, 6, 10, 2)
    sinkhorn_divergence(x, y).sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_knapsack_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        g, o = 4, 3
        values = rng.uniform(0, 1, (g, o)).tolist()
        costs = rng.uniform(1, 5, (g, o)).tolist()
        budget = float(np.sum(np.min(costs, 1)) + rng.uniform(0, 4))
        best = math.inf
        for combo in itertools.product(range(o), repeat=g):
            c = sum(costs[i][j] for i, j in enumerate(combo))
            if c <= budget:
                best = min(best, sum(values[i][j] for i, j in enumerate(combo)))
        choice, v, c = solve_mckp(values, costs, budget, resolution=20000)
        assert c <= budget + 1e-9
        assert v <= best + 0.02   # discretisation may cost a little optimality
