import itertools
import math

import numpy as np
import torch

from edgediffus.losses.sinkhorn import OTConfig, pairwise_traj_cost, sinkhorn_divergence
from edgediffus.mixedprec.knapsack import solve_mckp


def test_sinkhorn_zero_on_identical_sets_and_grows_with_shift():
    torch.manual_seed(0)
    x = torch.randn(3, 6, 20, 2)
    assert sinkhorn_divergence(x, x).abs().max() < 1e-3
    d1 = sinkhorn_divergence(x, x + 0.1).mean()
    d2 = sinkhorn_divergence(x, x + 0.5).mean()
    assert 0 < d1 < d2


def _collapse_case(lateral_m):
    """Teacher: 3 plans ending lateral_m to the left, 3 to the right (40 m ahead,
    80 waypoints); student: all 6 collapsed onto their mean. Planner units (m / 20)."""
    t = torch.linspace(0, 1, 80, dtype=torch.float64)
    plan = lambda y: torch.stack([40 * t, y * t ** 2], -1) / 20.0
    teacher = torch.stack([plan(lateral_m)] * 3 + [plan(-lateral_m)] * 3)[None]
    collapsed = torch.stack([plan(0.0)] * 6)[None]
    return collapsed, teacher


def _exact_ot(x, y, cost):
    c = pairwise_traj_cost(x, y, cost)[0]
    k = c.shape[0]
    return min(sum(c[i, p[i]] for i in range(k)) for p in itertools.permutations(range(k))).item() / k


def test_sinkhorn_sees_collapse_of_modes_one_lane_apart():
    """The divergence must recover most of the true transport cost when modes end
    one lane (3.5 m) or half a lane apart, with the default cost and eps."""
    ot = OTConfig()
    for lateral, need in ((3.5, 0.6), (1.75, 0.5)):
        x, y = _collapse_case(lateral)
        got = sinkhorn_divergence(x, y, eps=ot.eps, iters=200, cost=ot.cost).item()
        assert got / _exact_ot(x, y, ot.cost) > need, (lateral, got)


def test_squared_cost_at_same_eps_is_blind_to_lane_level_collapse():
    """Documents issue 5 of the code review: squared distance with eps 0.05 sees
    only a few percent of the collapse at half a lane."""
    x, y = _collapse_case(1.75)
    got = sinkhorn_divergence(x, y, eps=0.05, iters=200, cost="sq").item()
    assert got / _exact_ot(x, y, "sq") < 0.1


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


def test_knapsack_budget_equal_to_cheapest_configuration_is_feasible():
    """Code review issue 2: per-layer rounding used to make this budget infeasible."""
    rng = np.random.default_rng(1)
    costs = rng.uniform(1, 9, (150, 3)).tolist()
    values = rng.uniform(0, 1, (150, 3)).tolist()
    cheapest = float(np.sum(np.min(costs, 1)))
    choice, v, c = solve_mckp(values, costs, cheapest, resolution=4000)
    assert c <= cheapest * (1 + 1e-9)
    assert choice == [int(np.argmin(row)) for row in costs]
    _, _, c2 = solve_mckp(values, costs, 1.25 * cheapest, resolution=4000)
    assert 0.97 * 1.25 * cheapest <= c2 <= 1.25 * cheapest * (1 + 1e-9)


def test_allocation_keeps_fp_layers_at_full_precision_within_budget():
    from edgediffus.mixedprec.cost import config_cost
    from edgediffus.mixedprec.sensitivity import allocate_bits
    from edgediffus.quant.convert import FULL_PRECISION
    table = {n: {"in": 64, "out": 64, "params": 64 * 64, "rank": 0, "rows": [1.0, 1.0]}
             for n in ("enc.pos_emb", "dit.blocks.0.fc1", "dit.blocks.0.fc2", "dit.final_layer.proj")}
    sens = {n: {"w": {"4": 1.0, "8": 0.1}, "w_mse": {"4": 1.0, "8": 0.1},
                "a": [{"4": 1.0, "8": 0.1}] * 2, "a_mse": [{"4": 1.0, "8": 0.1}] * 2}
            for n in ("dit.blocks.0.fc1", "dit.blocks.0.fc2")}
    keep = ["*_emb", "*.final_layer.*"]
    ref = {n: ({"w": FULL_PRECISION, "a": [FULL_PRECISION] * 2} if n in ("enc.pos_emb", "dit.final_layer.proj")
               else {"w": 4, "a": [8, 8]}) for n in table}
    budget = config_cost(table, ref, "bops")
    alloc = allocate_bits(sens, table, [4, 8, 16], [4, 8, 16], budget, "bops", "safety", 2000, keep_fp=keep)
    assert alloc["bits"]["enc.pos_emb"]["w"] == FULL_PRECISION
    assert alloc["bits"]["dit.final_layer.proj"]["a"] == [FULL_PRECISION] * 2
    assert abs(config_cost(table, alloc["bits"], "bops") - alloc["cost"]) < 1e-6 * budget
    assert alloc["cost"] <= budget * (1 + 1e-9)


def test_network_calls_and_resume_seed():
    from edgediffus.sampling import SamplerSpec
    from edgediffus.utils.common import resume_seed
    assert SamplerSpec.teacher(10).network_calls == 11
    assert SamplerSpec.teacher(1).network_calls == 2
    assert SamplerSpec.student(2).network_calls == 2
    assert resume_seed(0, 0) == 0 and resume_seed(0, 287) != 0 and resume_seed(0, 287) == resume_seed(0, 287)
