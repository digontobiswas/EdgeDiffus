"""Entropic optimal transport between two small sets of trajectories.

Batched over scenes, uniform weights, log-domain iterations. The returned
value is the debiased Sinkhorn divergence

    S_eps(X, Y) = OT_eps(X, Y) - OT_eps(X, X) / 2 - OT_eps(Y, Y) / 2,

which is zero when the two sets coincide, so with paired noise it does not
push a student that already matches the teacher.

Potentials are found without autograd. The value is then written in primal
form, <P, C> + eps * KL(P | a x b), with the plan P held fixed; its gradient
with respect to the cost is exactly P, which is the gradient of OT_eps at
the Sinkhorn fixed point (envelope theorem).
"""
from __future__ import annotations

import math

import torch


def pairwise_traj_cost(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """x: [B, K, T, D], y: [B, M, T, D] -> [B, K, M], mean over T of squared distance."""
    diff = x[:, :, None] - y[:, None, :]
    return diff.pow(2).sum(-1).mean(-1)


def _potentials(cost: torch.Tensor, eps: float, iters: int, symmetric: bool):
    B, K, M = cost.shape
    log_a, log_b = -math.log(K), -math.log(M)
    c = cost.detach().float()
    f = torch.zeros(B, K, device=c.device)
    g = torch.zeros(B, M, device=c.device)
    for _ in range(iters):
        if symmetric:
            f = 0.5 * (f - eps * torch.logsumexp((f[:, None, :] - c) / eps + log_b, dim=2))
            g = f
        else:
            f = -eps * torch.logsumexp((g[:, None, :] - c) / eps + log_b, dim=2)
            g = -eps * torch.logsumexp((f[:, :, None] - c) / eps + log_a, dim=1)
    return f, g, log_a, log_b


def ot_eps(cost: torch.Tensor, eps: float, iters: int = 50, symmetric: bool = False) -> torch.Tensor:
    """Entropic OT value per batch element. cost: [B, K, M] (K == M if symmetric)."""
    with torch.no_grad():
        f, g, log_a, log_b = _potentials(cost, eps, iters, symmetric)
        log_p = (f[:, :, None] + g[:, None, :] - cost.detach().float()) / eps + log_a + log_b
        plan = log_p.exp()
        entropic = eps * (plan * (log_p - log_a - log_b)).sum(dim=(1, 2))
    return (plan * cost.float()).sum(dim=(1, 2)) + entropic


def sinkhorn_divergence(x: torch.Tensor, y: torch.Tensor, eps: float = 0.05,
                        iters: int = 50) -> torch.Tensor:
    """x: [B, K, T, D], y: [B, M, T, D] -> [B] debiased divergence."""
    cxy = pairwise_traj_cost(x, y)
    cxx = pairwise_traj_cost(x, x)
    cyy = pairwise_traj_cost(y, y)
    return ot_eps(cxy, eps, iters) - 0.5 * ot_eps(cxx, eps, iters, symmetric=True) \
        - 0.5 * ot_eps(cyy, eps, iters, symmetric=True)
