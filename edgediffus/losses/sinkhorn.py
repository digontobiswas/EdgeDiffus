"""Entropic optimal transport between two small sets of trajectories.

Batched over scenes, uniform weights, log-domain iterations. The returned
value is the debiased Sinkhorn divergence

    S_eps(X, Y) = OT_eps(X, Y) - OT_eps(X, X) / 2 - OT_eps(Y, Y) / 2,

which is zero when the two sets coincide, so with paired noise it does not
push a student that already matches the teacher.

Ground cost between two trajectories (``cost``):
  "l2"  mean over waypoints of the Euclidean distance (the implementation plan)
  "sq"  mean over waypoints of the squared distance
With squared distance, eps must be much smaller for the divergence to see
modes a lane apart: at eps 0.05 (metres/20 units) it mostly compares set means.
One OTConfig (config block ``ot``) is shared by the C1 loss, the QAT
distribution term and the sinkhorn_to_ref validation metric.

Potentials are found without autograd. The value is then written in primal
form, <P, C> + eps * KL(P | a x b), with the plan P held fixed; its gradient
with respect to the cost is exactly P, which is the gradient of OT_eps at
the Sinkhorn fixed point (envelope theorem).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class OTConfig:
    cost: str = "l2"
    eps: float = 0.05
    iters: int = 50

    @classmethod
    def from_cfg(cls, cfg) -> "OTConfig":
        for sec in ("distill", "qat"):
            old = cfg.get(sec) or {}
            if "ot_eps" in old or "ot_iters" in old:
                raise ValueError(f"{sec}.ot_eps / {sec}.ot_iters were replaced by the shared 'ot' block "
                                 "(ot.cost, ot.eps, ot.iters), e.g. --set ot.eps=0.01")
        d = cfg.get("ot") or {}
        return cls(**{k: d[k] for k in ("cost", "eps", "iters") if k in d})


def pairwise_traj_cost(x: torch.Tensor, y: torch.Tensor, kind: str = "l2") -> torch.Tensor:
    """x: [B, K, T, D], y: [B, M, T, D] -> [B, K, M], mean over T of the per-waypoint
    Euclidean distance ("l2") or squared distance ("sq")."""
    sq = (x[:, :, None] - y[:, None, :]).pow(2).sum(-1)
    if kind == "l2":
        return torch.sqrt(sq + 1e-12).mean(-1)     # smooth at 0 (self-costs of the debiasing terms)
    if kind == "sq":
        return sq.mean(-1)
    raise ValueError(f"unknown OT cost {kind!r} (l2 | sq)")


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
                        iters: int = 50, cost: str = "l2") -> torch.Tensor:
    """x: [B, K, T, D], y: [B, M, T, D] -> [B] debiased divergence."""
    cxy = pairwise_traj_cost(x, y, cost)
    cxx = pairwise_traj_cost(x, x, cost)
    cyy = pairwise_traj_cost(y, y, cost)
    return ot_eps(cxy, eps, iters) - 0.5 * ot_eps(cxx, eps, iters, symmetric=True) \
        - 0.5 * ot_eps(cyy, eps, iters, symmetric=True)
