"""C1 losses: mode-preserving few-step distillation.

L_C1 = L_traj + lambda_ot * L_OT + lambda_c * L_cons

* L_traj : paired regression of the student's N_s-step sample g(z) onto the
           teacher's ODE sample f_ODE(z) from the same noise z.
* L_OT   : debiased Sinkhorn divergence between the K student samples and
           the K teacher samples of each scene (set level, ego trajectory),
           which is what keeps the driving modes.
* L_cons : trajectory consistency: from any intermediate state x_{t_n} on
           the teacher's ODE path, one student evaluation must land on the
           path's end point. This keeps the student's second step (which
           starts mid-path) on target.

All tensors here are normalised states [N, P, T, 4] unless noted.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch

from .sinkhorn import sinkhorn_divergence


def agent_weights(neighbor_current_mask: torch.Tensor, ego_weight: float,
                  neighbor_weight: float) -> torch.Tensor:
    """[N, P] weights: ego gets ego_weight, present neighbours neighbor_weight, absent 0."""
    n = neighbor_current_mask.shape[0]
    ego = torch.full((n, 1), float(ego_weight), device=neighbor_current_mask.device)
    nb = (~neighbor_current_mask).float() * float(neighbor_weight)
    return torch.cat([ego, nb], dim=1)


def traj_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor,
              kind: str = "l2") -> torch.Tensor:
    """pred/target [N, P, T, 4]; weights [N, P]. Mean over valid agents and time."""
    diff = pred - target
    if kind == "l2":          # Euclidean distance per point (the paper's ||.||)
        per_point = torch.sqrt(diff.pow(2).sum(-1) + 1e-8)
    elif kind == "mse":
        per_point = diff.pow(2).sum(-1)
    elif kind == "huber":
        per_point = torch.nn.functional.smooth_l1_loss(pred, target, reduction="none", beta=0.05).sum(-1)
    else:
        raise ValueError(f"unknown traj loss {kind}")
    per_agent = per_point.mean(-1)  # [N, P]
    return (per_agent * weights).sum() / weights.sum().clamp_min(1e-6)


def ot_loss(student_ego: torch.Tensor, teacher_ego: torch.Tensor, k: int, eps: float,
            iters: int) -> torch.Tensor:
    """student_ego/teacher_ego: [B*K, T, D] (scene-major). Returns mean divergence."""
    bk, T, D = student_ego.shape
    b = bk // k
    s = student_ego.reshape(b, k, T, D)
    t = teacher_ego.reshape(b, k, T, D)
    return sinkhorn_divergence(s, t, eps=eps, iters=iters).mean()


def c1_loss(student_x0: torch.Tensor, teacher_x0: torch.Tensor, weights: torch.Tensor, k: int,
            cfg: Dict, cons_pred: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """student_x0 / teacher_x0: [B*K, P, T, 4] normalised futures (no current slot)."""
    out: Dict[str, torch.Tensor] = {}
    out["traj"] = traj_loss(student_x0, teacher_x0, weights, cfg.get("traj_kind", "l2"))
    if cfg.get("lambda_ot", 0.0) > 0:
        dims = slice(0, 2) if cfg.get("ot_on_xy_only", True) else slice(0, 4)
        out["ot"] = ot_loss(student_x0[:, 0, :, dims], teacher_x0[:, 0, :, dims], k,
                            cfg.get("ot_eps", 0.05), cfg.get("ot_iters", 50))
    else:
        out["ot"] = torch.zeros((), device=student_x0.device)
    if cons_pred is not None and cfg.get("lambda_cons", 0.0) > 0:
        out["cons"] = traj_loss(cons_pred, teacher_x0, weights, cfg.get("traj_kind", "l2"))
    else:
        out["cons"] = torch.zeros((), device=student_x0.device)
    out["total"] = out["traj"] + cfg.get("lambda_ot", 0.0) * out["ot"] \
        + cfg.get("lambda_cons", 0.0) * out["cons"]
    return out
