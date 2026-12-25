"""Open-loop planning, multi-modality and safety metrics.

Shapes: samples [B, K, T, 2] (ego x, y in metres), gt [B, T, 2].

  minADE@K / minFDE@K   best-of-K displacement to the logged trajectory
  coverage@K            share of scenes whose best-of-K final error <= thr
  mode_count            number of distinct endpoint clusters among K samples
  diversity             mean pairwise ADE between the K samples
  sinkhorn_to_ref       debiased Sinkhorn divergence to a reference set
                        (e.g. student vs teacher samples from paired noise)
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Optional

import torch

from .losses.sinkhorn import OTConfig, sinkhorn_divergence


def ade_fde(samples: torch.Tensor, gt: torch.Tensor):
    d = (samples - gt[:, None]).norm(dim=-1)  # [B, K, T]
    return d.mean(-1), d[..., -1]


def mode_count(samples: torch.Tensor, radius: float) -> torch.Tensor:
    """Greedy clustering of endpoints; returns [B] cluster counts."""
    ends = samples[:, :, -1]                    # [B, K, 2]
    B, K, _ = ends.shape
    counts = torch.zeros(B, device=samples.device)
    for b in range(B):
        remaining = torch.ones(K, dtype=torch.bool, device=samples.device)
        n = 0
        while remaining.any():
            i = int(torch.nonzero(remaining)[0])
            close = (ends[b] - ends[b, i]).norm(dim=-1) <= radius
            remaining &= ~close
            n += 1
        counts[b] = n
    return counts


def pairwise_diversity(samples: torch.Tensor) -> torch.Tensor:
    B, K, T, _ = samples.shape
    if K < 2:
        return torch.zeros(B, device=samples.device)
    d = (samples[:, :, None] - samples[:, None]).norm(dim=-1).mean(-1)  # [B, K, K]
    return d.sum(dim=(1, 2)) / (K * (K - 1))


def multimodal_metrics(samples: torch.Tensor, gt: torch.Tensor, cover_thr: float = 2.0,
                       mode_radius: float = 2.0, reference: Optional[torch.Tensor] = None,
                       ot=None, norm_scale: float = 20.0) -> Dict[str, torch.Tensor]:
    """Per-scene metrics [B]. ``reference`` [B, K, T, 2] enables sinkhorn_to_ref
    (computed in the planner's normalised units, i.e. metres / norm_scale)."""
    ade, fde = ade_fde(samples, gt)
    min_ade, min_fde = ade.min(dim=1).values, fde.min(dim=1).values
    out = {
        "minADE": min_ade, "minFDE": min_fde,
        "ADE_first": ade[:, 0], "FDE_first": fde[:, 0],
        "coverage": (min_fde <= cover_thr).float(),
        "mode_count": mode_count(samples, mode_radius),
        "diversity": pairwise_diversity(samples),
    }
    if reference is not None:
        ot = ot or OTConfig()
        out["sinkhorn_to_ref"] = sinkhorn_divergence(samples / norm_scale, reference / norm_scale,
                                                     eps=ot.eps, iters=ot.iters, cost=ot.cost)
    return out


class MetricAccumulator:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.sq: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)

    def add(self, values: Dict[str, torch.Tensor]) -> None:
        for k, v in values.items():
            v = v.detach().float().reshape(-1)
            self.sums[k] += float(v.sum())
            self.sq[k] += float((v * v).sum())
            self.counts[k] += v.numel()

    def summary(self) -> Dict[str, float]:
        out = {}
        for k in self.sums:
            n = max(self.counts[k], 1)
            mean = self.sums[k] / n
            out[k] = mean
            out[k + "_sem"] = max(self.sq[k] / n - mean * mean, 0.0) ** 0.5 / max(n - 1, 1) ** 0.5
        out["n"] = max(self.counts.values()) if self.counts else 0
        return out
