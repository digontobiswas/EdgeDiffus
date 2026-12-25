"""Thin access layer around the Diffusion Planner decoder.

The decoder denoises the joint future of the ego and ``Pn`` predicted
neighbours: x has shape [B, P, (1 + T) * 4] with P = 1 + Pn, slot 0 holding
the (normalised) current state and slots 1..T the future (x, y, cos, sin).
The DiT predicts x0 directly ("x_start" parameterisation).

Everything here calls the official modules; it only reproduces the small
amount of glue the official decoder does before it calls the DiT, so that
we can run our own samplers (few-step, quantised, differentiable).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn


@dataclass
class Condition:
    cross_c: torch.Tensor               # [B, N_tokens, D] scene encoding
    route_lanes: torch.Tensor           # [B, R, L, 12]  normalised
    neighbor_current_mask: torch.Tensor  # [B, Pn] True = absent neighbour
    current_states: torch.Tensor        # [B, P, 4] normalised current states

    @property
    def batch(self) -> int:
        return self.cross_c.shape[0]

    def repeat(self, k: int) -> "Condition":
        """Repeat every scene k times along the batch (scene-major order)."""
        if k == 1:
            return self
        return Condition(
            cross_c=self.cross_c.repeat_interleave(k, dim=0),
            route_lanes=self.route_lanes.repeat_interleave(k, dim=0),
            neighbor_current_mask=self.neighbor_current_mask.repeat_interleave(k, dim=0),
            current_states=self.current_states.repeat_interleave(k, dim=0),
        )

    def detach(self) -> "Condition":
        return Condition(self.cross_c.detach(), self.route_lanes, self.neighbor_current_mask,
                         self.current_states)


def decoder_core(model: nn.Module) -> nn.Module:
    """The official ``Decoder`` instance inside ``Diffusion_Planner``."""
    return model.decoder.decoder


def get_dit(model: nn.Module) -> nn.Module:
    return decoder_core(model).dit


def num_predicted_neighbors(model: nn.Module) -> int:
    return decoder_core(model)._predicted_neighbor_num


def future_len(model: nn.Module) -> int:
    return decoder_core(model)._future_len


def state_normalizer(model: nn.Module):
    return decoder_core(model)._state_normalizer


def encode(model: nn.Module, inputs: Dict[str, torch.Tensor]) -> Condition:
    """Run the scene encoder once. ``inputs`` must already be normalised."""
    enc = model.encoder(inputs)["encoding"]
    pn = num_predicted_neighbors(model)
    ego_current = inputs["ego_current_state"][:, None, :4]
    neighbors_current = inputs["neighbor_agents_past"][:, :pn, -1, :4]
    neighbor_current_mask = torch.sum(torch.ne(neighbors_current, 0), dim=-1) == 0
    current = torch.cat([ego_current, neighbors_current], dim=1)
    return Condition(enc, inputs["route_lanes"], neighbor_current_mask, current)


def fix_current_state(x: torch.Tensor, cond: Condition) -> torch.Tensor:
    """Hard constraint used by the teacher: slot 0 always equals the current state.

    Written without in-place ops so it is safe inside autograd.
    """
    B, P, _ = x.shape
    x = x.reshape(B, P, -1, 4)
    x = torch.cat([cond.current_states[:, :, None, :].to(x.dtype), x[:, :, 1:, :]], dim=2)
    return x.reshape(B, P, -1)


_DIT_CALLS = [0]


def dit_calls() -> int:
    """Running count of DiT (denoiser) evaluations; differences give network calls per plan."""
    return _DIT_CALLS[0]


def dit_x0(model: nn.Module, x: torch.Tensor, t, cond: Condition) -> torch.Tensor:
    """One DiT evaluation: predicted clean sample x0 (normalised)."""
    _DIT_CALLS[0] += 1
    B = x.shape[0]
    if not torch.is_tensor(t):
        t = torch.tensor(float(t), device=x.device)
    if t.dim() == 0:
        t = t.expand(B)
    return get_dit(model)(x, t, cond.cross_c, cond.route_lanes, cond.neighbor_current_mask)


def sample_noise(cond: Condition, future_steps: int, k: int = 1, scale: float = 0.5,
                 generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Noise z of shape [B*k, P, T, 4] (scene-major), as the teacher draws it.

    The teacher starts from N(0, 0.5^2), not N(0, 1). Pass the same tensor to
    teacher and student to get paired samples.
    """
    B, P, _ = cond.current_states.shape
    z = torch.randn(B * k, P, future_steps, 4, generator=generator,
                    device=cond.current_states.device if generator is None else generator.device)
    return z.to(cond.current_states.device) * scale


def initial_x(cond_k: Condition, z: torch.Tensor) -> torch.Tensor:
    """x_T = [current state, z] flattened to [B, P, (1+T)*4]."""
    B, P, T, _ = z.shape
    x = torch.cat([cond_k.current_states[:, :, None, :], z], dim=2)
    return x.reshape(B, P, -1)


def to_metric(model: nn.Module, x0: torch.Tensor) -> torch.Tensor:
    """Normalised [B, P, (1+T)*4] -> metric future [B, P, T, 4] (x, y, cos, sin)."""
    B, P, _ = x0.shape
    x = state_normalizer(model).inverse(x0.reshape(B, P, -1, 4))
    return x[:, :, 1:]


def to_normalized(model: nn.Module, traj: torch.Tensor) -> torch.Tensor:
    """Metric [B, P, T, 4] -> normalised (no current-state slot)."""
    norm = state_normalizer(model)
    mean = norm.mean.to(traj.device)
    std = norm.std.to(traj.device)
    P = traj.shape[1]
    return (traj - mean[:P]) / std[:P]
