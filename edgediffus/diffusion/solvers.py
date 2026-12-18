"""Samplers for an x0-predicting VP diffusion planner.

* ``dpm_solver_pp``: multistep DPM-Solver++ (order 2, logSNR spacing, final
  denoise-to-zero). With steps=10 this is the teacher's own sampler
  (11 network evaluations); tests check that it matches the official one.
  It can also return the intermediate states x_{t_n} of the ODE path.
* ``few_step_sample``: the student's N_s-step sampler (DDIM / DPM-Solver-1
  between the given times, x0 prediction at the last time). Differentiable.

Both accept ``on_step(i)``, called before the i-th network evaluation, which
the quantisation code uses to select per-step activation scales.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .core import Condition, dit_x0, fix_current_state
from .schedule import VPLinearSchedule

_SCHEDULE = VPLinearSchedule()


def _noop(_: int) -> None:
    return None


def dpm_solver_pp(model: nn.Module, cond: Condition, x_T: torch.Tensor, steps: int = 10,
                  t_end: float = 1e-3, order: int = 2, denoise_to_zero: bool = True,
                  return_path: bool = False,
                  on_step: Optional[Callable[[int], None]] = None,
                  schedule: VPLinearSchedule = _SCHEDULE):
    """Returns x0 (normalised, [B, P, (1+T)*4]); with return_path also a list of
    (t, x_t) pairs along the solver path (states after the current-state fix)."""
    on_step = on_step or _noop
    ts = schedule.logsnr_timesteps(steps, 1.0, t_end, device=x_T.device)
    x = fix_current_state(x_T, cond)
    path: List[Tuple[float, torch.Tensor]] = [(float(ts[0]), x)]

    nfe = 0
    on_step(nfe)
    model_prev = [dit_x0(model, x, ts[0], cond)]
    nfe += 1
    t_prev = [ts[0]]

    for i in range(1, steps + 1):
        t = ts[i]
        if i < order:
            step_order = i
        elif steps < 10:  # lower-order final steps, as in the reference solver
            step_order = min(order, steps + 1 - i)
        else:
            step_order = order
        x = _update(x, model_prev, t_prev, t, step_order, schedule)
        x = fix_current_state(x, cond)
        if return_path:
            path.append((float(t), x))
        t_prev.append(t)
        if i < steps:
            on_step(nfe)
            model_prev.append(dit_x0(model, x, t, cond))
            nfe += 1
        t_prev = t_prev[-order:]
        model_prev = model_prev[-order:]

    if denoise_to_zero:
        on_step(nfe)
        x = dit_x0(model, x, ts[-1], cond)
        x = fix_current_state(x, cond)
    return (x, path) if return_path else x


def _update(x, model_prev, t_prev, t, step_order, schedule):
    lam_t = schedule.lam(t)
    lam_s = schedule.lam(t_prev[-1])
    h = lam_t - lam_s
    sigma_ratio = schedule.sigma(t) / schedule.sigma(t_prev[-1])
    alpha_t = schedule.alpha(t)
    phi_1 = torch.expm1(-h)
    if step_order == 1:
        return sigma_ratio * x - alpha_t * phi_1 * model_prev[-1]
    # Multistep DPM-Solver++(2M), "dpmsolver" variant.
    lam_s1 = schedule.lam(t_prev[-2])
    r0 = (lam_s - lam_s1) / h
    d1 = (model_prev[-1] - model_prev[-2]) / r0
    return sigma_ratio * x - alpha_t * phi_1 * model_prev[-1] - 0.5 * alpha_t * phi_1 * d1


def student_times(n_steps: int, t_end: float = 1e-3,
                  override: Optional[Sequence[float]] = None) -> List[float]:
    """Times at which the student evaluates its network (first is always 1.0).

    Default: the first n_steps points of a logSNR-uniform grid from 1 to t_end,
    i.e. [1.0] for one step and [1.0, t_mid] for two steps.
    """
    if override:
        times = [float(v) for v in override]
        if len(times) != n_steps:
            raise ValueError(f"student times {times} do not match n_steps={n_steps}")
        return times
    grid = _SCHEDULE.logsnr_timesteps(n_steps, 1.0, t_end)
    return [float(v) for v in grid[:-1]]


def few_step_sample(model: nn.Module, cond: Condition, x_T: torch.Tensor,
                    times: Sequence[float],
                    on_step: Optional[Callable[[int], None]] = None,
                    schedule: VPLinearSchedule = _SCHEDULE) -> torch.Tensor:
    """N_s = len(times) network evaluations; differentiable end to end."""
    on_step = on_step or _noop
    x = fix_current_state(x_T, cond)
    x0 = x
    for i, t in enumerate(times):
        on_step(i)
        x0 = dit_x0(model, x, t, cond)
        if i + 1 < len(times):
            t_s = torch.tensor(t, device=x.device)
            t_n = torch.tensor(times[i + 1], device=x.device)
            h = schedule.lam(t_n) - schedule.lam(t_s)
            x = (schedule.sigma(t_n) / schedule.sigma(t_s)) * x \
                - schedule.alpha(t_n) * torch.expm1(-h) * x0
            x = fix_current_state(x, cond)
    return fix_current_state(x0, cond)
