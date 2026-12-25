"""One entry point to draw K plans per scene from the teacher or a student."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn

from .diffusion.core import Condition, encode, future_len, initial_x, sample_noise, to_metric
from .diffusion.solvers import dpm_solver_pp, few_step_sample, student_times


@dataclass
class SamplerSpec:
    kind: str = "student"            # "teacher" (DPM-Solver++) or "student" (few-step)
    n_steps: int = 2                 # student evaluations / teacher solver steps
    times: Optional[Sequence[float]] = None
    noise_scale: float = 0.5

    @classmethod
    def teacher(cls, steps: int = 10) -> "SamplerSpec":
        return cls(kind="teacher", n_steps=steps)

    @classmethod
    def student(cls, n_steps: int, times: Optional[Sequence[float]] = None) -> "SamplerSpec":
        return cls(kind="student", n_steps=n_steps, times=times)

    def resolved_times(self):
        return student_times(self.n_steps, override=self.times)

    @property
    def network_calls(self) -> int:
        """Denoiser evaluations per plan: a teacher at N solver steps makes N + 1
        (the final denoise-to-zero call), a student one per step. Also the number of
        per-step activation scales a quantised model needs."""
        return self.n_steps + 1 if self.kind == "teacher" else self.n_steps


def future_only(x0: torch.Tensor) -> torch.Tensor:
    """[N, P, (1+T)*4] -> [N, P, T, 4] (drop the current-state slot), still normalised."""
    n, p, _ = x0.shape
    return x0.reshape(n, p, -1, 4)[:, :, 1:]


def draw(model: nn.Module, inputs: Dict[str, torch.Tensor], spec: SamplerSpec, k: int = 1,
         z: Optional[torch.Tensor] = None, cond: Optional[Condition] = None,
         generator: Optional[torch.Generator] = None,
         on_step: Optional[Callable[[int], None]] = None, return_path: bool = False) -> Dict:
    """Returns dict with x0 (normalised [B*K, P, 1+T, ...] flat), fut (normalised
    [B*K, P, T, 4]), traj (metric [B*K, P, T, 4]), z, cond_k (and path for the
    teacher if requested). Scenes are repeated scene-major: rows b*K .. b*K+K-1."""
    if cond is None:
        if on_step is not None:
            on_step(0)
        cond = encode(model, inputs)
    cond_k = cond.repeat(k)
    if z is None:
        z = sample_noise(cond, future_len(model), k, spec.noise_scale, generator)
    x_T = initial_x(cond_k, z)
    out: Dict = {"z": z, "cond_k": cond_k, "cond": cond}
    if spec.kind == "teacher":
        res = dpm_solver_pp(model, cond_k, x_T, steps=spec.n_steps, return_path=return_path, on_step=on_step)
        if return_path:
            x0, out["path"] = res
        else:
            x0 = res
    elif spec.kind == "student":
        x0 = few_step_sample(model, cond_k, x_T, spec.resolved_times(), on_step=on_step)
    else:
        raise ValueError(spec.kind)
    out["x0"] = x0
    out["fut"] = future_only(x0)
    out["traj"] = to_metric(model, x0)
    return out
