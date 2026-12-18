"""Static graphs of the planner for ONNX export and latency measurement.

PlannerGraph   normalised scene tensors + noise z  ->  ego plan [B*K, T, 4] (metric)
DecoderGraph   scene encoding + route + masks + z  ->  ego plan (fallback if the
               encoder's data-dependent masking does not export)

The few-step loop is unrolled; on a quantised model each unrolled step uses
its own activation scales, and ``QState.export`` switches fake-quant to
torch's built-in ops so the ONNX graph carries explicit Q/DQ nodes.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from ..data.dataset import MODEL_KEYS
from ..diffusion.core import Condition, encode, initial_x, num_predicted_neighbors, to_metric
from ..diffusion.solvers import few_step_sample
from ..sampling import SamplerSpec


def _on_step(model):
    q = getattr(model, "_edgediffus_qstate", None)
    if q is None:
        return None

    def f(i: int) -> None:
        q.step = i
    return f


class PlannerGraph(nn.Module):
    def __init__(self, model: nn.Module, spec: SamplerSpec, k: int = 1):
        super().__init__()
        self.model = model
        self.times: List[float] = spec.resolved_times()
        self.k = k
        self.on_step = _on_step(model)

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        inputs = dict(zip(MODEL_KEYS, tensors[:-1]))
        z = tensors[-1]
        if self.on_step is not None:
            self.on_step(0)
        cond = encode(self.model, inputs).repeat(self.k)
        x0 = few_step_sample(self.model, cond, initial_x(cond, z), self.times, on_step=self.on_step)
        return to_metric(self.model, x0)[:, 0]


class DecoderGraph(nn.Module):
    def __init__(self, model: nn.Module, spec: SamplerSpec):
        super().__init__()
        self.model = model
        self.times: List[float] = spec.resolved_times()
        self.on_step = _on_step(model)
        self.pn = num_predicted_neighbors(model)

    def forward(self, cross_c, route_lanes, neighbor_current_mask, current_states, z):
        cond = Condition(cross_c, route_lanes, neighbor_current_mask, current_states)
        x0 = few_step_sample(self.model, cond, initial_x(cond, z), self.times, on_step=self.on_step)
        return to_metric(self.model, x0)[:, 0]
