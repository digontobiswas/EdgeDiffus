"""C2: per-layer, per-step sensitivity and bit allocation.

For every quantisable layer l we quantise one thing at a time, everything
else at full precision, on a fixed calibration batch with fixed (paired)
noise, and record

  dS   rise in mean safety cost S(tau) of the ego plans      (C2 criterion)
  dMSE rise in mean squared output error vs full precision  (baseline)

for the layer's weights at each candidate bit-width, and for its input
activations at each denoising step and bit-width. A configuration's
sensitivity is approximated additively, which turns allocation into a
multiple-choice knapsack (see knapsack.py).
"""
from __future__ import annotations

import fnmatch

import itertools
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from ..quant.convert import quant_layers
from ..quant.fake import FULL_PRECISION
from .cost import option_cost
from .knapsack import solve_mckp

EvalFn = Callable[[], Tuple[torch.Tensor, torch.Tensor]]  # -> (ego traj [N,T,4], full output [N,...])


@torch.no_grad()
def measure_sensitivity(model, run_eval: EvalFn, safety_fn: Callable[[torch.Tensor], torch.Tensor],
                        w_choices: Sequence[int], a_choices: Sequence[int], act_method: str = "mse",
                        log: Callable[[str], None] = print, keep_fp: Sequence[str] = ()) -> Dict:
    """``run_eval`` draws plans with the model as currently quantised; ``safety_fn``
    maps ego plans to per-sample safety cost. All layers must start at FP. Layers
    matching ``keep_fp`` (fnmatch) stay FP and are not measured."""
    layers = quant_layers(model)
    for layer in layers.values():
        layer.w_bits = FULL_PRECISION
        layer.act.bits = [FULL_PRECISION] * layer.n_steps
    layers = {n: l for n, l in layers.items() if not any(fnmatch.fnmatch(n, p) for p in keep_fp)}
    for layer in layers.values():
        layer.w_bits = FULL_PRECISION
        layer.act.bits = [FULL_PRECISION] * layer.n_steps
    ego_fp, out_fp = run_eval()
    s_fp = float(safety_fn(ego_fp).mean())

    def score() -> Tuple[float, float]:
        ego, out = run_eval()
        return float(safety_fn(ego).mean()) - s_fp, float((out - out_fp).pow(2).mean())

    table: Dict[str, Dict] = {"_baseline": {"safety": s_fp}}
    for i, (name, layer) in enumerate(layers.items()):
        entry = {"w": {}, "w_mse": {}, "a": [], "a_mse": []}
        for b in w_choices:
            if b >= FULL_PRECISION:
                continue
            layer.w_bits = b
            layer.fit_weight_clip()
            ds, dm = score()
            entry["w"][str(b)], entry["w_mse"][str(b)] = ds, dm
        layer.w_bits = FULL_PRECISION
        layer.w_clip.fill_(1.0)
        for s in range(layer.n_steps):
            da, dam = {}, {}
            for b in a_choices:
                if b >= FULL_PRECISION:
                    continue
                layer.act.bits = [FULL_PRECISION] * layer.n_steps
                layer.act.bits[s] = b
                layer.act.finalize(act_method)
                ds, dm = score()
                da[str(b)], dam[str(b)] = ds, dm
            entry["a"].append(da)
            entry["a_mse"].append(dam)
        layer.act.bits = [FULL_PRECISION] * layer.n_steps
        table[name] = entry
        if (i + 1) % 10 == 0 or i + 1 == len(layers):
            log(f"sensitivity: {i + 1}/{len(layers)} layers")
    return table


def _lookup(d: Dict[str, float], b: int, floor: bool) -> float:
    if b >= FULL_PRECISION:
        return 0.0
    v = d[str(b)]
    return max(v, 0.0) if floor else v


def allocate_bits(sens: Dict, cost_table: Dict, w_choices: Sequence[int], a_choices: Sequence[int],
                  budget: float, cost_kind: str = "bops", criterion: str = "safety",
                  resolution: int = 4000, mse_tiebreak: float = 1e-6,
                  keep_fp: Sequence[str] = ()) -> Dict:
    """Bit configuration minimising summed sensitivity under ``budget``.

    criterion "safety" uses dS (negative values floored at 0: a measured
    improvement from quantisation noise is not trusted), "mse" uses dMSE.
    A tiny multiple of dMSE breaks ties between equally safe options.
    """
    kept = [n for n in cost_table if any(fnmatch.fnmatch(n, p) for p in keep_fp)]
    names = [n for n in cost_table if n in sens and n not in kept]
    fp_bits = {n: {"w": FULL_PRECISION, "a": [FULL_PRECISION] * len(cost_table[n]["rows"])} for n in kept}
    fixed = sum(option_cost(cost_table[n], FULL_PRECISION, fp_bits[n]["a"], cost_kind) for n in kept)
    values, costs, options = [], [], []
    for name in names:
        info, ent = cost_table[name], sens[name]
        n_steps = len(info["rows"])
        opts, vals, cs = [], [], []
        for w in w_choices:
            for a in itertools.product(a_choices, repeat=n_steps):
                mse = _lookup(ent["w_mse"], w, True) + sum(_lookup(ent["a_mse"][s], a[s], True) for s in range(n_steps))
                if criterion == "safety":
                    v = _lookup(ent["w"], w, True) + sum(_lookup(ent["a"][s], a[s], True) for s in range(n_steps))
                    v += mse_tiebreak * mse
                elif criterion == "mse":
                    v = mse
                else:
                    raise ValueError(criterion)
                opts.append({"w": int(w), "a": [int(x) for x in a]})
                vals.append(v)
                cs.append(option_cost(info, w, list(a), cost_kind))
        values.append(vals)
        costs.append(cs)
        options.append(opts)
    choice, total_v, total_c = solve_mckp(values, costs, budget - fixed, resolution)
    bits = {name: options[g][choice[g]] for g, name in enumerate(names)}
    bits.update(fp_bits)                       # kept layers: FP, their cost counted in the budget
    return {"bits": bits, "predicted_sensitivity": total_v, "cost": total_c + fixed, "budget": budget,
            "criterion": criterion, "cost_kind": cost_kind}


def summarize_maps(sens: Dict) -> Dict[str, Dict]:
    """Per-step and per-block aggregates (for the O5 sensitivity maps)."""
    per_step: Dict[str, Dict[str, float]] = {}
    per_group: Dict[str, Dict[str, float]] = {}
    for name, ent in sens.items():
        if name.startswith("_"):
            continue
        for s, d in enumerate(ent["a"]):
            for b, v in d.items():
                key = f"step{s}_a{b}"
                per_step.setdefault(key, {"sum": 0.0, "n": 0})
                per_step[key]["sum"] += v
                per_step[key]["n"] += 1
        group = ".".join(name.split(".")[:4])
        for b, v in ent["w"].items():
            per_group.setdefault(group, {})
            per_group[group][f"w{b}"] = per_group[group].get(f"w{b}", 0.0) + v
    return {"per_step": {k: v["sum"] / max(v["n"], 1) for k, v in per_step.items()},
            "per_block_weight": per_group}
