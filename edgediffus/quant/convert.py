"""Model conversion, bit assignment, timestep-aware calibration.

Typical PTQ flow::

    qstate = convert_model(student, n_dec_steps=2)
    apply_uniform_bits(student, w=4, a=8)
    calibrate(student, run_fn, scheme="smoothquant")   # run_fn drives the sampler
    # student now simulates W4A8 with per-step activation scales

``run_fn(on_step)`` must run the student's sampler over the calibration
scenes, calling ``on_step(i)`` before the i-th denoising evaluation; the
same function is used for every scheme, so calibration sees activations at
every denoising step that will be used.
"""
from __future__ import annotations

import fnmatch
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

from .fake import FULL_PRECISION
from .modules import ActQuantizer, QState, QuantLinear, QuantMHA

SCHEMES = ("naive", "smoothquant", "svdquant")


def _group(name: str) -> str:
    return "decoder" if name.startswith("decoder.") else "encoder"


def convert_model(model: nn.Module, n_dec_steps: int, skip: Iterable[str] = ()) -> QState:
    """Replace every nn.Linear / nn.MultiheadAttention in place. Returns the QState.

    Decoder layers get ``n_dec_steps`` activation steps; encoder layers one.
    Modules whose name matches a pattern in ``skip`` stay untouched.
    """
    if getattr(model, "_edgediffus_qstate", None) is not None:
        raise RuntimeError("model is already converted")
    qstate = QState()
    skip = list(skip)
    for parent_name, parent in list(model.named_modules()):
        if isinstance(parent, (nn.MultiheadAttention, QuantMHA, QuantLinear)):
            continue
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(fnmatch.fnmatch(full, p) for p in skip):
                continue
            n_steps = n_dec_steps if _group(full) == "decoder" else 1
            if isinstance(child, nn.MultiheadAttention):
                new = QuantMHA(child, n_steps)
            elif isinstance(child, nn.Linear):
                new = QuantLinear(child, n_steps)
            else:
                continue
            new.train(child.training)   # keep eval mode (dropout off) if the model was in eval
            setattr(parent, child_name, new)
    for m in model.modules():
        if isinstance(m, (ActQuantizer, QuantLinear, QuantMHA)):
            m.qstate = qstate
    model._edgediffus_qstate = qstate
    return qstate


def get_qstate(model: nn.Module) -> QState:
    q = getattr(model, "_edgediffus_qstate", None)
    if q is None:
        raise RuntimeError("model has not been converted with convert_model")
    return q


def step_setter(model: nn.Module) -> Callable[[int], None]:
    qstate = get_qstate(model)

    def on_step(i: int) -> None:
        qstate.step = i
    return on_step


def quant_layers(model: nn.Module) -> "OrderedDict[str, QuantLinear]":
    return OrderedDict((n, m) for n, m in model.named_modules() if isinstance(m, QuantLinear))


def attention_modules(model: nn.Module) -> "OrderedDict[str, QuantMHA]":
    return OrderedDict((n, m) for n, m in model.named_modules() if isinstance(m, QuantMHA))


def act_quantizers(model: nn.Module) -> List[ActQuantizer]:
    return [m for m in model.modules() if isinstance(m, ActQuantizer)]


# ----------------------------------------------------------------------------- bits
def bit_config_uniform(model: nn.Module, w: int, a: int, keep_fp: Iterable[str] = ()) -> Dict:
    keep_fp = list(keep_fp)
    cfg = {}
    for name, layer in quant_layers(model).items():
        if any(fnmatch.fnmatch(name, p) for p in keep_fp):
            cfg[name] = {"w": FULL_PRECISION, "a": [FULL_PRECISION] * layer.n_steps}
        else:
            cfg[name] = {"w": int(w), "a": [int(a)] * layer.n_steps}
    return cfg


def apply_bits(model: nn.Module, bit_cfg: Dict, matmul_bits: Optional[int] = None) -> None:
    layers = quant_layers(model)
    for name, spec in bit_cfg.items():
        if name not in layers:
            raise KeyError(f"bit config names unknown layer {name}")
        layer = layers[name]
        layer.w_bits = int(spec["w"])
        a = spec["a"]
        a = [int(a)] * layer.n_steps if isinstance(a, int) else [int(v) for v in a]
        if len(a) != layer.n_steps:
            raise ValueError(f"{name}: {len(a)} activation bit-widths for {layer.n_steps} steps")
        layer.act.bits = a
    if matmul_bits is not None:
        for mha in attention_modules(model).values():
            mha.set_matmul_bits(int(matmul_bits))


def apply_uniform_bits(model: nn.Module, w: int, a: int, matmul_bits: Optional[int] = None,
                       keep_fp: Iterable[str] = ()) -> Dict:
    cfg = bit_config_uniform(model, w, a, keep_fp)
    apply_bits(model, cfg, matmul_bits if matmul_bits is not None else max(a, 8))
    return cfg


def current_bits(model: nn.Module) -> Dict:
    return {n: {"w": l.w_bits, "a": list(l.act.bits)} for n, l in quant_layers(model).items()}


# ----------------------------------------------------------------------------- calibration
def _set_observing(model: nn.Module, flag: bool) -> None:
    for q in act_quantizers(model):
        q.observing = flag


@torch.no_grad()
def observe(model: nn.Module, run_fn: Callable[[Callable[[int], None]], None]) -> None:
    for q in act_quantizers(model):
        q.reset_stats()
    for layer in quant_layers(model).values():
        layer.chan_absmax.zero_()
    _set_observing(model, True)
    try:
        run_fn(step_setter(model))
    finally:
        _set_observing(model, False)


@torch.no_grad()
def set_smoothing(model: nn.Module, alpha: float = 0.5) -> None:
    """SmoothQuant: s_j = max|X_j|^alpha / max|W_j|^(1-alpha), per input channel."""
    for layer in quant_layers(model).values():
        a = layer.chan_absmax.clamp_min(1e-5)
        w = layer.weight.detach().abs().amax(dim=0).float().clamp_min(1e-5)
        s = (a.pow(alpha) / w.pow(1 - alpha)).clamp(1e-2, 1e2)
        if layer.w_bits >= FULL_PRECISION and all(b >= FULL_PRECISION for b in layer.act.bits):
            s = torch.ones_like(s)
        layer.smooth.copy_(s)


@torch.no_grad()
def set_lowrank(model: nn.Module, rank: int) -> None:
    """SVDQuant: absorb the top-``rank`` singular directions of W s into a 16-bit branch."""
    for layer in quant_layers(model).values():
        if layer.w_bits >= FULL_PRECISION or rank <= 0:
            layer.lr_a = torch.zeros(layer.out_features, 0, device=layer.weight.device)
            layer.lr_b = torch.zeros(0, layer.in_features, device=layer.weight.device)
            continue
        w = (layer.weight * layer.smooth[None, :]).float()
        r = min(rank, min(w.shape) - 1)
        u, s, vh = torch.linalg.svd(w, full_matrices=False)
        layer.lr_a = (u[:, :r] * s[:r]).to(layer.weight.dtype).contiguous()
        layer.lr_b = vh[:r].to(layer.weight.dtype).contiguous()


@torch.no_grad()
def finalize_scales(model: nn.Module, act_method: str = "mse", percentile: float = 99.99) -> None:
    for layer in quant_layers(model).values():
        layer.fit_weight_clip()
    for q in act_quantizers(model):
        q.finalize(act_method, percentile)


@torch.no_grad()
def calibrate(model: nn.Module, run_fn: Callable[[Callable[[int], None]], None], scheme: str = "naive",
              smooth_alpha: float = 0.5, rank: int = 32, act_method: str = "mse",
              percentile: float = 99.99) -> None:
    """Full PTQ calibration for the bits currently applied to ``model``."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    for layer in quant_layers(model).values():
        layer.smooth.fill_(1.0)
        layer.lr_a = torch.zeros(layer.out_features, 0, device=layer.weight.device)
        layer.lr_b = torch.zeros(0, layer.in_features, device=layer.weight.device)
    observe(model, run_fn)                       # pass 1: raw activations
    if scheme in ("smoothquant", "svdquant"):
        set_smoothing(model, smooth_alpha)
        if scheme == "svdquant":
            set_lowrank(model, rank)
        observe(model, run_fn)                   # pass 2: smoothed activations
    finalize_scales(model, act_method, percentile)


# ----------------------------------------------------------------------------- save / load
def export_quant_state(model: nn.Module) -> Dict:
    """Everything needed to rebuild a calibrated model: bits, buffers, act stats."""
    layers = quant_layers(model)
    out = {"bits": current_bits(model), "layers": {}, "matmul_bits": None}
    for name, layer in layers.items():
        out["layers"][name] = {
            "smooth": layer.smooth.cpu(), "lr_a": layer.lr_a.cpu(), "lr_b": layer.lr_b.cpu(),
            "w_clip": layer.w_clip.cpu(), "act_scale": layer.act.scale.cpu(),
            "act_stats": layer.act.stats,
        }
    mhas = attention_modules(model)
    if mhas:
        first = next(iter(mhas.values()))
        out["matmul_bits"] = first.prob_bits
        out["matmul_stats"] = {n: {k: getattr(m, k).stats for k in ("q_act", "k_act", "v_act")}
                               for n, m in mhas.items()}
        out["matmul_scales"] = {n: {k: getattr(m, k).scale.cpu() for k in ("q_act", "k_act", "v_act")}
                                for n, m in mhas.items()}
    return out


@torch.no_grad()
def import_quant_state(model: nn.Module, state: Dict) -> None:
    layers = quant_layers(model)
    apply_bits(model, state["bits"], state.get("matmul_bits"))
    for name, d in state["layers"].items():
        layer = layers[name]
        dev = layer.weight.device
        layer.smooth.copy_(d["smooth"].to(dev))
        layer.lr_a = d["lr_a"].to(dev)
        layer.lr_b = d["lr_b"].to(dev)
        layer.w_clip.copy_(d["w_clip"].to(dev))
        layer.act.scale.data.copy_(d["act_scale"].to(dev))
        layer.act.stats = d.get("act_stats", {})
    for n, m in attention_modules(model).items():
        for k in ("q_act", "k_act", "v_act"):
            q = getattr(m, k)
            if "matmul_stats" in state:
                q.stats = state["matmul_stats"][n][k]
            if "matmul_scales" in state:
                q.scale.data.copy_(state["matmul_scales"][n][k].to(q.scale.device))


# ----------------------------------------------------------------------------- costs
@torch.no_grad()
def measure_rows(model: nn.Module, run_fn: Callable[[Callable[[int], None]], None],
                 n_plans: int) -> Dict[str, List[float]]:
    """Input rows (tokens) each layer processes per plan and per step."""
    layers = quant_layers(model)
    for layer in layers.values():
        layer.rows_per_step = [0] * layer.n_steps
    qstate = get_qstate(model)
    qstate.count_rows = True
    try:
        run_fn(step_setter(model))
    finally:
        qstate.count_rows = False
    return {n: [r / n_plans for r in l.rows_per_step] for n, l in layers.items()}
