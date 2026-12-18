"""Uniform fake quantisation with a straight-through estimator.

Values are quantised and immediately de-quantised in floating point, so the
network computes exactly what an integer kernel with the same scales would
(up to accumulation order). ``bits >= 16`` means "not quantised" (FP16 is
treated as lossless for planning; set ``simulate_fp16`` to round to half).
"""
from __future__ import annotations

import torch

FULL_PRECISION = 16


def qrange(bits: int, signed: bool = True):
    if signed:
        return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    return 0, 2 ** bits - 1


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def fake_quant(x: torch.Tensor, scale: torch.Tensor, bits: int, signed: bool = True,
               zero_point: torch.Tensor = None, simulate_fp16: bool = False) -> torch.Tensor:
    """x / scale -> round -> clamp -> * scale. ``scale`` broadcasts against x.

    Gradient: straight-through for x inside the range, zero outside; scale gets
    the LSQ gradient when it requires grad.
    """
    if bits >= FULL_PRECISION:
        return x.half().to(x.dtype) if simulate_fp16 else x
    qmin, qmax = qrange(bits, signed)
    scale = scale.clamp_min(1e-12)
    v = x / scale
    if zero_point is not None:
        v = v + zero_point
    q = torch.clamp(round_ste(v), qmin, qmax)
    if zero_point is not None:
        q = q - zero_point
    return q * scale


def fake_quant_export(x: torch.Tensor, scale: torch.Tensor, bits: int, axis: int = None) -> torch.Tensor:
    """Same arithmetic through torch's built-in fake-quant ops, which export to
    ONNX QuantizeLinear/DequantizeLinear pairs (symmetric, signed)."""
    if bits >= FULL_PRECISION:
        return x
    if bits > 8:
        raise ValueError("ONNX Q/DQ supports at most 8 bits; use 16 (float) instead")
    qmin, qmax = qrange(bits, True)
    if axis is None:
        s = float(scale.reshape(-1)[0])
        if bits < 8:  # ONNX only has int8 Q/DQ: clamp to the narrower range first (same values)
            x = torch.clamp(x, qmin * s, qmax * s)
        return torch.fake_quantize_per_tensor_affine(x, s, 0, -128, 127)
    s = scale.reshape(-1).float()
    if bits < 8:
        shape = [1] * x.dim()
        shape[axis] = -1
        sb = s.reshape(shape)
        x = torch.max(torch.min(x, qmax * sb), qmin * sb)
    zp = torch.zeros(s.numel(), dtype=torch.int32, device=x.device)
    return torch.fake_quantize_per_channel_affine(x, s, zp, axis, -128, 127)


def mse_clip_search(x: torch.Tensor, bits: int, signed: bool = True, grid: int = 40,
                    lo: float = 0.3, dim: int = None) -> torch.Tensor:
    """Clip ratio in [lo, 1] (fraction of abs-max) minimising quantisation MSE.

    dim=None: one ratio for the whole tensor; dim=d: one ratio per slice along d.
    """
    _, qmax = qrange(bits, signed)
    if dim is None:
        flat = x.reshape(1, -1)
    else:
        flat = x.transpose(0, dim).reshape(x.shape[dim], -1)
    amax = flat.abs().amax(dim=1).clamp_min(1e-12)
    best_err = torch.full_like(amax, float("inf"))
    best_ratio = torch.ones_like(amax)
    for r in torch.linspace(lo, 1.0, grid, device=x.device):
        scale = (amax * r / qmax)[:, None]
        q = fake_quant(flat, scale, bits, signed)
        err = (q - flat).pow(2).mean(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_ratio = torch.where(better, r.expand_as(best_ratio), best_ratio)
    return best_ratio if dim is not None else best_ratio[0]
