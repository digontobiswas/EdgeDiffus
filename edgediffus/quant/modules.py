"""Quantised drop-in replacements for nn.Linear and nn.MultiheadAttention.

QuantLinear computes   y = Q_a(x / s) Q_w(W s - L R)^T + (x / s)(L R)^T + b
  * s      per-input-channel smoothing (SmoothQuant); ones = off
  * L R    rank-r 16-bit branch (SVDQuant); r = 0 = off
  * Q_w    symmetric per-output-channel weight quantiser, bits per layer
  * Q_a    symmetric per-tensor activation quantiser, one scale *and one
           bit-width per denoising step* (timestep-aware); the encoder runs
           once, so its layers have a single step.

All bit-widths >= 16 mean "leave in floating point", so a freshly converted
model reproduces the original exactly. The current denoising step is read
from a shared ``QState`` that the sampler updates through ``on_step``.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fake import FULL_PRECISION, fake_quant, fake_quant_export, mse_clip_search, qrange


class QState:
    """Shared, mutable sampler state seen by every quantiser of one model."""

    def __init__(self) -> None:
        self.step = 0
        self.export = False
        self.count_rows = False


class ActQuantizer(nn.Module):
    def __init__(self, n_steps: int, reservoir: int = 50_000, per_call: int = 4096):
        super().__init__()
        self.n_steps = n_steps
        self.bits: List[int] = [FULL_PRECISION] * n_steps
        self.register_buffer("scale", torch.ones(n_steps))
        self.qstate: Optional[QState] = None
        self.observing = False
        self.reservoir = reservoir
        self.per_call = per_call
        self.stats: Dict[int, Dict] = {}

    # -- state
    def step_index(self) -> int:
        if self.qstate is None:
            return 0
        return min(self.qstate.step, self.n_steps - 1)

    def reset_stats(self) -> None:
        self.stats = {}

    # -- calibration
    @torch.no_grad()
    def _observe(self, x: torch.Tensor, s: int) -> None:
        flat = x.detach().reshape(-1).abs().float()
        if flat.numel() == 0:
            return
        st = self.stats.setdefault(s, {"absmax": 0.0, "samples": []})
        st["absmax"] = max(st["absmax"], float(flat.max()))
        n_have = sum(t.numel() for t in st["samples"])
        if n_have < self.reservoir:
            take = min(self.per_call, flat.numel(), self.reservoir - n_have)
            idx = torch.randint(0, flat.numel(), (take,), device=flat.device)
            st["samples"].append(flat[idx].cpu())

    @torch.no_grad()
    def finalize(self, method: str = "mse", percentile: float = 99.99) -> None:
        """Recompute per-step scales for the current bit-widths from stored stats."""
        for s in range(self.n_steps):
            b = self.bits[s]
            st = self.stats.get(s)
            if b >= FULL_PRECISION or st is None:
                continue
            _, qmax = qrange(b, True)
            amax = max(st["absmax"], 1e-8)
            if method == "absmax" or not st["samples"]:
                clip = amax
            else:
                samples = torch.cat(st["samples"])
                if method == "percentile":
                    clip = float(torch.quantile(samples[: 1_000_000], percentile / 100.0))
                elif method == "mse":
                    data = torch.cat([samples, torch.tensor([amax])])
                    clip = float(mse_clip_search(data, b, True)) * amax
                else:
                    raise ValueError(f"unknown calibration method {method}")
            self.scale[s] = max(clip, 1e-8) / qmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.step_index()
        if self.observing:
            self._observe(x, s)
            return x
        b = self.bits[s]
        if b >= FULL_PRECISION:
            return x
        if self.qstate is not None and self.qstate.export:
            return fake_quant_export(x, self.scale[s], b)
        return fake_quant(x, self.scale[s], b, True)


class QuantLinear(nn.Module):
    def __init__(self, linear: nn.Linear, n_steps: int):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.weight = linear.weight
        self.bias = linear.bias
        self.n_steps = n_steps
        self.w_bits = FULL_PRECISION
        self.act = ActQuantizer(n_steps)
        self.register_buffer("smooth", torch.ones(self.in_features))
        self.register_buffer("lr_a", torch.zeros(self.out_features, 0))
        self.register_buffer("lr_b", torch.zeros(0, self.in_features))
        self.register_buffer("w_clip", torch.ones(self.out_features))
        self.register_buffer("chan_absmax", torch.zeros(self.in_features))
        self.rows_per_step = [0] * n_steps
        self.qstate: Optional[QState] = None

    @property
    def rank(self) -> int:
        return self.lr_a.shape[1]

    def residual_weight(self) -> torch.Tensor:
        w = self.weight * self.smooth[None, :]
        if self.rank > 0:
            w = w - self.lr_a @ self.lr_b
        return w

    def quant_weight(self) -> torch.Tensor:
        w = self.residual_weight()
        if self.w_bits >= FULL_PRECISION:
            return w
        _, qmax = qrange(self.w_bits, True)
        scale = (w.detach().abs().amax(dim=1).clamp_min(1e-12) * self.w_clip / qmax)[:, None]
        return fake_quant(w, scale, self.w_bits, True)

    def quant_weight_t(self) -> torch.Tensor:
        """Export path: quantise W^T along axis 1, so no Transpose sits after the
        DequantizeLinear (runtimes mishandle per-channel axes moved by transposes)."""
        wt = self.residual_weight().t()
        if self.w_bits >= FULL_PRECISION:
            return wt
        _, qmax = qrange(self.w_bits, True)
        scale = wt.detach().abs().amax(dim=0).clamp_min(1e-12) * self.w_clip / qmax
        return fake_quant_export(wt, scale, self.w_bits, axis=1)

    @torch.no_grad()
    def fit_weight_clip(self) -> None:
        if self.w_bits >= FULL_PRECISION:
            self.w_clip.fill_(1.0)
            return
        self.w_clip.copy_(mse_clip_search(self.residual_weight().float(), self.w_bits, True, dim=0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act.observing:
            with torch.no_grad():
                a = x.detach().reshape(-1, self.in_features).abs()
                if a.numel():
                    self.chan_absmax.copy_(torch.maximum(self.chan_absmax, a.amax(dim=0).float()))
        if self.qstate is not None and self.qstate.count_rows:
            self.rows_per_step[self.act.step_index()] += x.numel() // self.in_features
        xs = x / self.smooth
        if self.qstate is not None and self.qstate.export:
            y = torch.matmul(self.act(xs), self.quant_weight_t())
            if self.bias is not None:
                y = y + self.bias
        else:
            y = F.linear(self.act(xs), self.quant_weight(), self.bias)
        if self.rank > 0:
            y = y + F.linear(F.linear(xs, self.lr_b), self.lr_a)
        return y

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, w_bits={self.w_bits}, "
                f"a_bits={self.act.bits}, rank={self.rank}")


class QuantMHA(nn.Module):
    """Batch-first multi-head attention with explicit, quantisable projections.

    Numerically identical to nn.MultiheadAttention at full precision (tested).
    Q, K, V and the attention probabilities entering the two matmuls are
    quantised at ``matmul_bits`` (probabilities unsigned, fixed range [0, 1]).
    """

    def __init__(self, mha: nn.MultiheadAttention, n_steps: int):
        super().__init__()
        if not (mha.batch_first and mha._qkv_same_embed_dim):
            raise ValueError("QuantMHA expects batch_first attention with packed in_proj")
        E, H = mha.embed_dim, mha.num_heads
        self.embed_dim, self.num_heads, self.head_dim = E, H, E // H
        self.dropout = mha.dropout
        has_bias = mha.in_proj_bias is not None
        projs = []
        for i in range(3):
            lin = nn.Linear(E, E, bias=has_bias)
            with torch.no_grad():
                lin.weight.copy_(mha.in_proj_weight[i * E:(i + 1) * E])
                if has_bias:
                    lin.bias.copy_(mha.in_proj_bias[i * E:(i + 1) * E])
            lin.to(mha.in_proj_weight.device)
            projs.append(QuantLinear(lin, n_steps))
        self.q_proj, self.k_proj, self.v_proj = projs
        self.out_proj = QuantLinear(mha.out_proj, n_steps)
        self.q_act = ActQuantizer(n_steps)
        self.k_act = ActQuantizer(n_steps)
        self.v_act = ActQuantizer(n_steps)
        self.prob_bits = FULL_PRECISION
        self.qstate: Optional[QState] = None

    def set_matmul_bits(self, bits: int) -> None:
        for q in (self.q_act, self.k_act, self.v_act):
            q.bits = [bits] * q.n_steps
        self.prob_bits = bits

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None):
        if attn_mask is not None:
            raise NotImplementedError("attn_mask is not used by the planner")
        B, Lq, E = query.shape
        Lk = key.shape[1]
        q = self.q_proj(query).reshape(B, Lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).reshape(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).reshape(B, Lk, self.num_heads, self.head_dim).transpose(1, 2)
        q, k, v = self.q_act(q), self.k_act(k), self.v_act(v)
        scores = (q / math.sqrt(self.head_dim)) @ k.transpose(-2, -1)
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :].bool(), float("-inf"))
        p = torch.softmax(scores, dim=-1)
        if self.training and self.dropout > 0:
            p = F.dropout(p, self.dropout)
        if self.prob_bits < FULL_PRECISION:
            levels = 2 ** self.prob_bits - 1
            scale = torch.tensor(1.0 / levels, device=p.device)
            if self.qstate is not None and self.qstate.export:
                # probabilities are already in [0, 1] = [0, levels * scale]; uint8 Q/DQ
                p = torch.fake_quantize_per_tensor_affine(p, 1.0 / levels, 0, 0, 255)
            else:
                p = fake_quant(p, scale, self.prob_bits, signed=False)
        out = (p @ v).transpose(1, 2).reshape(B, Lq, E)
        return self.out_proj(out), None
