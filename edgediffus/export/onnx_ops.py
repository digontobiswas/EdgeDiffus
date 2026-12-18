"""ONNX symbolic for aten::atan2, which torch 2.0's exporter lacks (the
teacher's lane encoder uses it). Matches torch.atan2 for all signs and zeros:

    atan2(y, x) = atan(y / x')  +  pi * sign_y * [x < 0],   x' = x (or tiny if x == 0)
"""
from __future__ import annotations

import math

import torch

_DONE = False


def _atan2(g, y, x):
    def const(v):
        return g.op("Constant", value_t=torch.tensor(v, dtype=torch.float32))

    zero = const(0.0)
    x_is_zero = g.op("Equal", x, zero)
    x_safe = g.op("Where", x_is_zero, const(1e-30), x)
    base = g.op("Atan", g.op("Div", y, x_safe))
    y_nonneg = g.op("Not", g.op("Less", y, zero))
    shift = g.op("Where", y_nonneg, const(math.pi), const(-math.pi))
    corr = g.op("Where", g.op("Less", x, zero), shift, zero)
    return g.op("Add", base, corr)


def register(opset: int) -> None:
    global _DONE
    if _DONE:
        return
    try:
        torch.onnx.register_custom_op_symbolic("aten::atan2", _atan2, opset)
    except Exception:  # newer torch versions already support atan2
        pass
    _DONE = True
