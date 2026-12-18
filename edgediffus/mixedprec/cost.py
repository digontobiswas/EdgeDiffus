"""Cost model for a bit configuration.

  memory  weight bytes:  sum_l params_l * w_l / 8   (+ 16-bit low-rank branch)
  bops    bit-operations per plan:  sum_l sum_s rows_{l,s} * in_l * out_l * w_l * a_{l,s}

``rows_{l,s}`` (tokens a layer processes at step s for one plan) is measured by
running the sampler once (``quant.convert.measure_rows``). BOPs is the usual
hardware-agnostic latency proxy; the real latency comes from the profiler.
"""
from __future__ import annotations

from typing import Dict, List

from ..quant.fake import FULL_PRECISION


def layer_table(model, rows: Dict[str, List[float]]) -> Dict[str, Dict]:
    from ..quant.convert import quant_layers
    table = {}
    for name, layer in quant_layers(model).items():
        table[name] = {
            "in": layer.in_features, "out": layer.out_features,
            "params": layer.in_features * layer.out_features,
            "rank": layer.rank, "rows": list(rows.get(name, [0.0] * layer.n_steps)),
        }
    return table


def _eff(bits: int) -> int:
    return min(int(bits), FULL_PRECISION)


def option_cost(info: Dict, w: int, a: List[int], kind: str) -> float:
    if kind == "memory":
        lowrank = info["rank"] * (info["in"] + info["out"]) * 16 / 8
        return info["params"] * _eff(w) / 8 + lowrank
    if kind == "bops":
        macs = info["in"] * info["out"]
        lr = info["rank"] * (info["in"] + info["out"])
        return sum(r * (macs * _eff(w) * _eff(ab) + lr * 16 * 16) for r, ab in zip(info["rows"], a))
    raise ValueError(f"unknown cost kind {kind}")


def config_cost(table: Dict[str, Dict], bit_cfg: Dict, kind: str) -> float:
    total = 0.0
    for name, info in table.items():
        spec = bit_cfg.get(name, {"w": FULL_PRECISION, "a": [FULL_PRECISION] * len(info["rows"])})
        a = spec["a"] if isinstance(spec["a"], list) else [spec["a"]] * len(info["rows"])
        total += option_cost(info, spec["w"], a, kind)
    return total
