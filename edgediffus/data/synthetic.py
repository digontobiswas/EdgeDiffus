"""Synthetic scenes and a tiny teacher, for unit tests and pipeline smoke runs.

Nothing here is used for results. It lets every stage run end to end on a
laptop CPU (or as a 5-minute SLURM check) before touching nuPlan.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

from ..utils.common import ensure_dir, write_json

NORMALIZATION = {
    "ego": {"mean": [10, 0, 0, 0], "std": [20, 20, 1, 1]},
    "neighbor": {"mean": [10, 0, 0, 0], "std": [20, 20, 1, 1]},
    "ego_current_state": {"mean": [10, 0, 0, 0, 0, 0, 0, 0, 0, 0], "std": [20, 20, 1, 1, 20, 20, 20, 20, 1, 1]},
    "neighbor_agents_past": {"mean": [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                             "std": [20, 20, 1, 1, 20, 20, 20, 20, 1, 1, 1]},
    "static_objects": {"mean": [10, 0, 0, 0, 0, 0, 0, 0, 0, 0], "std": [20, 20, 1, 1, 20, 20, 1, 1, 1, 1]},
    "lanes": {"mean": [10] + [0] * 11, "std": [20] * 8 + [1] * 4},
    "lanes_speed_limit": {"mean": [0], "std": [20]},
    "route_lanes": {"mean": [10] + [0] * 11, "std": [20] * 8 + [1] * 4},
    "route_lanes_speed_limit": {"mean": [0], "std": [20]},
}


def tiny_args(future_len: int = 80, agent_num: int = 32, static_num: int = 5, lane_num: int = 70,
              route_num: int = 25, lane_len: int = 20, predicted_neighbor_num: int = 10,
              hidden_dim: int = 64, depth: int = 2, heads: int = 2) -> Dict:
    """An args.json in the teacher's format, with a small network."""
    p = predicted_neighbor_num
    state_mean = [[NORMALIZATION["ego"]["mean"]]] + [[NORMALIZATION["neighbor"]["mean"]]] * p
    state_std = [[NORMALIZATION["ego"]["std"]]] + [[NORMALIZATION["neighbor"]["std"]]] * p
    obs = {k: v for k, v in NORMALIZATION.items() if k not in ("ego", "neighbor")}
    return {
        "future_len": future_len, "time_len": 21, "agent_state_dim": 11, "agent_num": agent_num,
        "static_objects_state_dim": 10, "static_objects_num": static_num, "lane_len": lane_len,
        "lane_state_dim": 12, "lane_num": lane_num, "map_len": 10, "map_state_dim": 4, "map_num": 5,
        "route_len": lane_len, "route_state_dim": 12, "route_num": route_num,
        "encoder_drop_path_rate": 0.1, "decoder_drop_path_rate": 0.1, "device": "cpu",
        "encoder_depth": depth, "decoder_depth": depth, "num_heads": heads, "hidden_dim": hidden_dim,
        "diffusion_model_type": "x_start", "predicted_neighbor_num": p,
        "state_normalizer": {"mean": state_mean, "std": state_std},
        "observation_normalizer": obs,
    }


def _polyline(x0: float, y: float, length: float, n: int) -> np.ndarray:
    xs = np.linspace(x0, x0 + length, n)
    return np.stack([xs, np.full_like(xs, y)], axis=-1)


def make_scene(rng: np.random.Generator, args: Dict, lane_width: float = 3.6) -> Dict[str, np.ndarray]:
    """A straight multi-lane road along +x with the ego in the middle lane."""
    T = args["future_len"]
    Na, S, L, R, LL = (args["agent_num"], args["static_objects_num"], args["lane_num"],
                       args["route_num"], args["lane_len"])
    speed = rng.uniform(3.0, 15.0)
    dt = 0.1
    ts = np.arange(1, T + 1) * dt
    lateral = rng.choice([-lane_width, 0.0, lane_width]) * rng.uniform(0, 1) * (ts / ts[-1]) ** 2
    ego_future = np.stack([speed * ts, lateral, np.zeros(T)], axis=-1).astype(np.float32)
    ego_current = np.array([0, 0, 1, 0, speed, 0, 0, 0, 0, 0], dtype=np.float32)

    neighbors_past = np.zeros((Na, 21, 11), dtype=np.float32)
    neighbors_future = np.zeros((Na, T, 3), dtype=np.float32)
    n_agents = int(rng.integers(2, min(Na, 12)))
    for i in range(n_agents):
        lane_y = rng.choice([-lane_width, 0.0, lane_width])
        x0 = rng.uniform(8.0, 60.0) * rng.choice([1, -1], p=[0.8, 0.2])
        v = rng.uniform(0.0, 14.0)
        past_t = np.arange(-20, 1) * dt
        neighbors_past[i, :, 0] = x0 + v * past_t
        neighbors_past[i, :, 1] = lane_y
        neighbors_past[i, :, 2] = 1.0
        neighbors_past[i, :, 4] = v
        neighbors_past[i, :, 6] = 2.0   # width
        neighbors_past[i, :, 7] = 4.8   # length
        neighbors_past[i, :, 8] = 1.0   # vehicle
        neighbors_future[i, :, 0] = x0 + v * ts
        neighbors_future[i, :, 1] = lane_y
    order = np.argsort(np.hypot(neighbors_past[:n_agents, -1, 0], neighbors_past[:n_agents, -1, 1]))
    neighbors_past[:n_agents] = neighbors_past[order]
    neighbors_future[:n_agents] = neighbors_future[order]

    static = np.zeros((S, 10), dtype=np.float32)
    if rng.uniform() < 0.5:
        static[0] = [rng.uniform(20, 70), 2.2 * lane_width, 1, 0, 0.5, 0.5, 1, 0, 0, 0]

    lanes = np.zeros((L, LL, 12), dtype=np.float32)
    for j, lane_y in enumerate([-lane_width, 0.0, lane_width]):
        for k in range(3):
            pts = _polyline(-20.0 + 40.0 * k, lane_y, 40.0, LL)
            vec = np.diff(pts, axis=0, append=pts[-1:])
            vec[-1] = 0
            row = j * 3 + k
            lanes[row, :, 0:2] = pts
            lanes[row, :, 2:4] = vec
            lanes[row, :, 4:6] = [0.0, lane_width / 2]
            lanes[row, :, 6:8] = [0.0, -lane_width / 2]
            lanes[row, :, 8 + 3] = 1.0  # traffic light "unknown"
    route = np.zeros((R, LL, 12), dtype=np.float32)
    route[:3] = lanes[3:6]
    return {
        "map_name": "synthetic", "token": f"{rng.integers(1 << 40):010x}",
        "ego_current_state": ego_current, "ego_agent_future": ego_future,
        "neighbor_agents_past": neighbors_past, "neighbor_agents_future": neighbors_future,
        "static_objects": static, "lanes": lanes,
        "lanes_speed_limit": np.full((L, 1), 15.0, dtype=np.float32),
        "lanes_has_speed_limit": np.ones((L, 1), dtype=bool),
        "route_lanes": route,
        "route_lanes_speed_limit": np.full((R, 1), 15.0, dtype=np.float32),
        "route_lanes_has_speed_limit": np.ones((R, 1), dtype=bool),
    }


def write_synthetic_cache(out_dir: str, n: int, args: Dict, seed: int = 0,
                          list_path: Optional[str] = None) -> str:
    ensure_dir(out_dir)
    rng = np.random.default_rng(seed)
    names = []
    for _ in range(n):
        scene = make_scene(rng, args)
        name = f"{scene['map_name']}_{scene['token']}.npz"
        np.savez(os.path.join(out_dir, name), **scene)
        names.append(name)
    list_path = list_path or os.path.join(out_dir, "list.json")
    write_json(names, list_path)
    return list_path


def write_tiny_teacher(out_dir: str, seed: int = 0, **kwargs) -> Dict[str, str]:
    """Writes args.json + a randomly initialised model.pth in the released format."""
    import torch

    from ..teacher import build_planner, load_planner_config

    ensure_dir(out_dir)
    args_path = os.path.join(out_dir, "args.json")
    with open(args_path, "w", encoding="utf-8") as f:
        json.dump(tiny_args(**kwargs), f)
    torch.manual_seed(seed)
    model = build_planner(load_planner_config(args_path))
    # Give the zero-initialised adaLN / output layers small random weights so
    # that the random teacher produces non-trivial, noise-dependent outputs.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 1 and torch.count_nonzero(p) == 0:
                p.normal_(0.0, 0.02)
    state = {"module." + k: v for k, v in model.state_dict().items()}
    ckpt_path = os.path.join(out_dir, "model.pth")
    torch.save({"model": state, "ema_state_dict": state}, ckpt_path)
    return {"args": args_path, "ckpt": ckpt_path}
