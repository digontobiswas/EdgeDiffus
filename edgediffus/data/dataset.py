"""Scene dataset on top of the teacher's preprocessed nuPlan cache (.npz).

One .npz per scenario, written by scripts/preprocess.py with the official
Diffusion Planner ``DataProcessor``. Feature layouts (ego-centric frame):

  ego_current_state      [10]          x, y, cos, sin, vx, vy, ax, ay, steer, yaw_rate
  ego_agent_future       [T, 3]        x, y, heading (rear axle)
  neighbor_agents_past   [Na, 21, 11]  x, y, cos, sin, vx, vy, width, length, onehot(3)
  neighbor_agents_future [Na, T, 3]    x, y, heading (box centre); zeros = absent
  static_objects         [S, 10]       x, y, cos, sin, width, length, onehot(4)
  lanes                  [L, 20, 12]   centre xy, segment dxdy, to-left dxdy, to-right dxdy, traffic(4)
  route_lanes            [R, 20, 12]
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.common import read_json

MODEL_KEYS = [
    "ego_current_state", "neighbor_agents_past", "lanes", "lanes_speed_limit",
    "lanes_has_speed_limit", "route_lanes", "route_lanes_speed_limit",
    "route_lanes_has_speed_limit", "static_objects",
]


class NpzSceneDataset(Dataset):
    def __init__(self, data_dir: str, list_file: Optional[str] = None, past_neighbor_num: int = 32,
                 limit: Optional[int] = None, order_seed: Optional[int] = 0):
        """``order_seed``: the scene list (sorted by map name, i.e. by city) is put in
        one fixed random order before ``limit`` is applied, so a first-N subset (the
        training-time validation batches, data.train_limit) mixes all cities and is
        the same for every run. None keeps the sorted order."""
        self.data_dir = data_dir
        if list_file is not None and os.path.isfile(list_file):
            files = read_json(list_file)
        else:
            files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npz"))
        if order_seed is not None:
            files = [files[i] for i in np.random.default_rng(int(order_seed)).permutation(len(files))]
        if limit is not None:
            files = files[: int(limit)]
        if len(files) == 0:
            raise FileNotFoundError(f"No .npz scenes in {data_dir} (list: {list_file})")
        self.files: List[str] = files
        self.past_neighbor_num = past_neighbor_num

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        path = os.path.join(self.data_dir, self.files[idx])
        with np.load(path, allow_pickle=False) as d:
            item = {
                "ego_current_state": d["ego_current_state"].astype(np.float32),
                "ego_future": d["ego_agent_future"].astype(np.float32),
                "neighbor_agents_past": d["neighbor_agents_past"][: self.past_neighbor_num].astype(np.float32),
                "neighbors_future": d["neighbor_agents_future"][: self.past_neighbor_num].astype(np.float32),
                "lanes": d["lanes"].astype(np.float32),
                "lanes_speed_limit": d["lanes_speed_limit"].astype(np.float32),
                "lanes_has_speed_limit": d["lanes_has_speed_limit"].astype(bool),
                "route_lanes": d["route_lanes"].astype(np.float32),
                "route_lanes_speed_limit": d["route_lanes_speed_limit"].astype(np.float32),
                "route_lanes_has_speed_limit": d["route_lanes_has_speed_limit"].astype(bool),
                "static_objects": d["static_objects"].astype(np.float32),
            }
            item["token"] = str(d["token"]) if "token" in d else self.files[idx]
            item["map_name"] = str(d["map_name"]) if "map_name" in d else ""
        return item


def collate_scenes(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in items[0]:
        values = [it[key] for it in items]
        if isinstance(values[0], np.ndarray):
            out[key] = torch.from_numpy(np.stack(values, axis=0))
        elif torch.is_tensor(values[0]):
            out[key] = torch.stack(values, dim=0)
        else:
            out[key] = values
    return out


def batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def prepare_batch(batch: Dict[str, Any], obs_normalizer, device: torch.device) -> Dict[str, Any]:
    """Splits a collated batch into model inputs (normalised), raw geometry and GT.

    Returns a dict with:
      inputs : normalised tensors for the planner
      raw    : the same tensors un-normalised (safety cost, rollouts)
      gt     : ego_future [B, T, 3], neighbors_future [B, Na, T, 3]
      meta   : tokens, map names
    """
    batch = batch_to_device(batch, device)
    raw = {k: batch[k] for k in MODEL_KEYS}
    inputs = obs_normalizer(raw)
    return {
        "inputs": inputs,
        "raw": raw,
        "gt": {"ego_future": batch["ego_future"], "neighbors_future": batch["neighbors_future"]},
        "meta": {"token": batch.get("token"), "map_name": batch.get("map_name")},
    }
