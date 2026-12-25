"""Shared pieces of the training / evaluation scripts."""
from __future__ import annotations

import os
from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader

from .data.dataset import NpzSceneDataset, collate_scenes, prepare_batch
from .losses.safety import SafetyConfig, build_obstacles, repeat_scene, safety_cost, safety_metrics
from .metrics import MetricAccumulator, multimodal_metrics
from .quant.convert import convert_model, import_quant_state, step_setter
from .diffusion.core import dit_calls
from .sampling import SamplerSpec, draw
from .teacher import build_planner, extract_state_dict, load_planner_config, load_teacher
from .utils.common import load_checkpoint


# ----------------------------------------------------------------------------- data
def make_loader(data_dir: str, list_file: Optional[str], batch_size: int, shuffle: bool,
                workers: int = 4, limit: Optional[int] = None, drop_last: bool = False,
                seed: int = 0) -> DataLoader:
    ds = NpzSceneDataset(data_dir, list_file, limit=limit)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      collate_fn=collate_scenes, drop_last=drop_last, pin_memory=True,
                      persistent_workers=workers > 0, generator=g)


def infinite(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


# ----------------------------------------------------------------------------- models
def teacher_from_cfg(cfg, device: torch.device):
    return load_teacher(cfg.teacher.args_file, cfg.teacher.ckpt, device, cfg.teacher.get("use_ema", True))


def save_student(path: str, model, spec: SamplerSpec, extra: Optional[Dict] = None,
                 quant_state: Optional[Dict] = None) -> None:
    from .utils.common import save_checkpoint
    state = {"model": model.state_dict(), "spec": spec.__dict__, "quant": quant_state}
    state.update(extra or {})
    save_checkpoint(state, path)


def load_student(path: str, args_file: str, device: torch.device, use_ema: bool = True):
    """Rebuilds a student (quantised if the checkpoint says so). Returns (model, spec, ckpt)."""
    ckpt = load_checkpoint(path)
    spec = SamplerSpec(**ckpt["spec"])
    model = build_planner(load_planner_config(args_file))
    quant = ckpt.get("quant")
    if quant is not None:
        convert_model(model, spec.network_calls)
        model.to(device)
        import_quant_state(model, quant)
    key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
    model.load_state_dict(extract_state_dict(ckpt[key], use_ema=False), strict=True)
    model.to(device).eval()
    return model, spec, ckpt


def maybe_on_step(model) -> Optional[Callable[[int], None]]:
    return step_setter(model) if getattr(model, "_edgediffus_qstate", None) is not None else None


# ----------------------------------------------------------------------------- safety
def scene_safety_inputs(prep: Dict, k: int, scfg: SafetyConfig):
    obstacles, valid = build_obstacles(prep["raw"], prep["gt"]["neighbors_future"], scfg.include_static)
    return repeat_scene(obstacles, k), repeat_scene(valid, k), repeat_scene(prep["raw"]["lanes"], k)


def ego_safety_cost(ego_traj: torch.Tensor, prep: Dict, k: int, scfg: SafetyConfig,
                    chunk: int = 256) -> Dict[str, torch.Tensor]:
    """Per-sample safety terms for ego plans [B*K, T, 4]; chunked to bound memory."""
    obstacles, valid, lanes = scene_safety_inputs(prep, k, scfg)
    parts = [safety_cost(ego_traj[i:i + chunk], obstacles[i:i + chunk], valid[i:i + chunk],
                         lanes[i:i + chunk], scfg) for i in range(0, ego_traj.shape[0], chunk)]
    return {key: torch.cat([p[key] for p in parts]) for key in parts[0]}


# ----------------------------------------------------------------------------- evaluation
def logged_ego(gt_future: torch.Tensor) -> torch.Tensor:
    """Logged ego future [B, T, 3] (x, y, heading) -> [B, T, 4] (x, y, cos, sin)."""
    h = gt_future[..., 2]
    return torch.stack([gt_future[..., 0], gt_future[..., 1], torch.cos(h), torch.sin(h)], dim=-1)


@torch.no_grad()
def evaluate_openloop(model, spec: Optional[SamplerSpec], loader: DataLoader, normalizer, device: torch.device,
                      k: int, scfg: SafetyConfig, teacher=None, teacher_spec: Optional[SamplerSpec] = None,
                      max_batches: Optional[int] = None, seed: int = 1234, cover_thr: float = 2.0,
                      mode_radius: float = 2.0, ot=None) -> Dict[str, float]:
    """Open-loop metrics on a fixed set; with ``teacher`` also the teacher-student
    Sinkhorn divergence under paired noise. ``model=None`` scores the logged human
    driving instead (safety metrics only: a reference for what the thresholds flag)."""
    acc = MetricAccumulator()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    on_step = maybe_on_step(model) if model is not None else None
    calls = None
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        prep = prepare_batch(batch, normalizer, device)
        B = prep["gt"]["ego_future"].shape[0]
        if model is None:
            k = 1
            ego = logged_ego(prep["gt"]["ego_future"])
        else:
            before = dit_calls()
            out = draw(model, prep["inputs"], spec, k=k, generator=gen, on_step=on_step)
            if calls is None:
                calls = dit_calls() - before                         # all B*K plans share each call
            ego = out["traj"][:, 0]                                    # [B*K, T, 4]
            samples = ego[..., :2].reshape(B, k, -1, 2)
            ref = None
            if teacher is not None:
                tout = draw(teacher, prep["inputs"], teacher_spec or SamplerSpec.teacher(), k=k, z=out["z"])
                ref = tout["traj"][:, 0, :, :2].reshape(B, k, -1, 2)
            acc.add(multimodal_metrics(samples, prep["gt"]["ego_future"][..., :2], cover_thr, mode_radius, ref,
                                       ot=ot))
        obstacles, valid, lanes = scene_safety_inputs(prep, k, scfg)
        hard = safety_metrics(ego, obstacles, valid, lanes, scfg)
        soft = safety_cost(ego, obstacles, valid, lanes, scfg)
        acc.add({f"safety_{n}": v for n, v in hard.items() if n != "min_ttc"})
        acc.add({f"S_{n}": v for n, v in soft.items()})
    res = acc.summary()
    res["network_calls"] = 0 if model is None else calls      # denoiser evaluations per plan (+1 encoder pass)
    return res


def resolve(path: str) -> str:
    return os.path.expandvars(os.path.expanduser(path))
