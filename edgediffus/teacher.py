"""Loading the released Diffusion Planner (Zheng et al., ICLR 2025) as teacher f.

The teacher's network code is imported from the official package
(``pip install -e Diffusion-Planner``); nothing here re-implements it. This
module only builds the model from ``args.json`` and loads the checkpoint.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


def _import_official():
    try:
        from diffusion_planner.model.diffusion_planner import Diffusion_Planner
        from diffusion_planner.utils.config import Config
    except ImportError as exc:  # pragma: no cover - environment problem
        raise ImportError(
            "The official Diffusion-Planner package is not importable. "
            "Run setup/install_env.sh (it installs it with `pip install -e`)."
        ) from exc
    return Diffusion_Planner, Config


def load_planner_config(args_file: str):
    """The official Config object (normalizers included). Guidance is off."""
    _, Config = _import_official()
    return Config(args_file, guidance_fn=None)


def build_planner(config) -> nn.Module:
    Diffusion_Planner, _ = _import_official()
    return Diffusion_Planner(config)


def extract_state_dict(ckpt: Dict[str, Any], use_ema: bool = True) -> Dict[str, torch.Tensor]:
    """Accepts the released checkpoint, a training checkpoint, or a bare state dict."""
    if use_ema and "ema_state_dict" in ckpt:
        state = ckpt["ema_state_dict"]
    elif "model" in ckpt and isinstance(ckpt["model"], dict):
        state = ckpt["model"]
    else:
        state = ckpt
    # Strip a DDP prefix if present.
    if all(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}
    return state


def load_teacher(args_file: str, ckpt_path: str, device: torch.device,
                 use_ema: bool = True) -> Tuple[nn.Module, Any]:
    config = load_planner_config(args_file)
    model = build_planner(config)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(extract_state_dict(ckpt, use_ema), strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, config


def clone_as_student(teacher: nn.Module) -> nn.Module:
    """Student g is initialised from f (same architecture, trainable copy)."""
    student = copy.deepcopy(teacher)
    for p in student.parameters():
        p.requires_grad_(True)
    student.train()
    return student


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
