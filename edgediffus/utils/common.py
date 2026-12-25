"""Small shared helpers: seeding, logging, checkpoints, timing."""
from __future__ import annotations

import fnmatch
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


def resume_seed(seed: int, it: int) -> int:
    """Seed for a run (re)started at iteration ``it``: the configured seed on a fresh
    start, a different but reproducible one after a resume, so a restarted job does
    not replay the batches and noise it already trained on."""
    return int(seed) if int(it) == 0 else int(seed) + 7919 * int(it)


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(pref: str = "cuda") -> torch.device:
    if pref.startswith("cuda") and torch.cuda.is_available():
        return torch.device(pref)
    return torch.device("cpu")


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def git_revision() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root,
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


class JsonlLogger:
    """Appends one JSON record per line; also echoes a compact line to stdout."""

    def __init__(self, path: str, echo: bool = True):
        ensure_dir(os.path.dirname(os.path.abspath(path)))
        self.path = path
        self.echo = echo

    def log(self, record: Dict[str, Any]) -> None:
        record = {k: _to_jsonable(v) for k, v in record.items()}
        record.setdefault("time", time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        if self.echo:
            parts = []
            for k, v in record.items():
                if k == "time":
                    continue
                parts.append(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}")
            print(" | ".join(parts), flush=True)


def _to_jsonable(v: Any) -> Any:
    if isinstance(v, torch.Tensor):
        return v.detach().cpu().item() if v.numel() == 1 else v.detach().cpu().tolist()
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def write_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_jsonable)
    os.replace(tmp, path)


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def file_id(path: str) -> Dict[str, Any]:
    st = os.stat(path)
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime": int(st.st_mtime)}


def archive_if_inputs_changed(run_dir: str, inputs: Dict[str, Any], outputs: List[str]) -> Optional[str]:
    """Restartable stages skip finished work. That is only right while the inputs are
    the same, so ``inputs`` (checkpoint identity + settings that change the numbers) is
    kept in inputs.json. If it differs, files matching ``outputs`` (fnmatch) move to
    superseded_<time>/ and the stage starts afresh. Returns that folder, or None."""
    path = os.path.join(run_dir, "inputs.json")
    inputs = json.loads(json.dumps(inputs))
    old = read_json(path) if os.path.isfile(path) else None
    moved = None
    if old != inputs:
        names = [n for n in sorted(os.listdir(run_dir)) if any(fnmatch.fnmatch(n, p) for p in outputs)]
        if names:
            moved = os.path.join(run_dir, time.strftime("superseded_%Y%m%d_%H%M%S"))
            os.makedirs(moved)
            for n in names + (["inputs.json"] if old is not None else []):
                os.replace(os.path.join(run_dir, n), os.path.join(moved, n))
            print(f"inputs changed since the earlier results: moved them to {moved}", flush=True)
        write_json(inputs, path)
    return moved


def warn_changed_settings(old: Optional[Dict], new: Dict, sections: Sequence[str]) -> List[str]:
    """A resumed run continues with the *current* config. Say loudly what differs from
    the config stored in the checkpoint, so a loss is not switched mid-run unnoticed."""
    def flat(d, pre=""):
        out = {}
        for k, v in (d or {}).items():
            out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
        return out
    a = flat({s: (old or {}).get(s) or {} for s in sections})
    b = flat({s: new.get(s) or {} for s in sections})
    diff = [f"{k}: {a.get(k)} -> {b.get(k)}" for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]
    if diff:
        print("WARNING: resuming with settings that differ from the checkpoint's:\n  " + "\n  ".join(diff)
              + "\n  To train from scratch with the new settings, use another RUN= name.", flush=True)
    return diff


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    """Atomic save: a job killed at walltime never leaves a half-written file."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, map_location: Any = "cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location)


class MeanTracker:
    def __init__(self) -> None:
        self.sums: Dict[str, float] = defaultdict(float)
        self.counts: Dict[str, int] = defaultdict(int)

    def update(self, values: Dict[str, Any], n: int = 1) -> None:
        for k, v in values.items():
            if isinstance(v, torch.Tensor):
                v = v.detach().float().mean().item()
            self.sums[k] += float(v) * n
            self.counts[k] += n

    def means(self) -> Dict[str, float]:
        return {k: self.sums[k] / max(self.counts[k], 1) for k in self.sums}

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()


class EMA:
    """Exponential moving average of parameters (buffers are copied)."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow

    def load_state_dict(self, state: Dict[str, torch.Tensor]) -> None:
        self.shadow = {k: v.clone() for k, v in state.items()}


def print_env_summary() -> None:
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | "
          f"cuda available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  gpu{i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, sm_{p.major}{p.minor}", flush=True)
    print(f"  git revision: {git_revision()}", flush=True)


def cuda_sync(device: Optional[torch.device]) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
