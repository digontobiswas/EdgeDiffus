"""Checkpoint health checks: a run saves only states that pass, and stops itself
(without resubmission) when it is broken.

Every training step reports its loss and gradient norm:
  * a non-finite loss or gradient skips that update (no optimizer / EMA step)
    and is counted;
At every save point (``check``) the run must pass all of:
  * no more than ``max_nonfinite_streak`` skipped steps in a row, and at most
    ``max_nonfinite_frac`` of the last ``window`` steps skipped;
  * all parameters (and the EMA copy) finite;
  * no divergence: the mean loss of the last ``window`` steps is at most
    ``diverge_factor`` x the best window mean seen so far (checked only after
    ``min_steps`` steps, so the warm-up is not judged, and only above
    ``loss_floor``, so noise on a tiny loss is not called divergence);
  * no gradient explosion: the median gradient norm of the window is at most
    ``grad_factor`` x the smallest window median seen so far.
At every evaluation (``check_val``):
  * all validation metrics finite;
  * the selection score (teacher-student Sinkhorn) at most ``val_factor`` x the
    best one so far, unless it is still below ``val_floor``.
A failed check leaves the last healthy ``latest.pth`` untouched, writes
``health_fail.json`` and stops the run; ``ed.sh resume`` continues from that
last healthy checkpoint once the cause is fixed.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, fields
from typing import Dict, Iterable, List, Optional, Tuple

import torch


@dataclass
class HealthConfig:
    enabled: bool = True
    window: int = 200
    max_nonfinite_streak: int = 20
    max_nonfinite_frac: float = 0.05
    diverge_factor: float = 5.0
    grad_factor: float = 100.0
    min_steps: int = 1000
    val_factor: float = 10.0
    loss_floor: float = 0.05      # never call divergence below this loss (normalised units, ~1 m)
    val_floor: float = 1.0e-2     # never fail validation below this Sinkhorn value (l2 cost: ~1.2 m at 8 s)

    @classmethod
    def from_dict(cls, d) -> "HealthConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def _finite(x: float) -> bool:
    return x is not None and math.isfinite(x)


class HealthMonitor:
    def __init__(self, cfg: HealthConfig):
        self.cfg = cfg
        self.losses: deque = deque(maxlen=cfg.window)
        self.grads: deque = deque(maxlen=cfg.window)
        self.flags: deque = deque(maxlen=cfg.window)   # 1 = skipped (non-finite) step
        self.streak = 0
        self.steps = 0
        self.skipped_total = 0
        self.best_loss: Optional[float] = None
        self.best_grad: Optional[float] = None
        self.best_val: Optional[float] = None

    # -------------------------------------------------------------- per step
    def step_ok(self, loss: float, grad_norm: float) -> bool:
        """Record one step; False means: do not apply this update."""
        self.steps += 1
        ok = _finite(loss) and _finite(grad_norm)
        self.flags.append(0 if ok else 1)
        if not ok:
            self.streak += 1
            self.skipped_total += 1
            print(f"health: non-finite step (loss={loss}, grad={grad_norm}); update skipped "
                  f"[{self.streak} in a row]", flush=True)
            return False
        self.streak = 0
        self.losses.append(float(loss))
        self.grads.append(float(grad_norm))
        return True

    # -------------------------------------------------------------- at a save
    def check(self, modules: Iterable[torch.nn.Module] = (),
              tensors: Optional[Dict[str, torch.Tensor]] = None) -> Tuple[bool, List[str]]:
        if not self.cfg.enabled:
            return True, []
        c, why = self.cfg, []
        if self.streak > c.max_nonfinite_streak:
            why.append(f"{self.streak} non-finite steps in a row (limit {c.max_nonfinite_streak})")
        if len(self.flags) >= c.window // 2:
            frac = sum(self.flags) / len(self.flags)
            if frac > c.max_nonfinite_frac:
                why.append(f"{frac:.1%} of the last {len(self.flags)} steps non-finite "
                           f"(limit {c.max_nonfinite_frac:.0%})")
        for m in modules:
            for name, p in m.named_parameters():
                if not torch.isfinite(p.detach()).all():
                    why.append(f"parameter {name} has NaN/Inf")
                    break
        for name, t in (tensors or {}).items():
            if torch.is_floating_point(t) and not torch.isfinite(t).all():
                why.append(f"{name} has NaN/Inf")
                break
        if len(self.losses) >= c.window // 2:
            mean_loss = sum(self.losses) / len(self.losses)
            med_grad = sorted(self.grads)[len(self.grads) // 2]
            if self.steps >= c.min_steps and self.best_loss is not None and mean_loss > c.loss_floor \
                    and mean_loss > c.diverge_factor * max(self.best_loss, 1e-12):
                why.append(f"loss diverged: window mean {mean_loss:.4g} > {c.diverge_factor} x best "
                           f"{self.best_loss:.4g}")
            if self.steps >= c.min_steps and self.best_grad is not None \
                    and med_grad > c.grad_factor * max(self.best_grad, 1e-12):
                why.append(f"gradient exploded: window median {med_grad:.4g} > {c.grad_factor} x best "
                           f"{self.best_grad:.4g}")
            if not why:   # references only move on healthy states
                self.best_loss = mean_loss if self.best_loss is None else min(self.best_loss, mean_loss)
                self.best_grad = med_grad if self.best_grad is None else min(self.best_grad, med_grad)
        return not why, why

    def check_val(self, metrics: Dict[str, float], score_key: str = "sinkhorn_to_ref") -> Tuple[bool, List[str]]:
        if not self.cfg.enabled:
            return True, []
        why = [f"validation metric {k} = {v}" for k, v in metrics.items()
               if isinstance(v, float) and not math.isfinite(v)]
        score = metrics.get(score_key)
        if _finite(score) and self.best_val is not None and score > self.cfg.val_floor \
                and score > self.cfg.val_factor * max(self.best_val, 1e-12):
            why.append(f"validation {score_key} {score:.4g} > {self.cfg.val_factor} x best {self.best_val:.4g}")
        if not why and _finite(score):
            self.best_val = score if self.best_val is None else min(self.best_val, score)
        return not why, why

    def summary(self) -> Dict:
        return {"steps": self.steps, "skipped_total": self.skipped_total, "streak": self.streak,
                "window_mean_loss": (sum(self.losses) / len(self.losses)) if self.losses else None,
                "best_window_loss": self.best_loss, "best_grad_median": self.best_grad,
                "best_val": self.best_val}

    # -------------------------------------------------------------- resume
    def state_dict(self) -> Dict:
        return {"steps": self.steps, "skipped_total": self.skipped_total, "best_loss": self.best_loss,
                "best_grad": self.best_grad, "best_val": self.best_val}

    def load_state_dict(self, d: Optional[Dict]) -> None:
        for k, v in (d or {}).items():
            setattr(self, k, v)
