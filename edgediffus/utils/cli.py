"""Common command-line setup for the stage scripts."""
from __future__ import annotations

import argparse
import os
import signal
import time
from typing import List, Optional, Tuple

from .common import ensure_dir, get_device, print_env_summary, set_seed
from .config import Cfg, load_config, save_config


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="YAML config (see configs/)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config entries, e.g. --set distill.lr=5e-5 seed=1")
    p.add_argument("--run-name", default=None, help="override run_name")
    return p


def setup(args: argparse.Namespace, extra_overrides: Optional[List[str]] = None) -> Tuple[Cfg, str, object]:
    cfg = load_config(args.config, list(args.set) + list(extra_overrides or []))
    if args.run_name:
        cfg["run_name"] = args.run_name
    run_dir = ensure_dir(os.path.join(cfg.paths.runs, cfg.get("run_name", "run")))
    save_config(cfg, os.path.join(run_dir, "config.yaml"))
    set_seed(int(cfg.get("seed", 0)))
    print_env_summary()
    print(f"run dir: {run_dir}", flush=True)
    return cfg, run_dir, get_device(cfg.get("device", "cuda"))


class RunControl:
    """Stop, pause and autosave logic shared by the training loops.

    * SIGUSR1 / SIGTERM: SLURM sends USR1 15 min before the walltime (see
      ``#SBATCH --signal``). The loop saves and exits with state ``walltime``,
      leaving ``.resume_needed`` so the job script resubmits itself.
    * ``<run_dir>/STOP`` (``bash slurm/ed.sh stop <run>``): save and exit with
      state ``paused`` and no resubmission. ``ed.sh resume <run>`` continues.
    * Autosave every ``save_every_minutes`` regardless of iteration count, so a
      hard kill (``scancel``, node failure) loses at most that much work.
    ``<run_dir>/status.json`` always holds the latest state and iteration.
    """

    def __init__(self, run_dir: str, max_iters: int, save_every_minutes: float = 20.0) -> None:
        self.run_dir = run_dir
        self.max_iters = int(max_iters)
        self.stop_file = os.path.join(run_dir, "STOP")
        self.interval = float(save_every_minutes) * 60.0
        self.signalled = False
        self._last_save = time.time()
        self._last_check = 0.0
        self._file_seen = False
        for name in (".resume_needed", ".paused", ".unhealthy"):
            path = os.path.join(run_dir, name)
            if os.path.exists(path):
                os.remove(path)
        if os.path.exists(self.stop_file):
            print(f"note: {self.stop_file} exists, so this job will pause at once. "
                  f"Use `bash slurm/ed.sh resume <run>` to continue.", flush=True)
        for sig in (signal.SIGUSR1, signal.SIGTERM):
            try:
                signal.signal(sig, self._handler)
            except (ValueError, AttributeError):  # not main thread / not on this OS
                pass

    def _handler(self, signum, frame) -> None:
        print(f"received signal {signum}: saving and stopping", flush=True)
        self.signalled = True

    @property
    def stop(self) -> bool:
        now = time.time()
        if now - self._last_check > 5.0:          # cheap: at most one stat() per 5 s
            self._last_check = now
            self._file_seen = os.path.exists(self.stop_file)
        return self.signalled or self._file_seen

    def autosave_due(self) -> bool:
        return time.time() - self._last_save >= self.interval

    def saved(self) -> None:
        self._last_save = time.time()

    def write_status(self, it: int, state: str, **extra) -> None:
        import math
        from .common import write_json
        extra = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in extra.items()}
        write_json({"iter": int(it), "max_iters": self.max_iters, "state": state,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra},
                   os.path.join(self.run_dir, "status.json"))

    def unhealthy(self, it: int, reasons, summary=None) -> None:
        """A health check failed: record why, mark the run, and do not resubmit.
        The last healthy latest.pth is left as it was."""
        from .common import write_json
        write_json({"iter": int(it), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "reasons": list(reasons), "monitor": summary or {}},
                   os.path.join(self.run_dir, "health_fail.json"))
        open(os.path.join(self.run_dir, ".unhealthy"), "w").close()
        self.write_status(it, "unhealthy", reasons=list(reasons))
        print("run UNHEALTHY at iter %d, stopping (no resubmission):" % it, flush=True)
        for r in reasons:
            print("  - " + r, flush=True)
        print("the last healthy checkpoint is kept; see health_fail.json", flush=True)

    def finish(self, it: int, **extra) -> str:
        """Writes the final state and markers; returns finished | paused | walltime."""
        if it >= self.max_iters:
            state = "finished"
        elif os.path.exists(self.stop_file):
            state = "paused"
            open(os.path.join(self.run_dir, ".paused"), "w").close()
        else:
            state = "walltime"
            open(os.path.join(self.run_dir, ".resume_needed"), "w").close()
        self.write_status(it, state, **extra)
        print(f"run state: {state} at iter {it}/{self.max_iters}", flush=True)
        return state
