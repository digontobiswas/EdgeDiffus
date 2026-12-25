"""C1: distil the 10-step teacher into a 1-2 step student with the OT loss.

    python scripts/train_distill.py --config configs/distill.yaml [--set student.n_steps=1]

Resumes automatically from <run_dir>/latest.pth. Writes best.pth (selected on
validation teacher-student Sinkhorn divergence, i.e. distillation fidelity).
"""
from __future__ import annotations

import copy
import os
from contextlib import nullcontext
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.diffusion.core import dit_x0, fix_current_state  # noqa: E402
from edgediffus.losses.sinkhorn import OTConfig  # noqa: E402
from edgediffus.engine import evaluate_openloop, infinite, make_loader, teacher_from_cfg  # noqa: E402
from edgediffus.health import HealthConfig, HealthMonitor  # noqa: E402
from edgediffus.losses.distill import agent_weights, c1_loss  # noqa: E402
from edgediffus.losses.safety import SafetyConfig  # noqa: E402
from edgediffus.data.dataset import prepare_batch  # noqa: E402
from edgediffus.sampling import SamplerSpec, draw, future_only  # noqa: E402
from edgediffus.teacher import clone_as_student, count_parameters  # noqa: E402
from edgediffus.utils.cli import RunControl, base_parser, setup  # noqa: E402
from edgediffus.utils.common import (EMA, JsonlLogger, MeanTracker, load_checkpoint, resume_seed,  # noqa: E402
                                     save_checkpoint, set_seed, warn_changed_settings, write_json)
from edgediffus.utils.schedule import warmup_cosine  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, run_dir, device = setup(args)
    dc = cfg.distill
    teacher, tcfg = teacher_from_cfg(cfg, device)
    normalizer = tcfg.observation_normalizer
    print(f"teacher parameters: {count_parameters(teacher):,}", flush=True)

    student = clone_as_student(teacher)
    student.eval()  # dropout off; gradients still flow
    spec = SamplerSpec.student(int(cfg.student.n_steps), cfg.student.get("times"))
    tspec = SamplerSpec.teacher(int(cfg.teacher.steps))
    print(f"student: {spec.n_steps} step(s) at t = {spec.resolved_times()}", flush=True)

    val_loader = make_loader(cfg.data.val_dir, cfg.data.val_list, cfg.eval.batch_size, False,
                             cfg.data.workers)
    scfg = SafetyConfig.from_dict(cfg.safety)
    ot_cfg = OTConfig.from_cfg(cfg)          # shared by the loss and sinkhorn_to_ref

    opt = torch.optim.AdamW(student.parameters(), lr=dc.lr, weight_decay=dc.weight_decay)
    sched = warmup_cosine(opt, dc.warmup_iters, dc.max_iters)
    ema = EMA(student, dc.ema_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(dc.amp) and device.type == "cuda")
    start, best = 0, float("inf")
    health = HealthMonitor(HealthConfig.from_dict(cfg.get("health")))

    latest = os.path.join(run_dir, "latest.pth")
    if os.path.isfile(latest):
        ck = load_checkpoint(latest)
        student.load_state_dict(ck["model"])
        ema.load_state_dict({k: v.to(device) for k, v in ck["ema"].items()})
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best = ck["iter"], ck.get("best", best)
        health.load_state_dict(ck.get("health"))
        print(f"resumed from iter {start}", flush=True)
        warn_changed_settings(ck.get("config"), cfg.to_dict(), ("distill", "ot", "student", "teacher"))
    # New batch order and noise after a resume (seed + 7919 * start), still reproducible.
    run_seed = resume_seed(cfg.seed, start)
    set_seed(run_seed)
    train_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, dc.batch_size, True,
                               cfg.data.workers, cfg.data.get("train_limit"), drop_last=True, seed=run_seed)

    def save(path: str, it: int) -> None:
        save_checkpoint({"model": student.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                         "scheduler": sched.state_dict(), "iter": it, "best": best, "spec": spec.__dict__,
                         "quant": None, "config": cfg.to_dict(), "health": health.state_dict()}, path)

    def healthy_save(path: str, it: int) -> None:
        """Save only a healthy state; otherwise stop the run (exit 3, no resubmission)."""
        ok, why = health.check([student], ema.state_dict())
        if not ok:
            stop.unhealthy(it, why, health.summary())
            sys.exit(3)
        save(path, it)

    eval_model = copy.deepcopy(student).eval()
    logger = JsonlLogger(os.path.join(run_dir, "train_log.jsonl"))
    tracker = MeanTracker()
    stop = RunControl(run_dir, dc.max_iters, cfg.get_path("runtime.save_every_minutes", 20))
    k = int(dc.k)
    data_iter = infinite(train_loader)
    rng = random.Random(run_seed)

    it = start
    while it < dc.max_iters and not stop.stop:
        prep = prepare_batch(next(data_iter), normalizer, device)
        with torch.no_grad():
            t_out = draw(teacher, prep["inputs"], tspec, k=k, return_path=dc.lambda_cons > 0)
        with (torch.autocast(device_type="cuda", dtype=torch.float16) if scaler.is_enabled() else nullcontext()):
            s_out = draw(student, prep["inputs"], spec, k=k, z=t_out["z"])
            cond_k = s_out["cond_k"]
            weights = agent_weights(cond_k.neighbor_current_mask, dc.ego_weight, dc.neighbor_weight)
            cons_pred = None
            if dc.lambda_cons > 0:
                n = rng.randint(1, len(t_out["path"]) - 2)
                t_n, x_n = t_out["path"][n]
                cons_pred = future_only(fix_current_state(dit_x0(student, x_n, t_n, cond_k), cond_k))
        losses = c1_loss(s_out["fut"].float(), t_out["fut"], weights, k, dc,
                         None if cons_pred is None else cons_pred.float(), ot=ot_cfg)
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), dc.grad_clip)
        step_ok = health.step_ok(float(losses["total"]), float(gnorm))
        if step_ok:
            scaler.step(opt)                 # a NaN/Inf step is skipped, not applied
        scaler.update()
        sched.step()
        if step_ok:
            ema.update(student)
        it += 1
        tracker.update({**{f"loss_{n}": v for n, v in losses.items()}, "grad_norm": gnorm})

        if it % dc.log_every == 0:
            logger.log({"iter": it, "lr": sched.get_last_lr()[0], **tracker.means()})
            tracker.reset()
        if it % dc.eval_every == 0 or it == dc.max_iters:
            eval_model.load_state_dict(ema.state_dict())
            metrics = evaluate_openloop(eval_model, spec, val_loader, normalizer, device, int(cfg.eval.k), scfg,
                                        teacher=teacher, teacher_spec=tspec, max_batches=dc.eval_batches,
                                        seed=cfg.eval.seed, cover_thr=cfg.eval.cover_thr,
                                        mode_radius=cfg.eval.mode_radius, ot=ot_cfg)
            logger.log({"iter": it, "split": "val", **{f"val_{k_}": v for k_, v in metrics.items()}})
            ok, why = health.check_val(metrics)
            if not ok:
                stop.unhealthy(it, why, health.summary())
                sys.exit(3)
            score = metrics.get("sinkhorn_to_ref", metrics["minADE"])
            if score < best:
                best = score
                healthy_save(os.path.join(run_dir, "best.pth"), it)
                write_json({"iter": it, **metrics}, os.path.join(run_dir, "best_val.json"))
        if it % dc.save_every == 0 or stop.autosave_due():
            healthy_save(latest, it)
            stop.saved()
            stop.write_status(it, "running", best=best)
    healthy_save(latest, it)
    if not os.path.isfile(os.path.join(run_dir, "best.pth")):
        healthy_save(os.path.join(run_dir, "best.pth"), it)
    stop.finish(it, best=best, health=health.summary())
    print(f"done at iter {it}; best val Sinkhorn {best:.5g}", flush=True)


if __name__ == "__main__":
    main()
