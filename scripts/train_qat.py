"""C3: closed-loop quantisation-aware fine-tuning.

    python scripts/train_qat.py --config configs/qat.yaml
    QAT_BITS=runs/mixed_s2_seed0/alloc_bops_w4a8_safety.json python scripts/train_qat.py --config configs/qat.yaml

L_C3 = L_traj(g_q, f) + lambda_d * L_OT(g_q, g) + lambda_s * S(tau_{g_q})

g_q is the quantised student (straight-through gradients, optionally learnable
activation scales), f the teacher (ODE targets), g the full-precision student.
Every ``dagger_every`` iterations g_q drives ``dagger_scenes`` training scenes in
closed loop (log replay); the visited states go into a replay buffer and are
mixed into later batches, where the teacher labels them online.
"""
from __future__ import annotations

import copy
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.buffer import SceneBuffer, concat_preps, slice_prep  # noqa: E402
from edgediffus.data.dataset import prepare_batch  # noqa: E402
from edgediffus.losses.sinkhorn import OTConfig  # noqa: E402
from edgediffus.engine import (ego_safety_cost, evaluate_openloop, infinite, load_student, make_loader,  # noqa: E402
                               save_student, teacher_from_cfg)
from edgediffus.health import HealthConfig, HealthMonitor  # noqa: E402
from edgediffus.losses.distill import agent_weights, ot_loss, traj_loss  # noqa: E402
from edgediffus.losses.safety import SafetyConfig  # noqa: E402
from edgediffus.quant.convert import (act_quantizers, apply_bits, apply_uniform_bits, calibrate,  # noqa: E402
                                      convert_model, export_quant_state, step_setter)
from edgediffus.rollout import closed_loop_rollout  # noqa: E402
from edgediffus.sampling import SamplerSpec, draw  # noqa: E402
from edgediffus.utils.cli import RunControl, base_parser, setup  # noqa: E402
from edgediffus.utils.common import (JsonlLogger, MeanTracker, load_checkpoint, read_json,  # noqa: E402
                                     resume_seed, set_seed, warn_changed_settings, write_json)
from edgediffus.utils.schedule import warmup_cosine  # noqa: E402

from run_ptq import calibration_batches, make_run_fn  # noqa: E402


def apply_bit_spec(model, spec_str: str, matmul_bits: int, keep_fp=()):
    """'uniform:W:A' (layers in quant.keep_fp stay FP) or an allocation JSON
    (which already lists its full-precision layers)."""
    if spec_str.startswith("uniform:"):
        _, w, a = spec_str.split(":")
        return apply_uniform_bits(model, int(w), int(a), matmul_bits, keep_fp)
    bits = read_json(spec_str)
    bits = bits.get("bits", bits)
    apply_bits(model, bits, matmul_bits)
    return bits


def make_scales_learnable(model) -> list:
    params = []
    for q in act_quantizers(model):
        if isinstance(q.scale, nn.Parameter):
            params.append(q.scale)
            continue
        value = q.scale.detach().clone()
        del q._buffers["scale"]
        q.scale = nn.Parameter(value)
        params.append(q.scale)
    return params


@torch.no_grad()
def rollout_deviation(model, loader, normalizer, device, n_batches, n_replans, exec_steps):
    on_step = step_setter(model)
    spec = model._edgediffus_spec
    devs = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        prep = prepare_batch(batch, normalizer, device)
        res = closed_loop_rollout(lambda inp: draw(model, inp, spec, k=1, on_step=on_step)["traj"][:, 0],
                                  prep, normalizer, n_replans, exec_steps)
        devs.append(res["deviation"].cpu())
    d = torch.cat(devs)
    return {f"rollout_dev_{(r + 1) * exec_steps / 10:.0f}s": float(d[:, r].mean()) for r in range(d.shape[1])}


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, run_dir, device = setup(args)
    qc = cfg.qat
    teacher, tcfg = teacher_from_cfg(cfg, device)
    normalizer = tcfg.observation_normalizer
    fp_student, spec, _ = load_student(cfg.student_ckpt, cfg.teacher.args_file, device)
    for p in fp_student.parameters():
        p.requires_grad_(False)
    tspec = SamplerSpec.teacher(int(cfg.teacher.steps))
    scfg = SafetyConfig.from_dict(cfg.safety)
    ot_cfg = OTConfig.from_cfg(cfg)          # shared by the loss and sinkhorn_to_ref

    # quantised student, calibrated
    model = copy.deepcopy(fp_student)
    convert_model(model, spec.network_calls)
    model.to(device)
    bits = apply_bit_spec(model, str(cfg.bits), int(qc.matmul_bits),
                          list(cfg.get_path("quant.keep_fp", []) or []))
    calib = calibration_batches(cfg, qc, normalizer, device)
    calibrate(model, make_run_fn(model, spec, calib, int(qc.calib_k), device, cfg.seed), scheme=qc.scheme,
              smooth_alpha=qc.smooth_alpha, rank=int(qc.svd_rank), act_method=qc.act_method)
    for q in act_quantizers(model):
        q.stats = {}
    model._edgediffus_spec = spec
    for p in model.parameters():
        p.requires_grad_(True)
    scale_params = make_scales_learnable(model) if qc.learn_act_scale else []
    scale_ids = {id(p) for p in scale_params}
    weight_params = [p for p in model.parameters() if id(p) not in scale_ids]
    groups = [{"params": weight_params, "lr": qc.lr}]
    if scale_params:
        groups.append({"params": scale_params, "lr": qc.scale_lr})
    opt = torch.optim.AdamW(groups, weight_decay=qc.weight_decay)
    sched = warmup_cosine(opt, qc.warmup_iters, qc.max_iters)
    model.eval()  # dropout off, fake-quant on
    on_step = step_setter(model)

    train_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, qc.batch_size, True, cfg.data.workers,
                               cfg.data.get("train_limit"), drop_last=True, seed=cfg.seed + 1)
    dagger_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, qc.dagger_scenes, True,
                                cfg.data.workers, cfg.data.get("train_limit"), drop_last=True, seed=cfg.seed + 2)
    val_loader = make_loader(cfg.data.val_dir, cfg.data.val_list, cfg.eval.batch_size, False, cfg.data.workers)
    buffer = SceneBuffer(int(qc.buffer_size), cfg.seed)
    logger = JsonlLogger(os.path.join(run_dir, "train_log.jsonl"))
    tracker = MeanTracker()
    stop = RunControl(run_dir, qc.max_iters, cfg.get_path("runtime.save_every_minutes", 20))
    k = int(qc.k)
    safety_ref = str(qc.get("safety_ref", "none"))
    if safety_ref not in ("none", "teacher"):
        raise ValueError(f"qat.safety_ref {safety_ref!r} (none | teacher)")
    data_iter, dagger_iter = infinite(train_loader), infinite(dagger_loader)

    start, best = 0, float("inf")
    health = HealthMonitor(HealthConfig.from_dict(cfg.get("health")))
    latest = os.path.join(run_dir, "latest.pth")

    def quant_state():
        st = export_quant_state(model)
        for layer_state in st["layers"].values():
            layer_state["act_stats"] = {}
        st.pop("matmul_stats", None)
        return st

    def save(path, it):
        save_student(path, model, spec, quant_state=quant_state(),
                     extra={"iter": it, "best": best, "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(), "bits": bits, "config": cfg.to_dict(),
                            "health": health.state_dict()})

    def healthy_save(path, it):
        """Save only a healthy state; otherwise stop the run (exit 3, no resubmission)."""
        ok, why = health.check([model], {n: b for n, b in model.named_buffers()})
        if not ok:
            stop.unhealthy(it, why, health.summary())
            sys.exit(3)
        save(path, it)

    if os.path.isfile(latest):
        ck = load_checkpoint(latest)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start, best = ck["iter"], ck.get("best", best)
        health.load_state_dict(ck.get("health"))
        print(f"resumed from iter {start} (replay buffer starts empty)", flush=True)
        warn_changed_settings(ck.get("config"), cfg.to_dict(), ("qat", "ot", "safety", "quant", "student", "teacher"))
        # New batch order and noise after a resume (seed + 7919 * start), still reproducible.
        run_seed = resume_seed(cfg.seed, start)
        set_seed(run_seed)
        train_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, qc.batch_size, True, cfg.data.workers,
                                   cfg.data.get("train_limit"), drop_last=True, seed=run_seed + 1)
        dagger_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, qc.dagger_scenes, True,
                                    cfg.data.workers, cfg.data.get("train_limit"), drop_last=True,
                                    seed=run_seed + 2)
        data_iter = infinite(train_loader)
        dagger_iter = infinite(dagger_loader)

    it = start
    while it < qc.max_iters and not stop.stop:
        prep = prepare_batch(next(data_iter), normalizer, device)
        n_buf = int(round(qc.buffer_fraction * qc.batch_size)) if (qc.dagger and len(buffer) > 0) else 0
        if n_buf > 0:
            prep = concat_preps(slice_prep(prep, qc.batch_size - n_buf), buffer.sample(n_buf, device))
        with torch.no_grad():
            t_out = draw(teacher, prep["inputs"], tspec, k=k)
            g_out = draw(fp_student, prep["inputs"], spec, k=k, z=t_out["z"])
        q_out = draw(model, prep["inputs"], spec, k=k, z=t_out["z"], on_step=on_step)
        weights = agent_weights(q_out["cond_k"].neighbor_current_mask, qc.ego_weight, qc.neighbor_weight)
        l_traj = traj_loss(q_out["fut"], t_out["fut"], weights, qc.traj_kind)
        l_ot = ot_loss(q_out["fut"][:, 0, :, :2], g_out["fut"][:, 0, :, :2], k, ot_cfg) \
            if qc.lambda_d > 0 else torch.zeros((), device=device)
        l_s = torch.zeros((), device=device)
        if qc.lambda_s > 0:
            s_q = ego_safety_cost(q_out["traj"][:, 0], prep, k, scfg)["total"]          # [B*K]
            if safety_ref == "teacher":        # same scene, same noise: pay only for being less safe
                with torch.no_grad():
                    s_t = ego_safety_cost(t_out["traj"][:, 0], prep, k, scfg)["total"]
                s_q = torch.relu(s_q - s_t)
            l_s = s_q.mean()
        loss = l_traj + qc.lambda_d * l_ot + qc.lambda_s * l_s
        if qc.lambda_s > 0 and (it + 1) % qc.log_every == 0:
            # How hard each term pulls on the plans: tune lambda_s so this stays around or below 1.
            g_t = torch.autograd.grad(l_traj, q_out["x0"], retain_graph=True)[0].norm()
            g_s = torch.autograd.grad(qc.lambda_s * l_s, q_out["x0"], retain_graph=True)[0].norm()
            tracker.update({"safety_to_traj_grad": g_s / g_t.clamp_min(1e-12)})
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), qc.grad_clip)
        if health.step_ok(float(loss), float(gnorm)):
            opt.step()                       # a NaN/Inf step is skipped, not applied
        sched.step()
        with torch.no_grad():
            for p in scale_params:
                p.clamp_(min=1e-8)
        it += 1
        tracker.update({"loss": loss, "traj": l_traj, "ot": l_ot, "safety": l_s, "grad_norm": gnorm,
                        "buffer": float(len(buffer)), "buffer_share": n_buf / qc.batch_size})

        if qc.dagger and it % qc.dagger_every == 0:
            dprep = prepare_batch(next(dagger_iter), normalizer, device)
            with torch.no_grad():
                res = closed_loop_rollout(
                    lambda inp: draw(model, inp, spec, k=1, on_step=on_step)["traj"][:, 0],
                    dprep, normalizer, int(qc.n_replans), int(qc.exec_steps),
                    on_state=lambda r, state: buffer.add(state))
            tracker.update({"dagger_dev_last": res["deviation"][:, -1].mean()})
        if it % qc.log_every == 0:
            logger.log({"iter": it, "lr": sched.get_last_lr()[0], **tracker.means()})
            tracker.reset()
        if it % qc.eval_every == 0 or it == qc.max_iters:
            metrics = evaluate_openloop(model, spec, val_loader, normalizer, device, int(cfg.eval.k), scfg,
                                        teacher=teacher, teacher_spec=tspec, max_batches=qc.eval_batches,
                                        seed=cfg.eval.seed, cover_thr=cfg.eval.cover_thr,
                                        mode_radius=cfg.eval.mode_radius, ot=ot_cfg)
            metrics.update(rollout_deviation(model, val_loader, normalizer, device, max(1, qc.eval_batches // 5),
                                             int(qc.n_replans), int(qc.exec_steps)))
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
        if it % qc.save_every == 0 or stop.autosave_due():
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
