"""C2: safety-sensitivity measurement and knapsack bit allocation.

    python scripts/run_mixed.py --config configs/mixed.yaml

1. calibrate the FP student once (all layers at a W8A8 reference, chosen scheme),
   keeping activation statistics so any bit-width can be re-scaled later;
2. measure per-layer / per-step dS (safety) and dMSE (output error);
3. for each budget (= cost of a uniform configuration) and criterion
   (safety vs mse), solve the knapsack, apply, evaluate on Val14, save;
4. evaluate the uniform configuration that defines the budget, under the same
   calibration, so the comparison is like for like.
Outputs: sensitivity.json, sensitivity_maps.json, cost_table.json,
alloc_<budget>_<criterion>.json/.pth, mixed_summary.json.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.losses.sinkhorn import OTConfig  # noqa: E402
from edgediffus.engine import ego_safety_cost, evaluate_openloop, load_student, make_loader, save_student, teacher_from_cfg  # noqa: E402
from edgediffus.losses.safety import SafetyConfig  # noqa: E402
from edgediffus.mixedprec.cost import config_cost, layer_table  # noqa: E402
from edgediffus.mixedprec.sensitivity import allocate_bits, measure_sensitivity, summarize_maps  # noqa: E402
from edgediffus.quant.convert import (apply_bits, apply_uniform_bits, bit_config_uniform, calibrate,  # noqa: E402
                                      convert_model, export_quant_state, finalize_scales, measure_rows)
from edgediffus.sampling import SamplerSpec, draw  # noqa: E402
from edgediffus.utils.cli import base_parser, setup  # noqa: E402
from edgediffus.utils.common import (archive_if_inputs_changed, file_id, JsonlLogger,  # noqa: E402
                                     read_json, write_json)

from run_ptq import calibration_batches, make_run_fn, to_device  # noqa: E402


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, run_dir, device = setup(args)
    mc = cfg.mixed
    teacher, tcfg = teacher_from_cfg(cfg, device)
    normalizer = tcfg.observation_normalizer
    model, spec, _ = load_student(cfg.student_ckpt, cfg.teacher.args_file, device)
    scfg = SafetyConfig.from_dict(cfg.safety)
    archive_if_inputs_changed(run_dir, {
        "teacher": file_id(cfg.teacher.ckpt), "student": file_id(cfg.student_ckpt), "seed": cfg.seed,
        **{s: cfg.to_dict().get(s) for s in ("mixed", "quant", "eval", "ot", "safety", "teacher")}},
        ["sensitivity*.json", "cost_table.json", "alloc_*", "uniform_*", "mixed_summary.json", "mixed_log.jsonl"])
    logger = JsonlLogger(os.path.join(run_dir, "mixed_log.jsonl"))

    # 1. calibrate at the W8A8 reference
    convert_model(model, spec.network_calls)
    model.to(device)
    keep_fp = list(cfg.get_path("quant.keep_fp", []) or [])
    apply_uniform_bits(model, 8, 8, int(mc.matmul_bits), keep_fp)
    calib = calibration_batches(cfg, mc, normalizer, device)
    run_fn = make_run_fn(model, spec, calib, int(mc.calib_k), device, cfg.seed)
    calibrate(model, run_fn, scheme=mc.scheme, smooth_alpha=mc.smooth_alpha, rank=int(mc.svd_rank),
              act_method=mc.act_method)

    # cost table: rows per plan (one trajectory per plan, as deployed)
    first = to_device(calib[0], device)
    n_plans = first["gt"]["ego_future"].shape[0]
    rows = measure_rows(model, lambda on_step: draw(model, first["inputs"], spec, k=1, on_step=on_step), n_plans)
    table = layer_table(model, rows)
    write_json(table, os.path.join(run_dir, "cost_table.json"))

    # 2. sensitivity on a fixed batch with fixed noise, attention matmuls in FP
    sens_loader = make_loader(cfg.data.train_dir, cfg.data.train_list, int(mc.sens_scenes), True,
                              cfg.data.workers, seed=cfg.seed + 99)
    from edgediffus.data.dataset import prepare_batch
    sens_prep = prepare_batch(next(iter(sens_loader)), normalizer, device)
    sk = int(mc.sens_k)

    def run_eval():
        gen = torch.Generator(device=device)
        gen.manual_seed(cfg.seed + 5)
        out = draw(model, sens_prep["inputs"], spec, k=sk, generator=gen,
                   on_step=lambda i: setattr(model._edgediffus_qstate, "step", i))
        return out["traj"][:, 0], out["fut"]

    def safety_fn(ego):
        return ego_safety_cost(ego, sens_prep, sk, scfg)["total"]

    sens_path = os.path.join(run_dir, "sensitivity.json")
    if os.path.isfile(sens_path):            # resumable: the expensive part is done once
        print(f"reusing {sens_path}", flush=True)
        sens = read_json(sens_path)
    else:
        apply_bits(model, bit_config_uniform(model, 16, 16), matmul_bits=16)
        sens = measure_sensitivity(model, run_eval, safety_fn, mc.w_choices, mc.a_choices, mc.act_method,
                                   log=lambda m: print(m, flush=True), keep_fp=keep_fp)
        write_json(sens, sens_path)
    write_json(summarize_maps(sens), os.path.join(run_dir, "sensitivity_maps.json"))

    # 3-4. allocation per budget and criterion, plus the uniform reference
    val_loader = make_loader(cfg.data.val_dir, cfg.data.val_list, cfg.eval.batch_size, False, cfg.data.workers)
    eval_kw = dict(teacher=teacher, teacher_spec=SamplerSpec.teacher(int(cfg.teacher.steps)),
                   max_batches=cfg.eval.max_batches, seed=cfg.eval.seed, cover_thr=cfg.eval.cover_thr,
                   mode_radius=cfg.eval.mode_radius, ot=OTConfig.from_cfg(cfg))
    summary_path = os.path.join(run_dir, "mixed_summary.json")
    summary = read_json(summary_path) if os.path.isfile(summary_path) else {}

    def evaluate_bits(name, bits, extra):
        if name in summary and os.path.isfile(os.path.join(run_dir, f"{name}.pth")):
            print(f"{name}: already done, skipping", flush=True)
            return
        apply_bits(model, bits, matmul_bits=int(mc.matmul_bits))
        finalize_scales(model, mc.act_method)
        metrics = evaluate_openloop(model, spec, val_loader, normalizer, device, int(cfg.eval.k), scfg, **eval_kw)
        metrics.update(extra)
        summary[name] = metrics
        logger.log({"setting": name, **metrics})
        qstate = export_quant_state(model)
        for layer_state in qstate["layers"].values():
            layer_state["act_stats"] = {}
        qstate.pop("matmul_stats", None)
        save_student(os.path.join(run_dir, f"{name}.pth"), model, spec, quant_state=qstate, extra={"setting": name})
        write_json(summary, summary_path)

    for b in mc.budgets:
        ref_bits = bit_config_uniform(model, int(b["ref_w"]), int(b["ref_a"]), keep_fp)
        ref_cost = config_cost(table, ref_bits, b["kind"])
        ratio = float(b.get("ratio", 1.0))
        budget = ratio * ref_cost
        uname = f"uniform_w{int(b['ref_w'])}a{int(b['ref_a'])}"
        evaluate_bits(uname, ref_bits, {})
        summary[uname][f"cost_{b['kind']}"] = ref_cost             # one model, its cost under each budget kind
        write_json(summary, summary_path)
        for crit in mc.criteria:
            alloc = allocate_bits(sens, table, mc.w_choices, mc.a_choices, budget, b["kind"], crit,
                                  int(mc.resolution), keep_fp=keep_fp)
            write_json(alloc, os.path.join(run_dir, f"alloc_{b['name']}_{crit}.json"))
            evaluate_bits(f"alloc_{b['name']}_{crit}", alloc["bits"],
                          {"cost": alloc["cost"], "budget": budget, "budget_ratio": ratio,
                           "budget_used": alloc["cost"] / budget, "uniform_cost": ref_cost,
                           "kind": b["kind"], "criterion": crit,
                           "predicted_sensitivity": alloc["predicted_sensitivity"]})
    print(f"saved {os.path.join(run_dir, 'mixed_summary.json')}")


if __name__ == "__main__":
    main()
