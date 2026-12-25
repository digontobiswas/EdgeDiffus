"""Post-training quantisation sweep with timestep-aware calibration.

    python scripts/run_ptq.py --config configs/ptq.yaml

For every model in ptq.models (the distilled student and the teacher), bit
setting in ptq.bits and scheme in ptq.schemes: copy the FP model, simulate the
quantisation, calibrate on ptq.calib_scenes training scenes (activations
collected at every network call), evaluate on Val14 and save the calibrated
model. Layers matching quant.keep_fp (embeddings, timestep embedding, output
head) stay in full precision, as in mixed precision and QAT. Writes
<run_dir>/ptq_summary.json; every entry records network_calls.
"""
from __future__ import annotations

import copy
import os
import sys
from typing import Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.data.dataset import prepare_batch  # noqa: E402
from edgediffus.losses.sinkhorn import OTConfig  # noqa: E402
from edgediffus.engine import evaluate_openloop, load_student, make_loader, save_student, teacher_from_cfg  # noqa: E402
from edgediffus.losses.safety import SafetyConfig  # noqa: E402
from edgediffus.quant.convert import apply_uniform_bits, calibrate, convert_model, export_quant_state  # noqa: E402
from edgediffus.sampling import SamplerSpec, draw  # noqa: E402
from edgediffus.utils.cli import base_parser, setup  # noqa: E402
from edgediffus.utils.common import (archive_if_inputs_changed, file_id, JsonlLogger,  # noqa: E402
                                     read_json, write_json)


def calibration_batches(cfg, section, normalizer, device) -> List[Dict]:
    loader = make_loader(cfg.data.train_dir, cfg.data.train_list, section.calib_batch, True,
                         cfg.data.workers, seed=cfg.seed + 17)
    batches, n = [], 0
    for batch in loader:
        prep = prepare_batch(batch, normalizer, torch.device("cpu"))
        batches.append(prep)
        n += prep["gt"]["ego_future"].shape[0]
        if n >= section.calib_scenes:
            break
    return batches


def to_device(prep: Dict, device) -> Dict:
    return {k: ({kk: (vv.to(device) if torch.is_tensor(vv) else vv) for kk, vv in v.items()}
                if isinstance(v, dict) else v) for k, v in prep.items()}


def make_run_fn(model, spec: SamplerSpec, batches: List[Dict], k: int, device, seed: int):
    def run_fn(on_step):
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        for prep in batches:
            prep = to_device(prep, device)
            draw(model, prep["inputs"], spec, k=k, generator=gen, on_step=on_step)
    return run_fn


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, run_dir, device = setup(args)
    pc = cfg.ptq
    teacher, tcfg = teacher_from_cfg(cfg, device)
    normalizer = tcfg.observation_normalizer
    keep_fp = list(cfg.get_path("quant.keep_fp", []) or [])
    scfg = SafetyConfig.from_dict(cfg.safety)
    val_loader = make_loader(cfg.data.val_dir, cfg.data.val_list, cfg.eval.batch_size, False, cfg.data.workers)
    calib = calibration_batches(cfg, pc, normalizer, device)
    logger = JsonlLogger(os.path.join(run_dir, "ptq_log.jsonl"))
    eval_kw = dict(teacher=teacher, teacher_spec=SamplerSpec.teacher(int(cfg.teacher.steps)),
                   max_batches=cfg.eval.max_batches, seed=cfg.eval.seed, cover_thr=cfg.eval.cover_thr,
                   mode_radius=cfg.eval.mode_radius, ot=OTConfig.from_cfg(cfg))

    # Models in the sweep: the distilled student, and the teacher itself (the
    # "quantise the multi-step planner" baseline). Settings are named
    # <w><a>_<scheme> for the student (as before) and teacher_<w><a>_<scheme>.
    subjects = []
    for which in pc.get("models", ["student", "teacher"]):
        if which == "student":
            fp, sp, _ = load_student(cfg.student_ckpt, cfg.teacher.args_file, device)
            subjects.append(("", fp, sp))
        elif which == "teacher":
            subjects.append(("teacher_", teacher, SamplerSpec.teacher(int(cfg.teacher.steps))))
        else:
            raise ValueError(f"ptq.models: unknown entry {which!r} (student | teacher)")

    archive_if_inputs_changed(run_dir, {
        "teacher": file_id(cfg.teacher.ckpt), "student": file_id(cfg.student_ckpt), "seed": cfg.seed,
        **{s: cfg.to_dict().get(s) for s in ("ptq", "quant", "eval", "ot", "safety", "teacher")}},
        ["ptq_summary.json", "ptq_log.jsonl", "*.pth"])

    # Resumable: settings already saved (checkpoint + summary entry) are skipped.
    summary_path = os.path.join(run_dir, "ptq_summary.json")
    summary = read_json(summary_path) if os.path.isfile(summary_path) else {}
    for prefix, fp_model, spec in subjects:
        fp_name = f"{prefix}fp"
        if fp_name not in summary:
            summary[fp_name] = evaluate_openloop(fp_model, spec, val_loader, normalizer, device, int(cfg.eval.k),
                                                 scfg, **eval_kw)
            logger.log({"setting": fp_name, **summary[fp_name]})
            write_json(summary, summary_path)
        for w, a in pc.bits:
            for scheme in pc.schemes:
                name = f"{prefix}w{w}a{a}_{scheme}"
                if name in summary and os.path.isfile(os.path.join(run_dir, f"{name}.pth")):
                    print(f"{name}: already done, skipping", flush=True)
                    continue
                model = copy.deepcopy(fp_model)
                convert_model(model, spec.network_calls)
                model.to(device)
                apply_uniform_bits(model, int(w), int(a), pc.get("matmul_bits"), keep_fp)
                calibrate(model, make_run_fn(model, spec, calib, int(pc.calib_k), device, cfg.seed),
                          scheme=scheme, smooth_alpha=pc.smooth_alpha, rank=int(pc.svd_rank),
                          act_method=pc.act_method, percentile=pc.percentile)
                metrics = evaluate_openloop(model, spec, val_loader, normalizer, device, int(cfg.eval.k), scfg,
                                            **eval_kw)
                metrics["keep_fp"] = keep_fp
                summary[name] = metrics
                logger.log({"setting": name, **metrics})
                qstate = export_quant_state(model)
                for layer_state in qstate["layers"].values():
                    layer_state["act_stats"] = {}          # keep checkpoints small
                qstate.pop("matmul_stats", None)
                save_student(os.path.join(run_dir, f"{name}.pth"), model, spec, quant_state=qstate,
                             extra={"setting": name})
                write_json(summary, summary_path)
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    print(f"saved {os.path.join(run_dir, 'ptq_summary.json')}")


if __name__ == "__main__":
    main()
