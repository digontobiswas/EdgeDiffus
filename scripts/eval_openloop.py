"""Open-loop evaluation on the Val14 / Test14-hard caches.

    # the teacher itself (10 solver steps), and the naive "fewer solver steps" baseline
    python scripts/eval_openloop.py --config configs/base.yaml --model teacher --split val
    python scripts/eval_openloop.py --config configs/base.yaml --model teacher --teacher-steps 2 --split val
    # any student checkpoint (FP or quantised), with teacher-student Sinkhorn
    python scripts/eval_openloop.py --config configs/base.yaml --model runs/distill_s2_seed0/best.pth --ref-teacher

Writes <run_dir>/openloop_<tag>_<split>.json
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.engine import evaluate_openloop, load_student, make_loader, teacher_from_cfg  # noqa: E402
from edgediffus.losses.safety import SafetyConfig  # noqa: E402
from edgediffus.sampling import SamplerSpec  # noqa: E402
from edgediffus.utils.cli import base_parser, setup  # noqa: E402
from edgediffus.utils.common import write_json  # noqa: E402


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--model", required=True, help="'teacher' or a student checkpoint path")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--teacher-steps", type=int, default=None)
    p.add_argument("--ref-teacher", action="store_true", help="also report Sinkhorn to the teacher")
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    if args.run_name is None:
        args.run_name = "eval"
    cfg, run_dir, device = setup(args)

    teacher, tcfg = teacher_from_cfg(cfg, device)
    tspec = SamplerSpec.teacher(int(cfg.teacher.steps))
    if args.model == "teacher":
        model, spec = teacher, SamplerSpec.teacher(args.teacher_steps or int(cfg.teacher.steps))
        tag = args.tag or f"teacher{spec.n_steps}"
    else:
        model, spec, _ = load_student(args.model, cfg.teacher.args_file, device)
        tag = args.tag or os.path.basename(os.path.dirname(os.path.abspath(args.model)))

    d = cfg.data
    loader = make_loader(d.val_dir if args.split == "val" else d.test_dir,
                         d.val_list if args.split == "val" else d.test_list,
                         cfg.eval.batch_size, False, d.workers)
    metrics = evaluate_openloop(model, spec, loader, tcfg.observation_normalizer, device, int(cfg.eval.k),
                                SafetyConfig.from_dict(cfg.safety),
                                teacher=teacher if (args.ref_teacher and model is not teacher) else None,
                                teacher_spec=tspec, max_batches=cfg.eval.max_batches, seed=cfg.eval.seed,
                                cover_thr=cfg.eval.cover_thr, mode_radius=cfg.eval.mode_radius)
    metrics.update({"model": args.model, "split": args.split, "spec": spec.__dict__})
    out = os.path.join(run_dir, f"openloop_{tag}_{args.split}.json")
    write_json(metrics, out)
    for k in ("minADE", "minFDE", "coverage", "mode_count", "diversity", "sinkhorn_to_ref",
              "safety_collision", "safety_ttc_violation", "safety_drivable_violation", "S_total"):
        if k in metrics:
            print(f"{k:28s} {metrics[k]:.4f}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
