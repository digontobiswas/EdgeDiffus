"""C4 (part 1): export a (quantised) student to ONNX with explicit Q/DQ nodes.

    python scripts/export_onnx.py --config configs/export.yaml [--set student_ckpt=...]

Two graphs:
  planner_decoder.onnx  scene encoding + noise -> ego plan: the N_s unrolled DiT
                        steps, i.e. the part that few-step sampling and low-bit
                        weights accelerate. Always exported.
  planner.onnx          encoder + decoder. The teacher's encoder branches in Python
                        on the scene content (e.g. "any static objects?"), so a traced
                        graph can be specialised to the example scene. It is kept only
                        if onnxruntime matches PyTorch on a *different* scene too.
Each graph is checked against PyTorch with onnxruntime; deviations go to
export_report.json. 4-bit layers appear as INT8 Q/DQ with a 4-bit value range:
numerically faithful, but only hardware with INT4 kernels turns that into speed.
"""
from __future__ import annotations

import os
import sys
import traceback

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.data.dataset import MODEL_KEYS, prepare_batch  # noqa: E402
from edgediffus.diffusion.core import encode, future_len, sample_noise  # noqa: E402
from edgediffus.engine import load_student, make_loader  # noqa: E402
from edgediffus.export.graph import DecoderGraph, PlannerGraph  # noqa: E402
from edgediffus.export.onnx_ops import register as register_onnx_ops  # noqa: E402
from edgediffus.teacher import load_planner_config  # noqa: E402
from edgediffus.utils.cli import base_parser, setup  # noqa: E402
from edgediffus.utils.common import write_json  # noqa: E402

TOL_M = 1e-3  # metres


def run_onnx(path, named_feeds):
    """Feed by name: the exporter drops inputs the graph does not use."""
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    used = {i.name for i in sess.get_inputs()}
    return torch.from_numpy(sess.run(None, {n: f.cpu().numpy() for n, f in named_feeds.items() if n in used})[0])


def main() -> None:
    args = base_parser(__doc__).parse_args()
    cfg, run_dir, _ = setup(args)
    device = torch.device("cpu")              # export on CPU: deterministic, no GPU needed
    ec = cfg.export
    register_onnx_ops(int(ec.opset))
    tcfg = load_planner_config(cfg.teacher.args_file)
    model, spec, _ = load_student(cfg.student_ckpt, cfg.teacher.args_file, device)
    qstate = getattr(model, "_edgediffus_qstate", None)
    k = int(ec.k)

    loader = make_loader(cfg.data.val_dir, cfg.data.val_list, int(ec.batch), False, 0)
    it = iter(loader)
    scenes = [prepare_batch(next(it), tcfg.observation_normalizer, device) for _ in range(2)]
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        conds = [encode(model, s["inputs"]) for s in scenes]
        zs = [sample_noise(c, future_len(model), k, 0.5, gen) for c in conds]

    def set_export(flag: bool) -> None:
        if qstate is not None:
            qstate.export = flag

    report = {"checkpoint": cfg.student_ckpt, "spec": spec.__dict__, "quantised": qstate is not None}

    # -- decoder graph (always)
    dec_names = ["cross_c", "route_lanes", "neighbor_current_mask", "current_states", "noise"]
    dgraph = DecoderGraph(model, spec).eval()

    def dec_feeds(i):
        c = conds[i].repeat(k)
        return [c.cross_c, c.route_lanes, c.neighbor_current_mask, c.current_states, zs[i]]

    with torch.no_grad():
        dref = [dgraph(*dec_feeds(i)) for i in range(2)]
    dec_path = os.path.join(run_dir, "planner_decoder.onnx")
    set_export(True)
    try:
        torch.onnx.export(dgraph, tuple(dec_feeds(0)), dec_path, opset_version=int(ec.opset),
                          input_names=dec_names, output_names=["ego_plan"], do_constant_folding=False)
    finally:
        set_export(False)
    devs = [float((run_onnx(dec_path, dict(zip(dec_names, dec_feeds(i)))) - dref[i]).abs().max()) for i in range(2)]
    report["decoder"] = {"path": dec_path, "max_abs_diff_m": devs, "ok": max(devs) < TOL_M}

    # -- full graph (kept only if it generalises to a second scene)
    names = list(MODEL_KEYS) + ["noise"]
    full_path = os.path.join(run_dir, "planner.onnx")
    graph = PlannerGraph(model, spec, k).eval()
    feeds = [[s["inputs"][key] for key in MODEL_KEYS] + [zs[i]] for i, s in enumerate(scenes)]
    try:
        with torch.no_grad():
            ref = [graph(*f) for f in feeds]
        set_export(True)
        try:
            torch.onnx.export(graph, tuple(feeds[0]), full_path, opset_version=int(ec.opset),
                              input_names=names, output_names=["ego_plan"], do_constant_folding=False)
        finally:
            set_export(False)
        devs = [float((run_onnx(full_path, dict(zip(names, feeds[i]))) - ref[i]).abs().max()) for i in range(2)]
        ok = max(devs) < TOL_M
        report["full"] = {"path": full_path, "max_abs_diff_m": devs, "ok": ok}
        if not ok:
            os.replace(full_path, full_path + ".rejected")
            report["full"]["note"] = "traced graph does not reproduce PyTorch; use planner_decoder.onnx"
    except Exception as exc:
        report["full"] = {"ok": False, "error": repr(exc)}
        print("full-graph export failed:\n" + traceback.format_exc(), flush=True)

    write_json(report, os.path.join(run_dir, "export_report.json"))
    print(report)
    if not report["decoder"]["ok"]:
        sys.exit("decoder export does not match PyTorch (see export_report.json)")


if __name__ == "__main__":
    main()
