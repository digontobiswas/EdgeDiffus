"""C4 (part 2): latency of the planning head, idle and under a concurrent load.

    python scripts/profile_latency.py --config configs/export.yaml [--set student_ckpt=... profile.concurrent_load=true]
    python scripts/profile_latency.py --config configs/export.yaml --model teacher

Reports p50/p90/p99 latency, jitter (std) and mean for one plan (encoder +
N_s DiT steps), measured with CUDA events after warm-up. With
profile.concurrent_load a background CUDA stream runs large matmuls
continuously, as a stand-in for a perception network sharing the GPU.
If trtexec is on PATH and an ONNX file exists in the run folder, it is also
profiled (FP16 and INT8 engines). On PARAM Shakti (V100) this is a
development proxy; the reported numbers come from the Jetson/DRIVE Orin.

Note: the PyTorch path simulates quantisation in floating point, so its
latency is that of the FP model; only TensorRT engines show low-bit speed-ups.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from edgediffus.data.dataset import prepare_batch  # noqa: E402
from edgediffus.engine import load_student, make_loader, teacher_from_cfg  # noqa: E402
from edgediffus.sampling import SamplerSpec, draw  # noqa: E402
from edgediffus.utils.cli import base_parser, setup  # noqa: E402
from edgediffus.utils.common import write_json  # noqa: E402


class BackgroundLoad:
    def __init__(self, device, size: int):
        self.device, self.size = device, size
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        stream = torch.cuda.Stream(device=self.device)
        a = torch.randn(self.size, self.size, device=self.device, dtype=torch.float16)
        with torch.cuda.stream(stream):
            while not self.stop.is_set():
                for _ in range(8):
                    a = torch.tanh(a @ a)
                stream.synchronize()

    def __enter__(self):
        self.thread.start()
        time.sleep(0.5)
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=10)


def stats(ms: np.ndarray) -> dict:
    return {"mean_ms": float(ms.mean()), "p50_ms": float(np.percentile(ms, 50)),
            "p90_ms": float(np.percentile(ms, 90)), "p99_ms": float(np.percentile(ms, 99)),
            "jitter_std_ms": float(ms.std()), "max_ms": float(ms.max()), "n": int(ms.size)}


@torch.no_grad()
def time_torch(fn, device, warmup: int, iters: int) -> np.ndarray:
    for _ in range(warmup):
        fn()
    out = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        for _ in range(iters):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            e.synchronize()
            out.append(s.elapsed_time(e))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e3)
    return np.asarray(out)


def trtexec_profile(exe: str, onnx_path: str, precision: str, iters: int) -> dict:
    cmd = [exe, f"--onnx={onnx_path}", f"--iterations={iters}", "--percentile=50,90,99", "--noDataTransfers"]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd += ["--int8", "--fp16"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in res.stdout.splitlines() if "GPU Compute Time" in ln or "Latency" in ln]
    return {"cmd": " ".join(cmd), "returncode": res.returncode, "summary": lines[-4:]}


def main() -> None:
    p = base_parser(__doc__)
    p.add_argument("--model", default=None, help="'teacher' or a checkpoint (default: student_ckpt)")
    args = p.parse_args()
    cfg, run_dir, device = setup(args)
    pc = cfg.profile
    teacher, tcfg = teacher_from_cfg(cfg, device)
    if args.model == "teacher":
        model, spec, tag = teacher, SamplerSpec.teacher(int(cfg.teacher.steps)), "teacher"
    else:
        path = args.model or cfg.student_ckpt
        model, spec, _ = load_student(path, cfg.teacher.args_file, device)
        tag = os.path.basename(os.path.dirname(os.path.abspath(path)))
    on_step = None
    if getattr(model, "_edgediffus_qstate", None) is not None:
        q = model._edgediffus_qstate
        on_step = lambda i: setattr(q, "step", i)  # noqa: E731
    loader = make_loader(cfg.data.val_dir, cfg.data.val_list, int(pc.batch), False, 0)
    prep = prepare_batch(next(iter(loader)), tcfg.observation_normalizer, device)
    k = int(pc.k)
    fn = lambda: draw(model, prep["inputs"], spec, k=k, on_step=on_step)  # noqa: E731

    report = {"model": tag, "spec": spec.__dict__, "device": str(device),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    report["torch_idle"] = stats(time_torch(fn, device, int(pc.warmup), int(pc.iters)))
    if pc.concurrent_load and device.type == "cuda":
        with BackgroundLoad(device, int(pc.load_size)):
            report["torch_under_load"] = stats(time_torch(fn, device, int(pc.warmup), int(pc.iters)))

    exe = shutil.which(str(pc.trtexec))
    onnx_path = next((os.path.join(run_dir, f) for f in ("planner.onnx", "planner_decoder.onnx")
                      if os.path.isfile(os.path.join(run_dir, f))), None)
    if exe and onnx_path:
        report["trtexec"] = {prec: trtexec_profile(exe, onnx_path, prec, int(pc.iters)) for prec in ("fp16", "int8")}
    else:
        report["trtexec"] = "skipped (trtexec or ONNX file not found)"
    out = os.path.join(run_dir, f"latency_{tag}.json")
    write_json(report, out)
    print(report)


if __name__ == "__main__":
    main()
