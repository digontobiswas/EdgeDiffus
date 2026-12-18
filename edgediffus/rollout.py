"""Light-weight closed-loop log replay in tensor space (for C3 and error growth).

The planner drives the ego; other agents replay their logged motion
(non-reactive), the map is the one cached at the scenario start. Every
``exec_steps`` (default 1 s) the ego moves to the planned pose and the whole
scene is re-expressed in the new ego frame, exactly as the cache would have
been written had the ego been there. This is used to

  * collect on-policy states for DAgger-style quantisation-aware fine-tuning
    (the teacher labels them online during training), and
  * measure how errors build up over a closed-loop horizon (FP vs PTQ vs QAT).

It is not a substitute for the nuPlan simulator, which gives the reported CLS.
"""
from __future__ import annotations

from typing import Callable, Dict, List

import torch

DT = 0.1


def _rot(x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
    """Rotate by -theta (c = cos theta, s = sin theta), broadcast."""
    return c * x + s * y, -s * x + c * y


def _bshape(v: torch.Tensor, ndim: int) -> torch.Tensor:
    return v.reshape(v.shape[0], *([1] * (ndim - 1)))


def agent_timeline(past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
    """past [B, Na, 21, 11] + future [B, Na, T, 3] -> [B, Na, 21+T, 11] in the start frame.

    Future frames get velocities by finite differences and the size/type of the
    last past frame; absent frames stay all-zero.
    """
    B, Na, T, _ = future.shape
    valid = torch.ne(future, 0).any(-1)                                   # [B, Na, T]
    pos = future[..., :2]
    prev = torch.cat([past[:, :, -1:, :2], pos[:, :, :-1]], dim=2)
    vel = (pos - prev) / DT
    head = future[..., 2]
    last = past[:, :, -1:, 6:].expand(B, Na, T, past.shape[-1] - 6)
    fut = torch.cat([pos, torch.cos(head)[..., None], torch.sin(head)[..., None], vel, last], dim=-1)
    fut = fut * valid[..., None]
    return torch.cat([past, fut], dim=2)


def reframe(raw0: Dict[str, torch.Tensor], timeline: torch.Tensor, neighbors_future0: torch.Tensor,
            ego_future0: torch.Tensor, pose: torch.Tensor, shift: int) -> Dict[str, Dict[str, torch.Tensor]]:
    """Scene at time ``shift * DT`` seen from ego ``pose`` = (x, y, heading) in the start frame.

    raw0, timeline, neighbors_future0, ego_future0 are all in the start frame.
    Returns {"raw": model inputs (un-normalised), "gt": futures} in the new frame.
    """
    B = pose.shape[0]
    T = neighbors_future0.shape[2]
    px, py, th = pose[:, 0], pose[:, 1], pose[:, 2]
    c, s = torch.cos(th), torch.sin(th)

    def tf_points(x, y):
        nd = x.dim()
        return _rot(x - _bshape(px, nd), y - _bshape(py, nd), _bshape(c, nd), _bshape(s, nd))

    def tf_vec(x, y):
        nd = x.dim()
        return _rot(x, y, _bshape(c, nd), _bshape(s, nd))

    out = {k: v.clone() for k, v in raw0.items()}

    # neighbours: window of 21 frames ending at `shift`
    hist = timeline[:, :, shift:shift + 21].clone()
    valid = torch.ne(hist, 0).any(-1, keepdim=True)
    hx, hy = tf_points(hist[..., 0], hist[..., 1])
    hc, hs = tf_vec(hist[..., 2], hist[..., 3])
    hvx, hvy = tf_vec(hist[..., 4], hist[..., 5])
    hist = torch.cat([torch.stack([hx, hy, hc, hs, hvx, hvy], -1), hist[..., 6:]], dim=-1) * valid
    out["neighbor_agents_past"] = hist

    # static objects
    st = raw0["static_objects"]
    sv = torch.ne(st[..., :6], 0).any(-1, keepdim=True)
    sx, sy = tf_points(st[..., 0], st[..., 1])
    sc, ss = tf_vec(st[..., 2], st[..., 3])
    out["static_objects"] = torch.cat([torch.stack([sx, sy, sc, ss], -1), st[..., 4:]], -1) * sv

    # lanes and route lanes: points move, the three vectors rotate
    for key in ("lanes", "route_lanes"):
        ln = raw0[key]
        lv = torch.ne(ln[..., :8], 0).any(-1, keepdim=True)
        x, y = tf_points(ln[..., 0], ln[..., 1])
        parts = [torch.stack([x, y], -1)]
        for j in (2, 4, 6):
            vx, vy = tf_vec(ln[..., j], ln[..., j + 1])
            parts.append(torch.stack([vx, vy], -1))
        parts.append(ln[..., 8:])
        out[key] = torch.cat(parts, -1) * lv

    # ego current state: pose at origin; velocity from the executed motion
    ego = torch.zeros_like(raw0["ego_current_state"])
    ego[:, 2] = 1.0
    out["ego_current_state"] = ego

    # futures from `shift`, padded with zeros (= unknown) beyond the log
    def shifted(f):
        fut = torch.zeros_like(f)
        n = max(T - shift, 0)
        fut[..., :n, :] = f[..., shift:shift + n, :]
        return fut

    nf = shifted(neighbors_future0)
    nv = torch.ne(nf, 0).any(-1, keepdim=True)
    nx, ny = tf_points(nf[..., 0], nf[..., 1])
    nf = torch.stack([nx, ny, nf[..., 2] - _bshape(th, nf.dim() - 1)], -1) * nv
    ef = shifted(ego_future0[:, None])[:, 0]
    ev = (torch.arange(T, device=ef.device) < T - shift)[None, :, None].to(ef.dtype)
    ex, ey = tf_points(ef[..., 0], ef[..., 1])
    ef = torch.stack([ex, ey, ef[..., 2] - _bshape(th, ef.dim() - 1)], -1) * ev
    return {"raw": out, "gt": {"ego_future": ef, "neighbors_future": nf}}


def compose(pose: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
    """pose (x, y, th) in start frame + local (x, y, th) in pose frame -> start frame."""
    c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    x = pose[:, 0] + c * local[:, 0] - s * local[:, 1]
    y = pose[:, 1] + s * local[:, 0] + c * local[:, 1]
    return torch.stack([x, y, pose[:, 2] + local[:, 2]], -1)


@torch.no_grad()
def closed_loop_rollout(plan_fn: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
                        scene: Dict[str, Dict[str, torch.Tensor]], normalizer,
                        n_replans: int = 4, exec_steps: int = 10,
                        on_state: Callable[[int, Dict], None] = None) -> Dict[str, torch.Tensor]:
    """Run the planner in closed loop on a batch of scenes.

    plan_fn(inputs_normalised) -> ego plan [B, T, 4] (metric, current frame).
    scene: output of ``prepare_batch`` (start state). ``on_state(r, state)`` is
    called with every visited state (r >= 1), e.g. to fill a DAgger buffer.
    Returns per-replan deviation from the logged ego path, [B, n_replans].
    """
    raw0, gt0 = scene["raw"], scene["gt"]
    timeline = agent_timeline(raw0["neighbor_agents_past"], gt0["neighbors_future"])
    B = timeline.shape[0]
    pose = torch.zeros(B, 3, device=timeline.device)
    log_ego = gt0["ego_future"]                       # [B, T, 3] start frame
    inputs = scene["inputs"]
    deviation = []
    for r in range(n_replans):
        plan = plan_fn(inputs)                         # current frame
        step = plan[:, exec_steps - 1]
        local = torch.stack([step[:, 0], step[:, 1], torch.atan2(step[:, 3], step[:, 2])], -1)
        pose = compose(pose, local)
        shift = (r + 1) * exec_steps
        if shift > log_ego.shape[1]:
            break
        logged = log_ego[:, shift - 1]
        deviation.append((pose[:, :2] - logged[:, :2]).norm(dim=-1))
        state = reframe(raw0, timeline, gt0["neighbors_future"], log_ego, pose, shift)
        state["inputs"] = normalizer(state["raw"])
        if on_state is not None:
            on_state(r + 1, state)
        inputs = state["inputs"]
    return {"deviation": torch.stack(deviation, dim=1) if deviation else torch.zeros(B, 0)}
