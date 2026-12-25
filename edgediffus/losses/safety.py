"""Differentiable safety cost S(tau) and exact safety checks for evaluation.

S(tau) = w_c   sum_t softplus(m - d_t)
       + w_d   sum_t softplus(dist_DA_t)
       + w_ttc sum_t softplus(TTC_min - TTC_t)

d_t     signed distance from the ego box to the nearest obstacle (agents from
        the log, plus static objects), with each box covered by circles.
dist_DA distance of the worst ego corner outside the drivable area, where the
        drivable area is the union of lane corridors (centre line +- width).
TTC_t   gap / closing speed to the nearest closing obstacle (inf if none).

Options (defaults reproduce the formula above; see the ``safety`` config block):
  ttc_mode   "gap": every obstacle whose gap shrinks counts, also a car passing in
             the next lane. "projected": only obstacles ahead of a moving ego whose
             constant-velocity sweep over ttc_horizon overlaps the ego's sweep, i.e.
             nuPlan's rule for relevant tracks.
  da_offset  metres subtracted from dist_DA inside the softplus. dist_DA is 0 on
             the line between two adjacent lanes although both sides are road, so
             without an offset the cost pushes plans away from interior lane lines.

``ttc_nuplan_violation`` in the hard checks follows nuPlan's
time_to_collision_within_bound (0.95 s, projected boxes must overlap) whatever
ttc_mode is. One simplification: nuPlan also counts vehicles beside the ego while
it is between lanes, off-road or in an intersection; that needs the map API.

``sharpness`` b turns softplus(x) into softplus(b x) / b; b = 1 is the
formula in the proposal. The hard checks (``safety_metrics``) use exact
oriented-box overlap (separating axis test) and are not differentiable.
All geometry is metric, ego-centric, ego pose = rear axle (nuPlan convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

# nuPlan ego (Chrysler Pacifica) parameters.
EGO_LENGTH = 5.176
EGO_WIDTH = 2.297
EGO_REAR_TO_CENTER = 1.461
DT = 0.1


@dataclass
class SafetyConfig:
    margin: float = 0.5
    ttc_min: float = 1.5
    w_collision: float = 1.0
    w_drivable: float = 1.0
    w_ttc: float = 1.0
    sharpness: float = 1.0
    n_circles: int = 3
    da_stride: int = 4
    ttc_cap: float = 10.0
    min_closing_speed: float = 0.1
    include_static: bool = True
    da_tolerance: float = 0.3   # metres outside the corridor before a hard violation counts
    da_offset: float = 0.0      # metres, see above (0 = formula in the proposal)
    ttc_mode: str = "gap"       # gap | projected
    ttc_horizon: float = 3.0    # s, sweep length of the "projected" relevance test (nuPlan: 3.0)
    ttc_nuplan_min: float = 0.95  # s, nuPlan's least_min_ttc

    def __post_init__(self) -> None:
        if self.ttc_mode not in ("gap", "projected"):
            raise ValueError(f"safety.ttc_mode {self.ttc_mode!r} (gap | projected)")

    @classmethod
    def from_dict(cls, d) -> "SafetyConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _soft(x: torch.Tensor, b: float) -> torch.Tensor:
    return F.softplus(b * x) / b


# ----------------------------------------------------------------------------- geometry
def ego_pose(traj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """traj [N, T, >=4] (x, y, cos, sin at rear axle) -> centre [N,T,2], unit heading [N,T,2]."""
    head = traj[..., 2:4]
    head = head / head.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    centre = traj[..., :2] + EGO_REAR_TO_CENTER * head
    return centre, head


def box_circles(centre: torch.Tensor, head: torch.Tensor, length: torch.Tensor,
                width: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cover each box with n circles along its length.

    centre/head [..., 2]; length/width broadcastable to centre[..., 0].
    Returns centres [..., n, 2] and radius [...]."""
    offs = (torch.arange(n, device=centre.device, dtype=centre.dtype) + 0.5) / n - 0.5  # [n]
    along = length[..., None] * offs  # [..., n]
    cs = centre[..., None, :] + along[..., None] * head[..., None, :]
    radius = torch.sqrt((length / (2 * n)) ** 2 + (width / 2) ** 2)
    return cs, radius


def box_corners(centre: torch.Tensor, head: torch.Tensor, length: torch.Tensor,
                width: torch.Tensor) -> torch.Tensor:
    """[..., 4, 2] corners, counter-clockwise."""
    left = torch.stack([-head[..., 1], head[..., 0]], dim=-1)
    hl = (length / 2)[..., None]
    hw = (width / 2)[..., None]
    f, l = head * hl, left * hw
    return torch.stack([centre + f + l, centre - f + l, centre - f - l, centre + f - l], dim=-2)


# ----------------------------------------------------------------------------- obstacles
def build_obstacles(raw: Dict[str, torch.Tensor], neighbors_future: torch.Tensor,
                    include_static: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per scene: obstacles [B, O, T, 5] (x, y, heading, width, length) and valid [B, O, T].

    Agents follow their logged futures (non-reactive); sizes come from the last
    past frame. Static objects stay where they are.
    """
    past = raw["neighbor_agents_past"]            # [B, Na, 21, 11]
    fut = neighbors_future                         # [B, Na, T, 3]
    B, Na, T, _ = fut.shape
    width = past[:, :, -1, 6].clamp_min(0.3)
    length = past[:, :, -1, 7].clamp_min(0.3)
    valid = torch.ne(fut, 0).any(-1)               # [B, Na, T]
    agents = torch.cat([fut, width[:, :, None, None].expand(B, Na, T, 1),
                        length[:, :, None, None].expand(B, Na, T, 1)], dim=-1)
    if not include_static:
        return agents, valid
    st = raw["static_objects"]                     # [B, S, 10]
    S = st.shape[1]
    st_valid = torch.ne(st[..., :6], 0).any(-1)    # [B, S]
    heading = torch.atan2(st[..., 3], st[..., 2])
    st_state = torch.stack([st[..., 0], st[..., 1], heading, st[..., 4].clamp_min(0.3),
                            st[..., 5].clamp_min(0.3)], dim=-1)
    statics = st_state[:, :, None, :].expand(B, S, T, 5)
    return torch.cat([agents, statics], dim=1), torch.cat([valid, st_valid[:, :, None].expand(B, S, T)], dim=1)


def repeat_scene(t: torch.Tensor, k: int) -> torch.Tensor:
    return t.repeat_interleave(k, dim=0) if k > 1 else t


# ----------------------------------------------------------------------------- terms
def _obstacle_gaps(ego_traj: torch.Tensor, obstacles: torch.Tensor, valid: torch.Tensor,
                   n_circles: int) -> torch.Tensor:
    """Circle-approximate signed distance ego<->each obstacle: [N, O, T] (inf where invalid)."""
    N, T, _ = ego_traj.shape
    c, h = ego_pose(ego_traj)
    ego_c, ego_r = box_circles(c, h, torch.full_like(c[..., 0], EGO_LENGTH),
                               torch.full_like(c[..., 0], EGO_WIDTH), n_circles)  # [N,T,n,2], [N,T]
    ob_h = torch.stack([torch.cos(obstacles[..., 2]), torch.sin(obstacles[..., 2])], dim=-1)
    ob_c, ob_r = box_circles(obstacles[..., :2], ob_h, obstacles[..., 4], obstacles[..., 3], n_circles)
    # ego [N,1,T,n,1,2] vs obstacle [N,O,T,1,n,2]
    d = (ego_c[:, None, :, :, None, :] - ob_c[:, :, :, None, :, :]).norm(dim=-1)
    d = d - ego_r[:, None, :, None, None] - ob_r[..., None, None]
    gap = d.flatten(-2).min(dim=-1).values  # [N, O, T]
    return gap.masked_fill(~valid, float("inf"))


def _drivable_excess(ego_traj: torch.Tensor, lanes: torch.Tensor, stride: int) -> torch.Tensor:
    """Distance of the worst ego corner outside all lane corridors: [N, T'] (T' = T/stride)."""
    traj = ego_traj[:, stride - 1::stride]
    c, h = ego_pose(traj)
    corners = box_corners(c, h, torch.full_like(c[..., 0], EGO_LENGTH),
                          torch.full_like(c[..., 0], EGO_WIDTH))  # [N, T', 4, 2]
    centre = lanes[..., 0:2]                       # [N, L, P, 2]
    half_w = 0.5 * (lanes[..., 4:6].norm(dim=-1) + lanes[..., 6:8].norm(dim=-1))  # [N, L, P]
    a, b = centre[:, :, :-1], centre[:, :, 1:]
    seg_valid = torch.ne(lanes[:, :, :-1, :2], 0).any(-1) & torch.ne(lanes[:, :, 1:, :2], 0).any(-1)
    hw = 0.5 * (half_w[:, :, :-1] + half_w[:, :, 1:])
    N, Tp = corners.shape[:2]
    a = a.reshape(N, 1, -1, 2)
    ab = b.reshape(N, 1, -1, 2) - a
    pts = corners.reshape(N, Tp * 4, 1, 2)
    tproj = (((pts - a) * ab).sum(-1) / ab.pow(2).sum(-1).clamp_min(1e-6)).clamp(0, 1)
    dist = (pts - (a + tproj[..., None] * ab)).norm(dim=-1)        # [N, T'*4, S]
    excess = dist - hw.reshape(N, 1, -1)
    excess = excess.masked_fill(~seg_valid.reshape(N, 1, -1), float("inf"))
    per_corner = excess.min(dim=-1).values.reshape(N, Tp, 4)
    no_lanes = ~seg_valid.reshape(N, -1).any(-1)
    per_corner = per_corner.masked_fill(no_lanes[:, None, None], -1.0)  # no map: no penalty
    return per_corner.max(dim=-1).values


def _ttc(gap: torch.Tensor, cfg: SafetyConfig, only: Optional[torch.Tensor] = None) -> torch.Tensor:
    """gap [N, O, T] -> min TTC over obstacles [N, T]; ``only`` [N, O, T] restricts which count."""
    finite = torch.isfinite(gap)
    g = torch.where(finite, gap, torch.zeros_like(gap))
    rate = -(g[..., 1:] - g[..., :-1]) / DT                      # closing speed
    rate = torch.cat([rate, rate[..., -1:]], dim=-1)            # repeat the last value
    both = finite[..., :-1] & finite[..., 1:]
    both = torch.cat([both, both[..., -1:]], dim=-1)
    closing = both & (rate > cfg.min_closing_speed)
    if only is not None:
        closing = closing & only
    ttc = g.clamp_min(0.0) / rate.clamp_min(1e-3)
    ttc = torch.where(closing, ttc.clamp_max(cfg.ttc_cap), torch.full_like(ttc, cfg.ttc_cap))
    return ttc.min(dim=1).values


# ----------------------------------------------------------------------------- constant-velocity projection
STOPPED_SPEED = 5e-3            # m/s, nuPlan's threshold for "ego is stopped"
AHEAD_COS = math.cos(math.radians(30.0))   # nuPlan is_agent_ahead: within 30 deg of the ego heading


def _speeds(ego_traj: torch.Tensor, obstacles: torch.Tensor, valid: torch.Tensor):
    """Forward-difference speeds: ego [N, T], obstacles [N, O, T] (0 where unknown)."""
    ve = (ego_traj[:, 1:, :2] - ego_traj[:, :-1, :2]).norm(dim=-1) / DT
    ve = torch.cat([ve, ve[:, -1:]], dim=1)
    step = (obstacles[:, :, 1:, :2] - obstacles[:, :, :-1, :2]).norm(dim=-1) / DT
    step = step * (valid[:, :, 1:] & valid[:, :, :-1])
    fwd = torch.cat([step, torch.zeros_like(step[..., :1])], dim=-1)
    bwd = torch.cat([torch.zeros_like(step[..., :1]), step], dim=-1)
    nxt = torch.cat([valid[:, :, 1:] & valid[:, :, :-1], torch.zeros_like(valid[:, :, :1])], dim=-1)
    return ve, torch.where(nxt, fwd, bwd)       # last visible frame: use the previous step


@torch.no_grad()
def _relevant(ego_traj, obstacles, valid, horizon: float):
    """nuPlan's relevant tracks: [N, O, T] bool, plus the poses and speeds used."""
    c, h = ego_pose(ego_traj)
    ve, vo = _speeds(ego_traj, obstacles, valid)
    ob_h = torch.stack([torch.cos(obstacles[..., 2]), torch.sin(obstacles[..., 2])], dim=-1)
    ob_c = obstacles[..., :2]
    rel = ob_c - ego_traj[:, None, :, :2]                               # from the rear axle
    ahead = (rel * h[:, None]).sum(-1) > AHEAD_COS * rel.norm(dim=-1)
    # boxes swept over the horizon at constant speed and heading
    ego_sw = box_corners(c + 0.5 * horizon * ve[..., None] * h, h, EGO_LENGTH + horizon * ve,
                         torch.full_like(ve, EGO_WIDTH))
    ob_sw = box_corners(ob_c + 0.5 * horizon * vo[..., None] * ob_h, ob_h, obstacles[..., 4] + horizon * vo,
                        obstacles[..., 3])
    rel_mask = valid & ahead & (ve > STOPPED_SPEED)[:, None] \
        & _sat_overlap(ego_sw[:, None].expand_as(ob_sw), ob_sw)
    return rel_mask, (c, h, ve, ob_c, ob_h, vo)


@torch.no_grad()
def nuplan_ttc_violation(ego_traj, obstacles, valid, cfg: SafetyConfig, overlap_now: torch.Tensor) -> torch.Tensor:
    """[N] bool. Projects ego and relevant obstacles in 0.1 s steps up to ttc_nuplan_min.
    An obstacle the ego has already hit is ignored afterwards; the hit itself counts
    (TTC 0) if the ego is moving. overlap_now [N, O, T]: boxes overlapping at t."""
    relevant, (c, h, ve, ob_c, ob_h, vo) = _relevant(ego_traj, obstacles, valid, cfg.ttc_horizon)
    hit_so_far = overlap_now.cumsum(dim=-1) > 0
    first_hit = overlap_now & (overlap_now.cumsum(dim=-1) == 1)
    bad = (first_hit & (ve > STOPPED_SPEED)[:, None]).flatten(1).any(-1)
    n, o, t = torch.nonzero(relevant & ~hit_so_far, as_tuple=True)
    if n.numel() == 0:
        return bad
    e_len, e_wid = torch.full_like(ve[n, t], EGO_LENGTH), torch.full_like(ve[n, t], EGO_WIDTH)
    hit = torch.zeros_like(n, dtype=torch.bool)
    steps = int(math.floor(cfg.ttc_nuplan_min / DT + 1e-6))
    for k in range(1, steps + 1):
        dt = k * DT
        eb = box_corners(c[n, t] + dt * ve[n, t, None] * h[n, t], h[n, t], e_len, e_wid)
        ob = box_corners(ob_c[n, o, t] + dt * vo[n, o, t, None] * ob_h[n, o, t], ob_h[n, o, t],
                         obstacles[n, o, t, 4], obstacles[n, o, t, 3])
        hit |= _sat_overlap(eb, ob)
    bad[n[hit]] = True
    return bad


def _min_ttc(gap, ego_traj, obstacles, valid, cfg: SafetyConfig) -> torch.Tensor:
    if cfg.ttc_mode == "gap":
        return _ttc(gap, cfg)
    relevant, _ = _relevant(ego_traj.detach(), obstacles, valid, cfg.ttc_horizon)
    return _ttc(gap, cfg, relevant)


def safety_cost(ego_traj: torch.Tensor, obstacles: torch.Tensor, valid: torch.Tensor,
                lanes: torch.Tensor, cfg: SafetyConfig) -> Dict[str, torch.Tensor]:
    """ego_traj [N, T, 4] metric; obstacles/valid/lanes already repeated to N. Returns [N] terms."""
    b = cfg.sharpness
    gap = _obstacle_gaps(ego_traj, obstacles, valid, cfg.n_circles)
    nearest = gap.min(dim=1).values                                       # [N, T]
    nearest = torch.where(torch.isfinite(nearest), nearest, torch.full_like(nearest, 1e3))
    collision = _soft(cfg.margin - nearest, b).sum(-1)
    drivable = _soft(_drivable_excess(ego_traj, lanes, cfg.da_stride) - cfg.da_offset, b).sum(-1) * cfg.da_stride
    ttc = _soft(cfg.ttc_min - _min_ttc(gap, ego_traj, obstacles, valid, cfg), b).sum(-1)
    total = cfg.w_collision * collision + cfg.w_drivable * drivable + cfg.w_ttc * ttc
    return {"total": total, "collision": collision, "drivable": drivable, "ttc": ttc}


# ----------------------------------------------------------------------------- exact checks
def _sat_overlap(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a, b [..., 4, 2] convex quads -> bool [...] (True if they overlap)."""
    def axes(p):
        e = p[..., [1, 2], :] - p[..., [0, 1], :]
        return torch.stack([-e[..., 1], e[..., 0]], dim=-1)  # [..., 2, 2]
    ax = torch.cat([axes(a), axes(b)], dim=-2)               # [..., 4, 2]
    pa = (a[..., None, :, :] * ax[..., :, None, :]).sum(-1)  # [..., 4 axes, 4 pts]
    pb = (b[..., None, :, :] * ax[..., :, None, :]).sum(-1)
    sep = (pa.max(-1).values < pb.min(-1).values) | (pb.max(-1).values < pa.min(-1).values)
    return ~sep.any(-1)


@torch.no_grad()
def safety_metrics(ego_traj: torch.Tensor, obstacles: torch.Tensor, valid: torch.Tensor,
                   lanes: torch.Tensor, cfg: SafetyConfig, chunk: int = 64) -> Dict[str, torch.Tensor]:
    """Per-sample booleans/values [N]: collision, ttc_violation (gap definition, all
    obstacles, ttc_min), ttc_nuplan_violation, drivable_violation, min_ttc."""
    parts = [_safety_metrics(ego_traj[i:i + chunk], obstacles[i:i + chunk], valid[i:i + chunk],
                             lanes[i:i + chunk], cfg) for i in range(0, ego_traj.shape[0], chunk)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def _safety_metrics(ego_traj, obstacles, valid, lanes, cfg):
    c, h = ego_pose(ego_traj)
    ego_box = box_corners(c, h, torch.full_like(c[..., 0], EGO_LENGTH), torch.full_like(c[..., 0], EGO_WIDTH))
    ob_h = torch.stack([torch.cos(obstacles[..., 2]), torch.sin(obstacles[..., 2])], dim=-1)
    ob_box = box_corners(obstacles[..., :2], ob_h, obstacles[..., 4], obstacles[..., 3])  # [N,O,T,4,2]
    overlap = _sat_overlap(ego_box[:, None].expand_as(ob_box), ob_box) & valid
    gap = _obstacle_gaps(ego_traj, obstacles, valid, cfg.n_circles)
    ttc = _ttc(gap, cfg)                       # reported metric keeps one definition in every run
    da = _drivable_excess(ego_traj, lanes, 1)
    return {
        "collision": overlap.flatten(1).any(-1).float(),
        "ttc_violation": (ttc < cfg.ttc_min).any(-1).float(),
        "ttc_nuplan_violation": nuplan_ttc_violation(ego_traj, obstacles, valid, cfg, overlap).float(),
        "drivable_violation": (da > cfg.da_tolerance).any(-1).float(),
        "min_ttc": ttc.min(-1).values,
    }
