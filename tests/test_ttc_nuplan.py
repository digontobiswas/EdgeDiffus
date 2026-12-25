"""TTC definitions (code review issue 7) and safety-loss options (issue 6)."""
import numpy as np
import pytest
import torch

from test_safety import lanes_straight, straight

from edgediffus.losses.safety import (EGO_LENGTH, EGO_REAR_TO_CENTER, EGO_WIDTH, SafetyConfig, safety_cost,
                                      safety_metrics)

T = 80


def moving(x0, y0, speed, heading=0.0, width=2.0, length=4.8):
    t = torch.arange(1, T + 1) * 0.1
    o = torch.zeros(1, T, 5)
    o[0, :, 0] = x0 + speed * t * np.cos(heading)
    o[0, :, 1] = y0 + speed * t * np.sin(heading)
    o[0, :, 2], o[0, :, 3], o[0, :, 4] = heading, width, length
    return o, torch.ones(1, T, dtype=torch.bool)


def rate(ego, obs, valid, **cfg):
    return safety_metrics(ego[None], obs[None], valid[None], lanes_straight()[None], SafetyConfig(**cfg))


HARMLESS = {"overtaking": (30.0, 3.6, 5.0, 0.0), "overtaken": (-30.0, 3.6, 15.0, 0.0),
            "oncoming": (120.0, 3.6, 10.0, np.pi), "parked": (40.0, 3.6, 0.0, 0.0)}


@pytest.mark.parametrize("name", sorted(HARMLESS))
def test_harmless_adjacent_lane_traffic(name):
    obs, valid = moving(*HARMLESS[name])
    m = rate(straight(), obs, valid)
    assert m["ttc_violation"].item() == 1.0            # the false alarm the review describes
    assert m["ttc_nuplan_violation"].item() == 0.0
    lanes = lanes_straight()[None]
    cost = {k: safety_cost(straight()[None], obs[None], valid[None], lanes,
                           SafetyConfig(ttc_mode=k, sharpness=10.0))["ttc"].item() for k in ("gap", "projected")}
    assert cost["projected"] < 1e-3 < cost["gap"]


def test_real_conflicts_are_kept():
    lanes = lanes_straight()[None]
    for args in ((30.0, 0.0, 0.0, 0.0), (30.0, 0.0, 3.0, 0.0), (45.0, -40.0, 10.0, np.pi / 2)):
        obs, valid = moving(*args)
        assert rate(straight(), obs, valid)["ttc_nuplan_violation"].item() == 1.0, args
        c = safety_cost(straight()[None], obs[None], valid[None], lanes, SafetyConfig(ttc_mode="projected"))
        assert c["ttc"].item() > 1.0, args


def test_drivable_offset_removes_interior_lane_line_penalty():
    obs, valid = moving(0.0, 60.0, 0.0)
    lanes = lanes_straight()[None]

    def cost(y, off):
        return safety_cost(straight(y=y)[None], obs[None], valid[None], lanes,
                           SafetyConfig(sharpness=10.0, da_offset=off))["drivable"].item()
    on_line, off_road = 0.65, 5.0                       # a corner on an interior line / outside the road
    assert cost(on_line, 0.0) > 5.0
    assert cost(on_line, 0.3) < 0.5
    assert cost(off_road, 0.3) > 30.0


def test_projected_mode_gradient_is_finite():
    ego = straight()[None].clone().requires_grad_(True)
    obs, valid = moving(30.0, 0.5, 3.0)
    safety_cost(ego, obs[None], valid[None], lanes_straight()[None],
                SafetyConfig(ttc_mode="projected", sharpness=10.0, da_offset=0.3))["total"].sum().backward()
    assert torch.isfinite(ego.grad).all() and ego.grad.abs().sum() > 0


def test_matches_nuplan_projection_code():
    """Same verdict as nuPlan's own per-timestamp function on random traffic."""
    ttc = pytest.importorskip("nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound")
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.idm.utils import is_agent_ahead

    veh = get_pacifica_parameters()
    assert abs(veh.length - EGO_LENGTH) < 1e-3 and abs(veh.width - EGO_WIDTH) < 1e-3
    assert abs(veh.rear_axle_to_center - EGO_REAR_TO_CENTER) < 1e-3
    rng = np.random.default_rng(0)
    n_pos = 0
    for _ in range(60):
        v = rng.uniform(2, 14)
        ego = straight(speed=v)
        obs, valid = moving(rng.uniform(5, 60), rng.uniform(-8, 8), rng.uniform(0, 12), rng.uniform(-np.pi, np.pi))
        mine = bool(rate(ego, obs, valid)["ttc_nuplan_violation"].item())
        o = obs[0].double().numpy()
        ref, hit = False, False
        for t in range(T):
            rear = StateSE2(float(ego[t, 0]), 0.0, 0.0)
            box = OrientedBox(StateSE2(*o[t, :3]), o[t, 4], o[t, 3], 1.5)
            state = EgoState.build_from_rear_axle(rear, StateVector2D(v, 0.0), StateVector2D(0.0, 0.0), 0.0,
                                                  TimePoint(t * 100000), veh)
            if box.geometry.intersects(state.car_footprint.oriented_box.geometry):
                ref = ref or not hit                   # first contact counts, then the track is dropped
                hit = True
            if hit or not is_agent_ahead(rear, box.center):
                continue
            speed = np.hypot(*(o[1, :2] - o[0, :2])) / 0.1
            val = ttc._compute_time_to_collision_at_timestamp(
                t, state, v, np.array([o[t, :3]]), np.array([speed]), np.array([box]), [], 0.1, 3.0, 5e-3)
            ref = ref or (val is not None and val < 0.95)
        assert mine == ref
        n_pos += ref
    assert 5 < n_pos < 55
