import torch

from edgediffus.losses.safety import SafetyConfig, safety_cost, safety_metrics


def straight(T=80, speed=10.0, y=0.0):
    t = torch.arange(1, T + 1) * 0.1
    return torch.stack([speed * t, torch.full_like(t, y), torch.ones_like(t), torch.zeros_like(t)], -1)


def lanes_straight(L=70, P=20, width=3.6):
    lanes = torch.zeros(L, P, 12)
    for j, y in enumerate([-width, 0.0, width]):
        xs = torch.linspace(-20, 120, P)
        lanes[j, :, 0], lanes[j, :, 1] = xs, y
        lanes[j, :-1, 2] = xs[1:] - xs[:-1]
        lanes[j, :, 5], lanes[j, :, 7] = width / 2, -width / 2
    return lanes


def obstacle_at(x, y, T=80, O=3):
    obs = torch.zeros(O, T, 5)
    valid = torch.zeros(O, T, dtype=torch.bool)
    obs[0, :, 0], obs[0, :, 1], obs[0, :, 3], obs[0, :, 4] = x, y, 2.0, 4.8
    valid[0] = True
    return obs, valid


def test_collision_detected_and_costed():
    cfg = SafetyConfig()
    ego = straight()[None]
    lanes = lanes_straight()[None]
    near, vnear = obstacle_at(30.0, 0.0)
    far, vfar = obstacle_at(30.0, 30.0)
    m_near = safety_metrics(ego, near[None], vnear[None], lanes, cfg)
    m_far = safety_metrics(ego, far[None], vfar[None], lanes, cfg)
    assert m_near["collision"].item() == 1.0 and m_far["collision"].item() == 0.0
    c_near = safety_cost(ego, near[None], vnear[None], lanes, cfg)
    c_far = safety_cost(ego, far[None], vfar[None], lanes, cfg)
    assert c_near["collision"] > c_far["collision"]
    assert c_near["ttc"] > c_far["ttc"]


def test_drivable_area():
    cfg = SafetyConfig()
    lanes = lanes_straight()[None]
    obs, valid = obstacle_at(0.0, 50.0)
    on_road = safety_metrics(straight(y=0.0)[None], obs[None], valid[None], lanes, cfg)
    off_road = safety_metrics(straight(y=15.0)[None], obs[None], valid[None], lanes, cfg)
    assert on_road["drivable_violation"].item() == 0.0
    assert off_road["drivable_violation"].item() == 1.0


def test_safety_cost_gradient_moves_away_from_obstacle():
    cfg = SafetyConfig()
    ego = straight()[None].clone().requires_grad_(True)
    obs, valid = obstacle_at(30.0, 1.5)        # slightly left of the path
    cost = safety_cost(ego, obs[None], valid[None], lanes_straight()[None], cfg)
    (cost["collision"] + cost["ttc"]).sum().backward()
    # descending the gradient should push the ego to the right (negative y) near x=30
    assert ego.grad[0, 25:35, 1].sum() > 0
