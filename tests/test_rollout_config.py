import os

import torch

from conftest import needs_teacher
from edgediffus.rollout import agent_timeline, compose, reframe
from edgediffus.utils.config import load_config


@needs_teacher
def test_reframe_identity(tiny):
    prep = tiny["prep"]
    raw, gt = prep["raw"], prep["gt"]
    tl = agent_timeline(raw["neighbor_agents_past"], gt["neighbors_future"])
    B = tl.shape[0]
    state = reframe(raw, tl, gt["neighbors_future"], gt["ego_future"], torch.zeros(B, 3), 0)
    assert torch.allclose(state["raw"]["neighbor_agents_past"], raw["neighbor_agents_past"], atol=1e-5)
    assert torch.allclose(state["raw"]["lanes"], raw["lanes"], atol=1e-5)
    assert torch.allclose(state["gt"]["neighbors_future"], gt["neighbors_future"], atol=1e-5)


@needs_teacher
def test_reframe_moves_world_consistently(tiny):
    prep = tiny["prep"]
    raw, gt = prep["raw"], prep["gt"]
    tl = agent_timeline(raw["neighbor_agents_past"], gt["neighbors_future"])
    B = tl.shape[0]
    pose = torch.tensor([[5.0, 1.0, 0.3]]).repeat(B, 1)
    shift = 10
    st = reframe(raw, tl, gt["neighbors_future"], gt["ego_future"], pose, shift)
    # agent 0's current position, mapped back to the start frame, equals its logged position at `shift`
    local = st["raw"]["neighbor_agents_past"][:, 0, -1, :2]
    back = compose(pose, torch.cat([local, torch.zeros(B, 1)], -1))[:, :2]
    logged = gt["neighbors_future"][:, 0, shift - 1, :2]
    assert torch.allclose(back, logged, atol=1e-4)


def test_config_env_and_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: ${env:ED_TEST_A,3}\nb: x_${env:ED_TEST_B,y}\nc: {d: 1}\n")
    os.environ.pop("ED_TEST_A", None)
    cfg = load_config(str(p), ["c.d=2", "e.f=[1, 2]"])
    assert cfg.a == 3 and cfg.b == "x_y" and cfg.c.d == 2 and cfg.e.f == [1, 2]


def test_config_scientific_notation_is_a_number(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("lr: 1e-4\nother: 2.0e-5\nname: e5\n")
    cfg = load_config(str(p), ["x.lr=5e5"])
    assert cfg.lr == 1e-4 and cfg.other == 2e-5 and cfg.x.lr == 5e5 and cfg.name == "e5"
