import math

import torch

from edgediffus.health import HealthConfig, HealthMonitor


def cfg(**kw):
    base = dict(window=20, max_nonfinite_streak=3, max_nonfinite_frac=0.2, diverge_factor=5.0,
                grad_factor=100.0, min_steps=10, val_factor=10.0)
    base.update(kw)
    return HealthConfig(**base)


def test_healthy_run_passes():
    h = HealthMonitor(cfg())
    for i in range(100):
        assert h.step_ok(1.0 / (1 + i), 1.0)
        if i % 20 == 19:
            assert h.check([torch.nn.Linear(2, 2)])[0]


def test_nan_steps_are_skipped_and_a_streak_fails():
    h = HealthMonitor(cfg())
    for _ in range(30):
        h.step_ok(1.0, 1.0)
    assert not h.step_ok(float("nan"), 1.0)          # skipped
    assert h.check()[0]                               # one bad step is fine
    for _ in range(4):
        h.step_ok(float("inf"), float("nan"))
    ok, why = h.check()
    assert not ok and "in a row" in why[0]


def test_divergence_and_grad_explosion_fail():
    h = HealthMonitor(cfg())
    for _ in range(40):
        h.step_ok(1.0, 1.0)
    assert h.check()[0]                               # sets the reference
    for _ in range(40):
        h.step_ok(50.0, 1e4)
    ok, why = h.check()
    assert not ok and any("diverged" in w for w in why) and any("exploded" in w for w in why)


def test_nan_parameters_and_val_fail():
    h = HealthMonitor(cfg())
    lin = torch.nn.Linear(2, 2)
    with torch.no_grad():
        lin.weight[0, 0] = math.nan
    assert not h.check([lin])[0]
    assert h.check_val({"sinkhorn_to_ref": 0.1})[0]
    assert not h.check_val({"sinkhorn_to_ref": 5.0})[0]
    assert not h.check_val({"minADE": float("nan")})[0]


def test_state_round_trip():
    h = HealthMonitor(cfg())
    for _ in range(40):
        h.step_ok(1.0, 1.0)
    h.check()
    h2 = HealthMonitor(cfg())
    h2.load_state_dict(h.state_dict())
    assert h2.best_loss == h.best_loss and h2.steps == h.steps


def test_tiny_values_do_not_raise_false_alarms():
    h = HealthMonitor(cfg())
    assert h.check_val({"sinkhorn_to_ref": 5e-6})[0]
    assert h.check_val({"sinkhorn_to_ref": 8e-5})[0]      # 16x worse, but still tiny
    for _ in range(40):
        h.step_ok(0.001, 1.0)
    assert h.check()[0]
    for _ in range(40):
        h.step_ok(0.01, 1.0)                               # 10x, but below loss_floor
    assert h.check()[0]
