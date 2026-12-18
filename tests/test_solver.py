"""Our samplers against the official Diffusion Planner sampler."""
import copy

import torch

from conftest import needs_teacher


def test_schedule_inverse_lambda():
    from edgediffus.diffusion.schedule import VPLinearSchedule
    s = VPLinearSchedule()
    t = torch.linspace(1e-3, 1.0, 50, dtype=torch.float64)
    assert torch.allclose(s.inverse_lambda(s.lam(t)), t, atol=1e-8)
    assert torch.allclose(s.alpha(t) ** 2 + s.sigma(t) ** 2, torch.ones_like(t))


@needs_teacher
def test_dpm_solver_matches_official(tiny):
    """Our 10-step DPM-Solver++ reproduces the teacher's own inference output."""
    from edgediffus.diffusion.core import encode, initial_x, to_metric
    from edgediffus.diffusion.solvers import dpm_solver_pp

    model, prep = tiny["model"], tiny["prep"]
    inputs = copy.copy(prep["inputs"])
    B = inputs["ego_current_state"].shape[0]
    with torch.no_grad():
        torch.manual_seed(123)
        _, dec = model(copy.copy(inputs))            # official path (eval mode -> DPM-Solver)
        official = dec["prediction"]                 # [B, P, T, 4] metric
        cond = encode(model, inputs)
        P = cond.current_states.shape[1]
        torch.manual_seed(123)
        z = torch.randn(B, P, official.shape[2], 4) * 0.5
        ours = to_metric(model, dpm_solver_pp(model, cond, initial_x(cond, z), steps=10))
    assert torch.allclose(ours, official, atol=1e-4), (ours - official).abs().max()


@needs_teacher
def test_few_step_is_differentiable(tiny):
    from edgediffus.sampling import SamplerSpec, draw
    from edgediffus.teacher import clone_as_student

    student = clone_as_student(tiny["model"]).eval()
    out = draw(student, tiny["prep"]["inputs"], SamplerSpec.student(2), k=3)
    assert out["traj"].shape[0] == 4 * 3
    out["fut"].pow(2).mean().backward()
    grads = [p.grad for p in student.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    # current state slot is pinned
    x0 = out["x0"].reshape(12, out["x0"].shape[1], -1, 4)
    assert torch.allclose(x0[:, :, 0], out["cond_k"].current_states)


def test_student_times():
    from edgediffus.diffusion.solvers import student_times
    assert student_times(1) == [1.0]
    t2 = student_times(2)
    assert t2[0] == 1.0 and 0.0 < t2[1] < 1.0
    assert student_times(2, override=[1.0, 0.3]) == [1.0, 0.3]
