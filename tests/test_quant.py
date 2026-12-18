import copy

import torch
import torch.nn as nn

from conftest import needs_teacher
from edgediffus.quant.convert import (apply_uniform_bits, calibrate, convert_model, export_quant_state,
                                      import_quant_state, quant_layers)
from edgediffus.quant.fake import fake_quant
from edgediffus.quant.modules import QuantLinear, QuantMHA


def test_fake_quant_levels_and_ste():
    x = torch.linspace(-1, 1, 101, requires_grad=True)
    q = fake_quant(x, torch.tensor(1 / 7), 4)
    assert len(torch.unique(q.detach())) <= 16
    q.sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_quant_mha_matches_torch():
    torch.manual_seed(0)
    mha = nn.MultiheadAttention(32, 4, dropout=0.0, batch_first=True).eval()
    q = QuantMHA(copy.deepcopy(mha), 1).eval()
    x = torch.randn(3, 7, 32)
    kv = torch.randn(3, 9, 32)
    mask = torch.zeros(3, 9, dtype=torch.bool)
    mask[:, 6:] = True
    ref = mha(x, kv, kv, key_padding_mask=mask)[0]
    out = q(x, kv, kv, key_padding_mask=mask)[0]
    assert torch.allclose(ref, out, atol=1e-5)


def test_svd_branch_reduces_weight_error():
    torch.manual_seed(0)
    lin = nn.Linear(64, 64)
    with torch.no_grad():  # weights with a few large low-rank outlier directions
        lin.weight.add_(5 * torch.randn(64, 2) @ torch.randn(2, 64) / 8)
    x = torch.randn(256, 64)
    ref = lin(x)
    errs = {}
    for rank in (0, 4):
        ql = QuantLinear(copy.deepcopy(lin), 1)
        ql.w_bits = 4
        if rank:
            w = ql.weight.detach()
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            ql.lr_a, ql.lr_b = u[:, :rank] * s[:rank], vh[:rank]
        ql.fit_weight_clip()
        errs[rank] = (ql(x) - ref).pow(2).mean().item()
    assert errs[4] < errs[0]


@needs_teacher
def test_converted_model_is_exact_at_full_precision_and_degrades_with_bits(tiny):
    from edgediffus.sampling import SamplerSpec, draw
    model = tiny["model"]
    prep = tiny["prep"]
    spec = SamplerSpec.student(2)
    z_gen = torch.Generator().manual_seed(0)

    def run(m, on_step=None):
        g = torch.Generator().manual_seed(0)
        return draw(m, prep["inputs"], spec, k=2, generator=g, on_step=on_step)["fut"]

    ref = run(model)
    qm = copy.deepcopy(model)
    qs = convert_model(qm, 2)
    on_step = lambda i: setattr(qs, "step", i)  # noqa: E731
    assert torch.allclose(run(qm, on_step), ref, atol=1e-5)
    assert len(quant_layers(qm)) > 20

    def run_fn(cb):
        run(qm, cb)

    errs = {}
    for w, a in ((8, 8), (4, 4)):
        apply_uniform_bits(qm, w, a)
        calibrate(qm, run_fn, scheme="smoothquant", act_method="absmax")
        errs[(w, a)] = (run(qm, on_step) - ref).pow(2).mean().item()
    assert 0 < errs[(8, 8)] < errs[(4, 4)]

    # save / load round trip of a calibrated model
    state = export_quant_state(qm)
    fresh = copy.deepcopy(model)
    fs = convert_model(fresh, 2)
    import_quant_state(fresh, state)
    fresh.load_state_dict(qm.state_dict())
    assert torch.allclose(run(fresh, lambda i: setattr(fs, "step", i)), run(qm, on_step), atol=1e-6)
    del z_gen
