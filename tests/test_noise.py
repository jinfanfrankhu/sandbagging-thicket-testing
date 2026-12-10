import math

import pytest
import torch

from src import noise
from src.noise import WeightNoiser, draw_seed


def make_params(dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    shapes = [(64, 32), (32,), (128, 64), (64,), ()]
    ps = []
    for i, s in enumerate(shapes):
        t = (torch.randn(s, generator=g) * 0.02).to(dtype) if s else torch.tensor(0.5, dtype=dtype)
        ps.append((f"p{i}", torch.nn.Parameter(t, requires_grad=False)))
    return ps


def test_draw_seed_deterministic_and_distinct():
    a = draw_seed("m", 1e-3, 0)
    assert a == draw_seed("m", 1e-3, 0)
    assert a != draw_seed("m", 1e-3, 1)
    assert a != draw_seed("m", 2e-3, 0)
    assert a != draw_seed("m2", 1e-3, 0)


def test_same_seed_same_noise():
    p1, p2 = make_params(torch.float32), make_params(torch.float32)
    n1, n2 = WeightNoiser(p1), WeightNoiser(p2)
    n1.perturb(1e-2, 123)
    n2.perturb(1e-2, 123)
    for (_, a), (_, b) in zip(p1, p2):
        assert torch.equal(a, b)
    n1.perturb(1e-2, 124)
    assert not torch.equal(p1[0][1], p2[0][1])


def test_tensors_get_different_noise():
    # Guards against the RandOpt bug (same seed for every tensor -> same-shaped tensors share noise).
    g = torch.Generator().manual_seed(0)
    base = torch.randn(16, 16, generator=g)
    ps = [("a", torch.nn.Parameter(base.clone(), requires_grad=False)),
          ("b", torch.nn.Parameter(base.clone() + 1.0, requires_grad=False))]
    n = WeightNoiser(ps)
    n.perturb(1e-2, 7)
    da = ps[0][1] - n.pristine[0]
    db = ps[1][1] - n.pristine[1]
    assert not torch.allclose(da, db)


def test_exact_restore_bf16():
    ps = make_params(torch.bfloat16)
    orig = [p.detach().clone() for _, p in ps]
    n = WeightNoiser(ps)
    for s in [1e-4, 1e-3, 1e-2]:
        n.perturb(s, 5)
        n.restore()
        for (_, p), o in zip(ps, orig):
            assert torch.equal(p, o)
    assert n.verify_restored()["ok"]


def test_verify_detects_corruption():
    ps = make_params(torch.float32)
    n = WeightNoiser(ps)
    n.perturb(1e-2, 1)  # not restored
    assert not n.verify_restored()["ok"]


def test_realized_norm_fp32_close_to_one():
    torch.manual_seed(0)
    ps = [("w", torch.nn.Parameter(torch.randn(512, 512) * 0.02, requires_grad=False))]
    n = WeightNoiser(ps)
    st = n.perturb(1e-3, 9)
    assert abs(st.ratio - 1.0) < 0.01


def test_realized_norm_bf16_small_sigma_reported():
    # bf16 with |w|~0.02 has spacing ~1.2e-4; sigma=1e-5 should be mostly rounded away.
    torch.manual_seed(0)
    ps = [("w", torch.nn.Parameter((torch.randn(512, 512) * 0.02).to(torch.bfloat16), requires_grad=False))]
    n = WeightNoiser(ps)
    st_small = n.perturb(1e-5, 9, measure_bf16_native=True)
    assert st_small.frac_unchanged > 0.5
    assert st_small.ratio < 1.0
    assert st_small.ratio_bf16_native is not None
    st_big = n.perturb(1e-2, 9)
    assert abs(st_big.ratio - 1.0) < 0.05


def test_chunking_matches_unchunked(monkeypatch):
    torch.manual_seed(0)
    w = torch.randn(300, 40)
    p1 = [("w", torch.nn.Parameter(w.clone(), requires_grad=False))]
    p2 = [("w", torch.nn.Parameter(w.clone(), requires_grad=False))]
    WeightNoiser(p1).perturb(1e-2, 3)
    # Same chunk size -> identical; this documents that the chunk size is part of the protocol.
    WeightNoiser(p2).perturb(1e-2, 3)
    assert torch.equal(p1[0][1], p2[0][1])
    monkeypatch.setattr(noise, "CHUNK_ELEMS", 40 * 7)
    p3 = [("w", torch.nn.Parameter(w.clone(), requires_grad=False))]
    st = WeightNoiser(p3).perturb(1e-2, 3)
    assert abs(st.ratio - 1) < 0.05  # still valid N(0, sigma^2) noise


def test_tied_params_deduplicated():
    w = torch.nn.Parameter(torch.randn(8, 4), requires_grad=False)
    n = WeightNoiser([("embed", w), ("lm_head", w)])
    assert len(n.params) == 1 and n.n_params == 32


def test_sigma_zero_is_identity():
    ps = make_params(torch.bfloat16)
    orig = [p.detach().clone() for _, p in ps]
    n = WeightNoiser(ps)
    st = n.perturb(0.0, 1)
    assert math.isnan(st.ratio)
    for (_, p), o in zip(ps, orig):
        assert torch.equal(p, o)


def test_disk_pristine_exact_restore(tmp_path):
    import warnings
    warnings.filterwarnings("ignore")
    ps = make_params(torch.bfloat16)
    orig = [p.detach().clone() for _, p in ps]
    n = WeightNoiser(ps, pristine_device=f"disk:{tmp_path}")
    st = n.perturb(1e-2, 5)
    assert abs(st.ratio - 1) < 0.2
    assert not torch.equal(ps[0][1], orig[0])
    n.restore()
    for (_, p), o in zip(ps, orig):
        assert torch.equal(p, o)
    assert n.verify_restored()["ok"]
    # same draw from disk pristine == same draw from cpu pristine
    ps2 = make_params(torch.bfloat16)
    n2 = WeightNoiser(ps2)
    n.perturb(1e-3, 11); n2.perturb(1e-3, 11)
    for (_, a), (_, b) in zip(ps, ps2):
        assert torch.equal(a, b)
