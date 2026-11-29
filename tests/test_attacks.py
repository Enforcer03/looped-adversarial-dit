import torch

import attacks
import common
import models


def test_eps_units():
    assert attacks.eps_model(8 / 255) == 16 / 255


def test_pgd_respects_ball_and_box_and_increases_loss():
    m = models.load("tiny")
    d = common.fake_dataset(2, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    text, mask = d["embeds"], d["masks"]
    eps = attacks.eps_model(8 / 255)
    with torch.no_grad():
        v0 = m.predict_velocity(x1, 0.5, text, mask)
    res = attacks.pgd(lambda dl: attacks.per_sample((m.predict_velocity(x1 + dl, 0.5, text, mask) - v0) ** 2),
                      x1, eps, steps=5, box=(-1, 1), generator=torch.Generator().manual_seed(0))
    dl = res["delta"]
    assert dl.abs().max() <= eps + 1e-6
    assert (x1 + dl).min() >= -1 - 1e-6 and (x1 + dl).max() <= 1 + 1e-6
    assert torch.all(res["loss_final"] > res["loss_init"])
    # without a random start the gradient at delta = 0 is exactly zero and PGD is stuck
    stuck = attacks.pgd(lambda dl: attacks.per_sample((m.predict_velocity(x1 + dl, 0.5, text, mask) - v0) ** 2),
                        x1, eps, steps=2, random_start=False)
    assert stuck["delta"].abs().max() == 0
    assert len(res["trace"]) == 6 and torch.isfinite(res["loss_final"]).all()


def test_pgd_random_start_and_alpha_default():
    x = torch.zeros(2, 3, 4, 4)
    res = attacks.pgd(lambda d: attacks.per_sample(d), x, eps=0.1, steps=3, random_start=True,
                      generator=torch.Generator().manual_seed(0))
    assert torch.allclose(res["delta"], torch.full_like(x, 0.1), atol=1e-6) or res["delta"].max() <= 0.1 + 1e-6
    # linear loss: 3 steps of alpha=eps/10 from a random start
    assert torch.all(res["loss_final"] > res["loss_init"])


def test_spectral_norm_matches_svd_for_linear_maps():
    torch.manual_seed(0)
    W = torch.randn(12, 12)
    W2 = torch.randn(5, 5) * 0.1
    s_true = torch.linalg.matrix_norm(W, ord=2)
    x = torch.randn(3, 12)
    est = attacks.spectral_norm(lambda a: (a @ W.T,), (x,), iters=50)
    assert est.shape == (3,) and torch.allclose(est, s_true.expand(3), rtol=1e-3)
    # joint (tuple) state, block-diagonal map -> max of the two blocks
    est2 = attacks.spectral_norm(lambda a, b: (a @ W.T, b @ W2.T), (x, torch.randn(3, 5)), iters=50)
    assert torch.allclose(est2, s_true.expand(3), rtol=1e-3)
    # power iteration never overestimates (5 iters is a lower bound)
    assert torch.all(attacks.spectral_norm(lambda a: (a @ W.T,), (x,), iters=5) <= s_true * (1 + 1e-4))


def test_spectral_norm_is_batch_invariant_and_trace_is_monotone():
    torch.manual_seed(0)
    W = torch.randn(12, 12)
    x = torch.randn(3, 12)
    f = lambda a: (torch.tanh(a @ W.T),)  # noqa: E731  (input-dependent Jacobian, so samples differ)
    a = attacks.spectral_norm(f, (x,), iters=3, sample_ids=[7, 8, 9])
    b = attacks.spectral_norm(f, (x[1:],), iters=3, sample_ids=[8, 9])
    assert torch.allclose(a[1:], b)  # same sample, different batch -> same estimate
    s, tr = attacks.spectral_norm(lambda z: (z @ W.T,), (x,), iters=10, sample_ids=[1, 2, 3], return_trace=True)
    assert tr.shape == (3, 11) and torch.equal(tr[:, -1], s)
    assert torch.all(tr[:, 1:] >= tr[:, :-1] * (1 - 1e-5))  # power iteration on J^T J never decreases


def test_spectral_norm_converges_on_tiny_core_to_exact_jacobian_norm():
    m = models.load("tiny")
    d = common.fake_dataset(1, **models.TINY_DATA)
    img, txt = m.loop_states(common.to_model_range(d["images"]), d["embeds"], d["masks"], 2)[1]
    ni = img[0].numel()

    def flat(z):
        oi, ot = m.core_fn(z[:ni].view_as(img), z[ni:].view_as(txt))
        return torch.cat([oi.flatten(), ot.flatten()])

    J = torch.autograd.functional.jacobian(flat, torch.cat([img.flatten(), txt.flatten()]))
    est = attacks.spectral_norm(m.core_fn, (img, txt), iters=100, sample_ids=d["ids"])
    assert torch.allclose(est, torch.linalg.matrix_norm(J, 2), rtol=1e-3)


def test_spectral_norm_on_tiny_core_is_finite():
    m = models.load("tiny")
    d = common.fake_dataset(2, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    st = m.loop_states(x1, d["embeds"], d["masks"], 2)
    s = attacks.spectral_norm(m.core_fn, st[0], iters=3)
    assert s.shape == (2,) and torch.isfinite(s).all() and (s > 0).all()


class _ConstModel:
    """x0 = c for conditional rows, u for null-prompt rows: the CFG ODE has a closed form."""

    v_clamp = 1e-6

    def __init__(self, c, u):
        self.c, self.u = c, u

    def x0(self, x, text, mask, loops=None):
        cond = mask.sum(1) > 0
        return torch.where(cond[:, None, None, None], self.c.expand_as(x), self.u.expand_as(x))

    velocity = models.Wrapped.velocity


def test_sdedit_euler_reaches_closed_form_endpoint():
    """dx/dt = (x0_cfg - x)/(1-t) with constant x0_cfg: Euler on this grid lands exactly on x0_cfg."""
    c, u = torch.full((1, 3, 4, 4), 0.3), torch.full((1, 3, 4, 4), 0.1)
    m = _ConstModel(c, u)
    x1, noise = torch.rand(2, 3, 4, 4) * 2 - 1, torch.randn(2, 3, 4, 4)
    mask = torch.ones(2, 5, dtype=torch.long)
    out = attacks.sdedit(m, x1, noise, torch.zeros(2, 5, 16), mask, t0=0.5, steps=7, cfg=2.0)
    assert torch.allclose(out, (u + 2.0 * (c - u)).expand_as(out), atol=1e-5)  # 0.5
    out1 = attacks.sdedit(m, x1, noise, torch.zeros(2, 5, 16), mask, steps=4, cfg=1.0)
    assert torch.allclose(out1, c.expand_as(out1), atol=1e-5)


def test_sdedit_tiny_is_deterministic_given_noise():
    m = models.load("tiny")
    d = common.fake_dataset(2, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    n = common.fixed_noise(d["ids"], x1.shape[1:])
    a = attacks.sdedit(m, x1, n, d["embeds"], d["masks"], steps=3, loops=2)
    b = attacks.sdedit(m, x1, n, d["embeds"], d["masks"], steps=3, loops=2)
    assert torch.equal(a, b) and a.shape == x1.shape and a.abs().max() <= 1


def test_psnr_and_metrics_without_perceptual_nets():
    a = torch.zeros(2, 3, 4, 4)
    b = a + 0.2  # mse 0.04 -> 10 log10(4/0.04) = 20 dB
    assert torch.allclose(attacks.psnr(a, b), torch.tensor([20.0, 20.0]), atol=1e-4)
    r = attacks.Metrics("cpu", perceptual=False).all(a, b)
    assert set(r) == {"lpips", "psnr", "clip_sim"} and torch.isnan(r["lpips"]).all()


def test_fixed_noise_depends_only_on_sample_id():
    a = common.fixed_noise([5, 9], (3, 4, 4))
    b = common.fixed_noise([9, 5], (3, 4, 4))
    assert torch.equal(a[0], b[1]) and not torch.equal(a[0], a[1])


def test_fixed_uniform_init_is_batch_invariant():
    x = torch.zeros(3, 3, 4, 4)
    ids = [11, 12, 13]
    init = common.fixed_uniform(ids, x.shape[1:], salt=common.config_salt("m", 2, 0.5))
    a = attacks.pgd(lambda d: attacks.per_sample(d ** 2), x, eps=0.1, steps=2, init=init)
    b = attacks.pgd(lambda d: attacks.per_sample(d ** 2), x[1:], eps=0.1, steps=2, init=init[1:])
    assert torch.allclose(a["delta"][1:], b["delta"]) and init.abs().max() <= 1
    assert common.config_salt("m", 2, 0.5) == common.config_salt("m", 2, 0.5) != common.config_salt("m", 3, 0.5)
