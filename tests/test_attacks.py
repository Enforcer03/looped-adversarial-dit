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


# ---------------------------------------------------------------------------
# APGD, tracked PGD, attack specs, image-stream spectral norm
# ---------------------------------------------------------------------------


def _tiny_vel_problem(n=3):
    m = models.load("tiny")
    d = common.fake_dataset(n, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    text, mask = d["embeds"], d["masks"]
    with torch.no_grad():
        v0 = m.predict_velocity(x1, 0.5, text, mask)

    def loss_fn(dl):
        return attacks.per_sample((m.predict_velocity(x1 + dl, 0.5, text, mask) - v0) ** 2)

    return d["ids"], x1, loss_fn


def test_pgd_default_return_is_unchanged_and_tracking_is_consistent():
    ids, x1, loss_fn = _tiny_vel_problem(2)
    eps = attacks.eps_model(4 / 255)
    init = common.fixed_uniform(ids, x1.shape[1:], salt=5)
    plain = attacks.pgd(loss_fn, x1, eps, steps=4, init=init)
    assert set(plain) == {"delta", "loss_init", "loss_final", "trace"}
    tr = attacks.pgd(loss_fn, x1, eps, steps=4, init=init, return_best=True, checkpoints=(0, 2, 4))
    assert torch.equal(tr["delta"], plain["delta"]) and torch.allclose(tr["loss_final"], plain["loss_final"])
    assert tr["trace_ps"].shape == (2, 5) and torch.allclose(tr["trace_ps"][:, -1], plain["loss_final"].float())
    assert torch.allclose(tr["trace_ps"][:, 0], plain["loss_init"].float())
    assert torch.all(tr["best_ps"][:, 1:] >= tr["best_ps"][:, :-1])
    assert torch.allclose(tr["best_ps"][:, -1], tr["trace_ps"].max(1).values)
    assert torch.allclose(loss_fn(tr["best_delta"]), tr["best_ps"][:, -1], rtol=1e-5)
    assert set(tr["ckpt"]) == {0, 2, 4} and not tr["nan_ps"].any()


def test_apgd_schedule_matches_croce_hein():
    assert attacks.apgd_schedule(100) == [0, 22, 41, 57, 70, 80, 87, 93, 99]


def test_apgd_best_is_monotone_feasible_and_beats_its_start():
    ids, x1, loss_fn = _tiny_vel_problem(3)
    eps = attacks.eps_model(8 / 255)
    res = attacks.apgd(loss_fn, x1, eps, steps=12, n_restarts=2, box=(-1, 1),
                       init_fn=lambda r: common.fixed_uniform(ids, x1.shape[1:], salt=7 + 1000 * r))
    d = res["delta"]
    assert d.abs().max() <= eps + 1e-6 and (x1 + d).min() >= -1 - 1e-6 and (x1 + d).max() <= 1 + 1e-6
    assert torch.all(res["best_ps"][:, 1:] >= res["best_ps"][:, :-1])  # best-so-far never decreases
    assert torch.all(res["loss_final"] > res["loss_init"])
    assert torch.allclose(loss_fn(d), res["loss_final"], rtol=1e-5)  # returned delta is the best, not the last
    assert res["trace_ps"].shape == res["eta_ps"].shape == (3, 13) and not res["nan_ps"].any()
    assert torch.all(res["eta_ps"][:, 0] == 2 * eps) and torch.all(res["eta_ps"] <= 2 * eps)


def test_apgd_restart0_reproduces_the_pgd_start_and_best_restart_is_the_argmax():
    ids, x1, loss_fn = _tiny_vel_problem(3)
    eps = attacks.eps_model(4 / 255)
    salt = common.config_salt("tiny", 1, 0.5, 4)
    p = attacks.pgd(loss_fn, x1, eps, steps=1, init=common.fixed_uniform(ids, x1.shape[1:], salt=salt))
    per = [attacks.apgd(loss_fn, x1, eps, steps=6, init_fn=lambda _, r=r: common.fixed_uniform(ids, x1.shape[1:], salt=salt + 1000 * r))
           for r in range(3)]  # fmt: skip
    assert torch.allclose(per[0]["trace_ps"][:, 0], p["loss_init"].float())
    both = attacks.apgd(loss_fn, x1, eps, steps=6, n_restarts=3,
                        init_fn=lambda r: common.fixed_uniform(ids, x1.shape[1:], salt=salt + 1000 * r))
    finals = torch.stack([r["loss_final"] for r in per], 1)
    assert torch.equal(both["best_restart"], finals.argmax(1))
    assert torch.allclose(both["loss_final"], finals.max(1).values)


def test_apgd_checkpoints_are_best_so_far_deltas():
    ids, x1, loss_fn = _tiny_vel_problem(2)
    eps = attacks.eps_model(8 / 255)
    res = attacks.apgd(loss_fn, x1, eps, steps=10, checkpoints=(0, 3, 10),
                       init_fn=lambda r: common.fixed_uniform(ids, x1.shape[1:], salt=11))
    assert set(res["ckpt"]) == {0, 3, 10}
    for k, (lk, dk) in res["ckpt"].items():
        assert dk.dtype == torch.float16 and dk.device.type == "cpu"
        assert torch.allclose(lk, res["best_ps"][:, k].cpu())
        assert torch.allclose(loss_fn(dk.float()), lk, rtol=2e-2)  # fp16 storage of delta
    assert torch.equal(res["ckpt"][10][0], res["loss_final"].cpu())


def test_run_attack_specs_and_convergence_fields():
    ids, x1, loss_fn = _tiny_vel_problem(2)
    eps = attacks.eps_model(4 / 255)
    for spec in (attacks.AttackSpec("pgd5", kind="pgd", steps=5, checkpoints=(5,)),
                 attacks.AttackSpec("apgd5x2", steps=5, restarts=2, checkpoints=(5,))):
        res = attacks.run_attack(spec, loss_fn, x1, eps, ids, base_salt=3)
        assert torch.allclose(loss_fn(res["delta"]), res["loss_final"], rtol=1e-5)
        row = attacks.convergence_fields(res, 0, spec.steps)
        assert {"rel_gain_last25", "converged", "n_halvings", "best_restart", "nan_flag"} <= set(row)
        assert row["nan_flag"] is False and 0 <= row["best_restart"] < spec.restarts
        assert spec.to_dict()["name"] == spec.name
    pgd_old = attacks.pgd(loss_fn, x1, eps, steps=5, init=common.fixed_uniform(ids, x1.shape[1:], salt=3))
    res = attacks.run_attack(attacks.AttackSpec("p", kind="pgd", steps=5), loss_fn, x1, eps, ids, base_salt=3)
    assert torch.allclose(res["trace_ps"][:, -1], pgd_old["loss_final"].float())  # restart 0 = the old salt


def test_spectral_norm_img_ignores_the_text_block():
    torch.manual_seed(0)
    A, B, C, D = torch.randn(6, 6), torch.randn(6, 4) * 5, torch.randn(4, 6) * 5, torch.randn(4, 4) * 5
    f = lambda i, t: (i @ A.T + t @ B.T, i @ C.T + t @ D.T)  # noqa: E731
    img, txt = torch.randn(2, 6), torch.randn(2, 4)
    sigma, kappa = attacks.spectral_norm_img(f, img, txt, iters=100)
    assert torch.allclose(sigma, torch.linalg.matrix_norm(A, 2).expand(2), rtol=1e-3)
    joint = attacks.spectral_norm(f, (img, txt), iters=100)
    assert torch.all(joint > sigma * 1.5)  # the old joint estimate is dominated by text directions here
    out = f(img, txt)[0]
    assert torch.allclose(kappa, sigma * img.norm(dim=1) / out.norm(dim=1), rtol=1e-5)


def test_sdedit_grad_matches_sdedit_and_passes_gradients():
    m = models.load("tiny")
    d = common.fake_dataset(2, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    n = common.fixed_noise(d["ids"], x1.shape[1:])
    ref = attacks.sdedit(m, x1, n, d["embeds"], d["masks"], steps=3, cfg=2.0, loops=2)
    delta = torch.zeros_like(x1, requires_grad=True)
    for ck in (True, False):
        out = attacks.sdedit_grad(m, x1 + delta, n, d["embeds"], d["masks"], steps=3, cfg=2.0, loops=2, checkpoint=ck)
        assert torch.allclose(out, ref, atol=1e-5)
        (g,) = torch.autograd.grad(out.pow(2).sum(), delta)
        assert torch.isfinite(g).all() and g.abs().sum() > 0
