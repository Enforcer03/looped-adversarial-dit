import torch

import common
import evals
import models


def _setup(n=2):
    m = models.load("tiny")
    d = common.fake_dataset(n, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    noise = common.fixed_noise(d["ids"], x1.shape[1:])
    x_t = 0.5 * x1 + 0.5 * common.NOISE_SCALE * noise
    return m, d, x_t


def test_velocity_split_matches_exp1_identity():
    m, d, x_t = _setup()
    delta = common.fixed_uniform(d["ids"], x_t.shape[1:], salt=1) * 0.03
    r = evals.velocity_readout(m, x_t, 0.5, d["embeds"], d["masks"], 2, delta)
    with torch.no_grad():
        dx0 = m.x0(x_t + delta, d["embeds"], d["masks"], 2) - m.x0(x_t, d["embeds"], d["masks"], 2)
    assert torch.allclose(r["x0_mse"], dx0.pow(2).flatten(1).mean(1), rtol=1e-4)
    assert torch.allclose(r["trivial_mse"], delta.pow(2).flatten(1).mean(1) / 0.25)


def test_stage_index_and_gain_profiles_and_pass_ratios():
    m, d, x_t = _setup()
    idx = evals.stage_index(m, 3)  # tiny split (2, 2, 2): pre ends at 1, core r at 1 + 2r, final at 9
    assert idx == {"pre": 1, "core1": 3, "core2": 5, "core3": 7, "final": 9}
    delta = common.fixed_uniform(d["ids"], x_t.shape[1:], salt=2) * 0.03
    hc = evals.hidden(m, x_t, d["embeds"], d["masks"], 3)
    ha = evals.hidden(m, x_t + delta, d["embeds"], d["masks"], 3)
    g = evals.gain_profiles(hc, ha, delta, x_t)
    assert g["gamma"].shape == g["gamma_rel"].shape == g["hnorm"].shape == (2, m.depth(3))
    assert torch.isfinite(g["gamma_rel"]).all() and (g["hnorm"] > 0).all()
    rho = evals.pass_ratios(g["gamma_rel"], m, 3)
    assert rho.shape == (2, 3)
    assert torch.allclose(rho[:, 0], g["gamma_rel"][:, 3] / g["gamma_rel"][:, 1])


def test_spectral_per_pass_shapes_and_img_le_joint():
    m, d, x_t = _setup()
    s = evals.spectral_per_pass(m, x_t, d["embeds"], d["masks"], 2, iters=30, sample_ids=d["ids"])
    assert s["sn_joint"].shape == s["sn_img"].shape == s["kappa_img"].shape == (2, 2)
    assert torch.all(s["sn_img"] <= s["sn_joint"] * (1 + 1e-3))  # a sub-block never exceeds the joint norm
