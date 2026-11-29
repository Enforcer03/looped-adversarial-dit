import importlib.util

import pytest
import torch

import common
import models

ROOT = common.ROOT


def _batch(m, b=2, t=0.5):
    d = common.fake_dataset(b, **models.TINY_DATA)
    x1 = common.to_model_range(d["images"])
    n = common.fixed_noise(d["ids"], x1.shape[1:])
    return x1, t * x1 + (1 - t) * 2 * n, d["embeds"], d["masks"]


def _vendored_minit2i():
    spec = importlib.util.spec_from_file_location("minit2i_mmdit", ROOT / "third_party/minit2i/mmdit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_minit2i_matches_original_implementation():
    """Renamed MiniT2I weights in LoopedMMDiT (1 pass, no XSA) == the original MMJiT forward."""
    mm = _vendored_minit2i()
    cfg = dict(image_size=32, patch_size=8, in_channels=3, txt_input_size=16, hidden_size=32, txt_hidden_size=32,
               cond_vec_size=32, depth_double=6, txt_preamble_depth=1, num_heads=2, head_dim=16, mlp_ratio=2.0,
               pca_channels=8)
    torch.manual_seed(1)
    ref = mm.DiffusionModel(mm.MMJiTConfig(**cfg)).eval()
    for p in ref.parameters():
        torch.nn.init.normal_(p, std=0.2)
    sd = {"model." + k: v for k, v in ref.state_dict().items()}  # diffusers wrapper prefix: model.net.*
    net = models.LoopedMMDiT(**models.minit2i_kwargs(cfg, loop_split=(2, 2, 2))).eval()
    models.load_minit2i_state(net, sd)
    _, x_t, text, mask = _batch(None)
    t = torch.full((2,), 0.5)
    with torch.no_grad():
        want = ref.net(x_t, t, text, mask)
        got = net(x_t, text, mask)
        v_want = ref.pred_velocity(x_t, t, text, mask)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), (got - want).abs().max()
    m = models.Wrapped(net, "minit2i", "stacked", 0.001)
    assert torch.allclose(m.velocity(got, x_t, t), v_want, atol=1e-3, rtol=1e-4)
    # The CFG null branch (all-zero mask) matches too.
    with torch.no_grad():
        assert torch.allclose(net(x_t, text, torch.zeros_like(mask)), ref.net(x_t, t, text, torch.zeros_like(mask)), atol=1e-4)


def test_minit2i_key_mapping_covers_real_names():
    assert models.minit2i_key("model.net.double_blocks.3.img_attn_proj.weight") == "blocks.3.img_proj.weight"
    assert models.minit2i_key("model.net.txt_preamble_blocks.1.attn_proj.bias") == "txt_blocks.1.proj.bias"
    assert models.minit2i_key("model.net.final_layer.norm_final.weight") == "final_norm.weight"
    assert models.minit2i_key("model.net.final_layer.linear.bias") == "final.bias"
    assert models.minit2i_key("model.net.mask_token") == "mask_token"
    assert models.minit2i_key("model.net.t_embedder.mlp.0.weight") == "t_embed.mlp.0.weight"


def test_minit2i_real_config_builds_17_blocks():
    import json

    cfg = json.loads((ROOT / "third_party/minit2i/config.json").read_text())
    kw = models.minit2i_kwargs(cfg)
    assert kw["patch_size"] == 16 and kw["num_loops"] == 1 and not kw["use_xsa"]
    with torch.device("meta"):
        net = models.LoopedMMDiT(**kw)
    assert len(net.blocks) == 17 and (net.pre, net.core, net.post) == (6, 5, 6)


@pytest.mark.parametrize("name", ["tiny", "tiny-stacked"])
def test_hooks_record_every_block_application(name):
    m = models.load(name)
    _, x_t, text, mask = _batch(m)
    for L in ([1, 2, 4, 6] if m.looped else [None]):
        v, hs = m.predict_velocity(x_t, 0.5, text, mask, L, return_hidden=True)
        assert len(hs) == m.depth(L) == 2 + 2 * (L or 1) + 2
        assert all(h.shape == (2, 16, 32) for h in hs)
        assert v.shape == x_t.shape and torch.isfinite(v).all()
    assert m._hooks_out is None  # capture cleaned up
    if not m.looped:
        with pytest.raises(ValueError):
            m.x0(x_t, text, mask, loops=3)


def test_core_passes_are_the_same_weights_and_hidden_states_differ_per_loop():
    m = models.load("tiny")
    _, x_t, text, mask = _batch(m)
    with torch.no_grad():
        _, hs = m.predict_velocity(x_t, 0.5, text, mask, 3, return_hidden=True)
    core = hs[2:8]  # 3 loops x 2 core blocks
    assert not torch.allclose(core[1], core[3])  # loop 1 vs loop 2 output of the same block


def test_exits_match_separate_forwards():
    m = models.load("tiny")
    _, x_t, text, mask = _batch(m)
    with torch.no_grad():
        ex = m.exit_velocities(x_t, 0.5, text, mask, 4)
        for r in (1, 2, 3, 4):
            assert torch.allclose(ex[r], m.predict_velocity(x_t, 0.5, text, mask, r), atol=1e-5)
        only = m.exit_velocities(x_t, 0.5, text, mask, 4, want=[1, 4])
    assert set(only) == {1, 4}
    # exit decodes re-run the post blocks, which capture() would record as extra layers
    with pytest.raises(ValueError), m.capture():
        m.exit_velocities(x_t, 0.5, text, mask, 4)
    assert m._hooks_out is None
    with m.capture() as hs:  # a single depth is still fine (no exits requested)
        m.exit_velocities(x_t, 0.5, text, mask, 4, want=[4])
    assert len(hs) == m.depth(4)


def test_velocity_formula_and_t_never_enters_the_network():
    m = models.load("tiny")
    _, x_t, text, mask = _batch(m)
    with torch.no_grad():
        x0 = m.x0(x_t, text, mask)
        for t in (0.2, 0.5, 0.8):
            assert torch.allclose(m.predict_velocity(x_t, t, text, mask), (x0 - x_t) / (1 - t), atol=1e-5)
        v = m.velocity(x0, x_t, torch.tensor([0.2, 0.8]))
        assert torch.allclose(v[1], (x0[1] - x_t[1]) / 0.2, atol=1e-5)
        assert torch.allclose(m.velocity(x0, x_t, 0.99), (x0 - x_t) / 0.05)  # Looped clamp


def test_loop_states_chain_through_core_fn():
    m = models.load("tiny")
    _, x_t, text, mask = _batch(m)
    st = m.loop_states(x_t, text, mask, 3)
    assert len(st) == 3
    with torch.no_grad():
        for r in range(2):
            img, txt = m.core_fn(*st[r])
            assert torch.allclose(img, st[r + 1][0], atol=1e-5) and torch.allclose(txt, st[r + 1][1], atol=1e-5)
    assert len(models.load("tiny-stacked").loop_states(x_t, text, mask)) == 1


def test_input_gradients_are_finite_and_nonzero():
    m = models.load("tiny")
    _, x_t, text, mask = _batch(m)
    d = torch.zeros_like(x_t, requires_grad=True)
    (m.predict_velocity(x_t + d, 0.5, text, mask) ** 2).sum().backward()
    assert torch.isfinite(d.grad).all() and d.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.net.parameters())


def test_check_cli_tiny(capsys):
    import argparse

    models.check(argparse.Namespace(model="tiny", limit=2, steps=3, cfg=6.0, device="cpu"))
    out = capsys.readouterr().out
    assert "check OK" in out and (common.RESULTS_DIR / "main" / "check_tiny.png").exists()
