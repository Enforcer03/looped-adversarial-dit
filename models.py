"""Thin wrapper around both denoisers, built on one class (`looped_dit.model.LoopedMMDiT`).

MiniT2I-B16 is the same architecture as Looped-DiT run with num_loops=1 and no XSA: 17 double-stream
blocks, 2 text blocks, x0-prediction, no timestep conditioning. Its diffusers weights are renamed into
LoopedMMDiT, so the two models share every code path (hooks, loop states, Jacobians).
`tests/test_models.py` checks this against the vendored original `third_party/minit2i/mmdit.py`.

    python models.py --check --model b32 --limit 2     # load, shapes, hooks, grads, VRAM, one sample PNG
    python models.py --download b16,minit2i-b16,b32    # warm the HF cache once, before parallel jobs
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import torch

import common  # noqa: F401  (puts third_party/Looped-DiT on sys.path)
from looped_dit.model import LoopedMMDiT

MINIT2I_REV = (common.ROOT / "third_party" / "minit2i" / "REVISION").read_text().strip()
SPECS = {
    "b16": {"kind": "looped", "repo": "sensenova/Looped-DiT-B16", "file": "looped-dit-b16.pt", "v_clamp": 0.05},
    "b32": {"kind": "looped", "repo": "sensenova/Looped-DiT-B32", "file": "looped-dit-b32.pt", "v_clamp": 0.05},
    "minit2i-b16": {"kind": "stacked", "repo": "MiniT2I/MiniT2I", "revision": MINIT2I_REV, "v_clamp": 0.001,
                    "file": "minit2i-b-16/transformer/diffusion_pytorch_model.safetensors",
                    "config": "minit2i-b-16/transformer/config.json"},
    # Random tiny models for CPU tests / --tiny smoke runs (32x32 images, 16 tokens, 6 unique blocks).
    "tiny": {"kind": "looped", "v_clamp": 0.05},
    "tiny-stacked": {"kind": "stacked", "v_clamp": 0.001},
}  # fmt: skip
TINY_KW = dict(image_size=32, patch_size=8, hidden_size=32, num_heads=2, head_dim=16, mlp_ratio=2.0,
               pca_channels=8, text_dim=16, text_preamble_depth=1, loop_split=(2, 2, 2))  # fmt: skip
TINY_DATA = dict(image_size=32, text_len=8, text_dim=16)


# ---------------------------------------------------------------------------
# MiniT2I -> LoopedMMDiT
# ---------------------------------------------------------------------------

_PREFIX = [("img_embedder.", "img_embed."), ("txt_embedder.", "txt_embed."), ("t_embedder.", "t_embed."),
           ("pooled_embedder.", "pooled_embed."), ("txt_preamble_blocks.", "txt_blocks."),
           ("double_blocks.", "blocks."), ("final_layer.norm_final.", "final_norm."), ("final_layer.linear.", "final.")]  # fmt: skip
_INFIX = [(".img_attn_proj.", ".img_proj."), (".txt_attn_proj.", ".txt_proj."), (".attn_proj.", ".proj.")]


def minit2i_key(k: str) -> str:
    """'model.net.double_blocks.3.img_attn_proj.weight' -> 'blocks.3.img_proj.weight'."""
    for p in ("model.net.", "net."):
        if k.startswith(p):
            k = k[len(p) :]
            break
    for a, b in _PREFIX:
        if k.startswith(a):
            k = b + k[len(a) :]
            break
    for a, b in _INFIX:
        k = k.replace(a, b)
    return k


def minit2i_kwargs(cfg: dict, loop_split=(6, 5, 6)) -> dict:
    """MiniT2I transformer config.json -> LoopedMMDiT kwargs (one pass, no XSA). loop_split only labels
    which 5 blocks sit at the Looped-DiT core position, so both models expose the same block span."""
    assert sum(loop_split) == cfg["depth_double"], (loop_split, cfg["depth_double"])
    assert cfg["txt_hidden_size"] == cfg["hidden_size"]
    return dict(image_size=cfg["image_size"], patch_size=cfg["patch_size"], in_channels=cfg["in_channels"],
                hidden_size=cfg["hidden_size"], num_heads=cfg["num_heads"], head_dim=cfg["head_dim"],
                mlp_ratio=cfg["mlp_ratio"], pca_channels=cfg["pca_channels"], text_dim=cfg["txt_input_size"],
                text_preamble_depth=cfg["txt_preamble_depth"], loop_split=tuple(loop_split), num_loops=1,
                share_loop_weights=True, use_xsa=False)  # fmt: skip


def load_minit2i_state(net: LoopedMMDiT, sd: dict) -> None:
    net.load_state_dict({minit2i_key(k): v for k, v in sd.items()}, strict=True)


# ---------------------------------------------------------------------------
# Wrapper
# ---------------------------------------------------------------------------


class Wrapped:
    """predict x0 / velocity at any loop depth, capture per-block hidden states, expose the core map."""

    def __init__(self, net: LoopedMMDiT, name: str, kind: str, v_clamp: float, meta: dict | None = None):
        self.net, self.name, self.kind, self.v_clamp = net, name, kind, v_clamp
        self.meta = meta or {}
        self._hooks_out: list | None = None
        self._loop_in: list | None = None
        for b in net.blocks:  # permanent, cheap hooks; active only inside capture()/loop_states()
            b.register_forward_hook(self._on_block)
        net.blocks[net.pre].register_forward_pre_hook(self._on_core_in)

    # -- loops ----------------------------------------------------------------
    @property
    def looped(self) -> bool:
        return self.kind == "looped"

    @property
    def trained_loops(self) -> int:
        return self.net.num_loops

    def _L(self, loops: int | None) -> int:
        if not self.looped:
            if loops not in (None, 1):
                raise ValueError(f"{self.name} is a stacked model; loops={loops} is meaningless")
            return 1
        return self.trained_loops if loops is None else int(loops)

    def depth(self, loops: int | None = None) -> int:
        """Effective number of double-stream block applications."""
        n = self.net
        return n.pre + n.core * self._L(loops) + n.post

    # -- forward --------------------------------------------------------------
    def x0(self, x, text, mask, loops=None, exits=()):
        """Clean-image prediction (fp32). With exits, returns (final, {r: x0 after r loops})."""
        if exits and self._hooks_out is not None:
            raise ValueError("capture() with exits would also record the post-blocks of every exit decode; "
                             "capture one depth at a time")  # fmt: skip
        dtype = next(self.net.parameters()).dtype
        return self.net(x.to(dtype), text.to(dtype), mask, num_loops=self._L(loops), exit_loops=tuple(exits))

    def velocity(self, x0, x_t, t):
        """v = (x0_hat - x_t) / clamp(1 - t). t: float or [B]."""
        t = torch.as_tensor(t, device=x_t.device, dtype=torch.float32)
        t = t.reshape(-1, 1, 1, 1) if t.ndim else t
        return (x0.float() - x_t.float()) / (1.0 - t).clamp_min(self.v_clamp)

    def predict_velocity(self, x_t, t, text, mask, loops=None, return_hidden=False):
        """v_theta(x_t, t, c). return_hidden adds the image-stream output of every block application
        (list of [B, tokens, hidden], length depth(loops): pre, core x L, post)."""
        if not return_hidden:
            return self.velocity(self.x0(x_t, text, mask, loops), x_t, t)
        with self.capture() as hs:
            v = self.velocity(self.x0(x_t, text, mask, loops), x_t, t)
        return v, hs

    def exit_velocities(self, x_t, t, text, mask, loops: int, want=None) -> dict[int, torch.Tensor]:
        """{r: v after r loops} for r in `want` (default 1..loops), from one forward pass."""
        want = sorted(set(want or range(1, loops + 1)))
        L = max(want)
        exits = tuple(r for r in want if r < L)
        out = self.x0(x_t, text, mask, L, exits)
        final, inter = (out, {}) if not exits else out
        return {**{r: self.velocity(x, x_t, t) for r, x in inter.items()}, L: self.velocity(final, x_t, t)}

    # -- hooks ----------------------------------------------------------------
    def _on_block(self, mod, args, out):
        if self._hooks_out is not None:
            self._hooks_out.append(out[0])

    def _on_core_in(self, mod, args):
        if self._loop_in is not None:
            self._loop_in.append((args[0].detach(), args[1].detach()))

    @contextlib.contextmanager
    def capture(self):
        self._hooks_out = []
        try:
            yield self._hooks_out
        finally:
            self._hooks_out = None

    @torch.no_grad()
    def loop_states(self, x, text, mask, loops=None) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """(img, txt) entering core pass r, for r = 1..L (stacked: the single pass into blocks[6:11])."""
        self._loop_in = []
        try:
            self.x0(x, text, mask, loops)
            return self._loop_in
        finally:
            self._loop_in = None

    def core_fn(self, img, txt):
        """One pass through the core blocks F: (img, txt) -> (img, txt)."""
        for block in self.net.loop_blocks(1):
            img, txt = block(img, txt)
        return img, txt


def tiny_net(kind: str = "looped", seed: int = 0) -> LoopedMMDiT:
    torch.manual_seed(seed)
    net = LoopedMMDiT(**TINY_KW, num_loops=4 if kind == "looped" else 1, use_xsa=kind == "looped")
    torch.nn.init.normal_(net.final.weight, std=0.05)  # zero-init head would make x0 constant
    return net


def load(name: str, device: torch.device | str = "cpu", dtype=torch.float32) -> Wrapped:
    """fp32 master weights (compute in bf16 under common.autocast). Inputs never need weight grads."""
    spec = SPECS[name]
    meta = {"model_name": name, "model_id": spec.get("repo", "random-tiny")}
    if name.startswith("tiny"):
        net = tiny_net(spec["kind"])
    elif spec["kind"] == "looped":
        from huggingface_hub import hf_hub_download
        from looped_dit.pipeline import load_model

        path = hf_hub_download(spec["repo"], spec["file"])
        net, cfg = load_model(path, torch.device("cpu"), dtype=torch.float32)
        meta.update(checkpoint=path, train_config={k: v for k, v in cfg.to_dict().items() if not isinstance(v, (list, dict)) or k == "loop_split"})
    else:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        cfg = json.loads(Path(hf_hub_download(spec["repo"], spec["config"], revision=spec["revision"])).read_text())
        net = LoopedMMDiT(**minit2i_kwargs(cfg))
        path = hf_hub_download(spec["repo"], spec["file"], revision=spec["revision"])
        load_minit2i_state(net, load_file(path))
        meta.update(checkpoint=path, revision=spec["revision"])
    net = net.to(device=device, dtype=dtype).eval().requires_grad_(False)
    return Wrapped(net, name, spec["kind"], spec["v_clamp"], meta)


# ---------------------------------------------------------------------------
# --check: real-checkpoint sanity run (Modal) or tiny (CPU)
# ---------------------------------------------------------------------------


@torch.no_grad()
def sample(m: Wrapped, text, mask, size: int, steps: int, cfg: float, loops=None, seed: int = common.SEED):
    g = torch.Generator().manual_seed(seed)
    x = (torch.randn(text.shape[0], 3, size, size, generator=g) * common.NOISE_SCALE).to(text.device)
    ts = torch.linspace(0.0, 1.0, steps + 1)
    for i in range(steps):
        x0 = cfg_x0(m, x, text, mask, cfg, loops)
        x = x + m.velocity(x0, x, float(ts[i])) * float(ts[i + 1] - ts[i])
    return x.clamp(-1, 1)


def cfg_x0(m: Wrapped, x, text, mask, cfg: float, loops=None):
    """Classifier-free guidance on the x0 prediction (null prompt = all-zero mask), cond+uncond in one batch."""
    if cfg == 1.0:
        return m.x0(x, text, mask, loops)
    b = x.shape[0]
    out = m.x0(torch.cat([x, x]), torch.cat([text, text]), torch.cat([mask, torch.zeros_like(mask)]), loops)
    cond, unc = out[:b], out[b:]
    return unc + (cond - unc) * cfg


def check(args) -> None:
    from PIL import Image

    dev = common.get_device(args.device)
    tiny = args.model.startswith("tiny")
    data = common.fake_dataset(args.limit, **TINY_DATA) if tiny else common.load_dataset(limit=args.limit)
    t0 = time.time()
    m = load(args.model, dev)
    print(f"loaded {args.model} in {time.time() - t0:.1f}s: {sum(p.numel() for p in m.net.parameters()) / 1e6:.1f}M params, "
          f"split=({m.net.pre},{m.net.core},{m.net.post}) loops_trained={m.trained_loops} grid={m.net.grid} "
          f"xsa={[i for i, b in enumerate(m.net.blocks) if b.use_xsa]}")  # fmt: skip
    x1 = common.to_model_range(data["images"]).to(dev)
    text, mask = data["embeds"].float().to(dev), data["masks"].to(dev)
    noise = common.fixed_noise(data["ids"], x1.shape[1:]).to(dev)
    t = 0.5
    x_t = t * x1 + (1 - t) * common.NOISE_SCALE * noise
    for L in ([1, 2, 3, 4, 6] if m.looped else [None]):
        with common.autocast(dev), torch.no_grad():
            v, hs = m.predict_velocity(x_t, t, text, mask, L, return_hidden=True)
            x0 = m.x0(x_t, text, mask, L)
        mse = (x0 - x1).pow(2).mean().item()
        assert len(hs) == m.depth(L), (len(hs), m.depth(L))
        print(f"  L={L}: v {tuple(v.shape)} finite={bool(torch.isfinite(v).all())} | {len(hs)} hidden x {tuple(hs[0].shape)} "
              f"| x0-vs-x1 mse at t=0.5: {mse:.4f}")  # fmt: skip
    # ||v(x_t + d)||^2 at the trained depth: a change-from-clean loss would have an exactly zero
    # gradient at d = 0 (the reason PGD needs a random start), so it could not show grads flow.
    delta = torch.zeros_like(x_t, requires_grad=True)
    with common.autocast(dev):
        loss = m.predict_velocity(x_t + delta, t, text, mask).pow(2).sum()
    (g,) = torch.autograd.grad(loss, delta)
    print(f"  input grad finite={bool(torch.isfinite(g).all())} |g|={g.norm():.3e}; peak VRAM {common.peak_vram_gb(dev):.2f} GB")
    if args.steps:
        with common.autocast(dev):
            img = sample(m, text[:1], mask[:1], x1.shape[-1], args.steps, args.cfg)
        out = common.RESULTS_DIR / "main" / f"check_{args.model}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(common.to_uint8(img[0]).permute(1, 2, 0).cpu().numpy()).save(out)
        print(f"  sample for {data['captions'][0]!r} -> {out}")
    print(f"check OK in {time.time() - t0:.1f}s")


WEIGHT_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def download(names: list[str]) -> None:
    """Fetch every checkpoint into the HF cache (one writer, so parallel jobs never race on the cache)."""
    for n in names:
        t0 = time.time()
        m = load(n, "cpu")
        print(f"cached {n}: {sum(p.numel() for p in m.net.parameters()) / 1e6:.1f}M params, "
              f"{m.meta.get('checkpoint')} ({time.time() - t0:.0f}s)", flush=True)  # fmt: skip
        del m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", default=None, help="comma-separated model names to cache, then exit")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", default="b32", choices=list(SPECS))
    ap.add_argument("--limit", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50, help="Euler steps for the sample PNG (0 = skip)")
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    if a.download:
        download([n for n in a.download.split(",") if n])
    else:
        check(a)
