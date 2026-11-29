"""PGD, Jacobian spectral norm, SDEdit rollout and image metrics (math in docs/METHOD.md)."""

from __future__ import annotations

from typing import Callable

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import common
from models import Wrapped, cfg_x0


def eps_model(eps_pixels: float) -> float:
    """eps on the [0,1] pixel scale -> radius in the models' [-1,1] space."""
    return 2.0 * eps_pixels


def per_sample(x: torch.Tensor) -> torch.Tensor:
    """Sum over all but the batch dim."""
    return x.flatten(1).sum(1)


# ---------------------------------------------------------------------------
# PGD
# ---------------------------------------------------------------------------


def pgd(
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    eps: float,
    steps: int = 20,
    alpha: float | None = None,
    random_start: bool = True,
    box: tuple[float, float] | None = None,
    generator: torch.Generator | None = None,
    init: torch.Tensor | None = None,
) -> dict:
    """L_inf PGD ascent on loss_fn(delta) -> per-sample loss [B]. eps/alpha are in model units.

    random_start defaults to True: every objective here measures a change from the clean output
    (e.g. ||v(x+d) - v(x)||^2), which is minimal at d = 0 with an exactly zero gradient, so sign-PGD
    started at 0 would never move. The start is uniform in the eps-ball (seed it via `generator`),
    or pass `init` (e.g. common.fixed_uniform per sample id) to make it independent of batching.

    box=(-1, 1) also keeps x + delta a valid image. Returns delta (fp32), loss_init (delta = 0 or the
    random start), loss_final (at the returned delta), and the per-step mean loss trace.
    """
    alpha = eps / 10 if alpha is None else alpha
    delta = torch.zeros_like(x, dtype=torch.float32)
    if init is not None:
        delta = init.to(device=x.device, dtype=torch.float32) * eps
    elif random_start:
        delta = (torch.rand(x.shape, generator=generator, dtype=torch.float32) * 2 - 1).to(x.device) * eps

    def project(d):
        d = d.clamp(-eps, eps)
        return (x + d).clamp(*box) - x if box else d

    delta = project(delta)
    trace = []
    loss_init = None
    for _ in range(steps):
        delta.requires_grad_(True)
        loss = loss_fn(delta)
        (grad,) = torch.autograd.grad(loss.sum(), delta)
        if loss_init is None:
            loss_init = loss.detach()
        trace.append(loss.detach().mean().item())
        delta = project(delta.detach() + alpha * grad.sign())
    with torch.no_grad():
        loss_final = loss_fn(delta)
    trace.append(loss_final.mean().item())
    return {"delta": delta.detach(), "loss_init": loss_init, "loss_final": loss_final.detach(), "trace": trace}


# ---------------------------------------------------------------------------
# Jacobian spectral norm by power iteration on J^T J
# ---------------------------------------------------------------------------


def _bdot(a: tuple, b: tuple) -> torch.Tensor:
    return sum(per_sample(x.float() * y.float()) for x, y in zip(a, b))


def _bnorm(a: tuple) -> torch.Tensor:
    return _bdot(a, a).clamp_min(1e-30).sqrt()


def _bscale(a: tuple, s: torch.Tensor) -> tuple:
    return tuple(x * s.view(-1, *[1] * (x.ndim - 1)).to(x.dtype) for x in a)


def spectral_norm(f: Callable, primals: tuple, iters: int = 20, sample_ids=None, seed: int = common.SEED,
                  return_trace: bool = False):  # fmt: skip
    """Per-sample estimate of ||J_f(primals)||_2 (f maps a tuple of [B, ...] tensors to a tuple).

    Samples never interact inside f (no batch norm), so J is block-diagonal over the batch and every
    norm/dot product here is taken per sample. Jv uses torch.func.jvp, J^T u uses torch.func.vjp. The
    math SDPA backend is forced because fused attention kernels lack forward-mode AD. Runs in the
    dtype of `primals` (call outside autocast, fp32, for a clean estimate).

    Power iteration only ever underestimates, and 5 iterations can be ~10% low, which biases a
    "sigma < 1" reading; hence the default of 20. The start vector is drawn per sample from
    (seed, sample_id), so a sample's estimate does not depend on what else is in the batch (pass
    `sample_ids`; the default, batch positions, is only batch-invariant for a fixed batch).
    return_trace=True also returns [B, iters + 1]: the estimate ||J u_k|| at every iterate (free,
    since Ju is computed anyway), whose last two columns show whether the iteration has settled.
    """
    ids = list(range(primals[0].shape[0])) if sample_ids is None else list(sample_ids)
    u = tuple(common.fixed_noise(ids, p.shape[1:], seed=seed + 1 + k).to(p) for k, p in enumerate(primals))
    u = _bscale(u, 1.0 / _bnorm(u))
    trace = []
    with sdpa_kernel(SDPBackend.MATH):
        _, vjp_fn = torch.func.vjp(f, *primals)
        for _ in range(iters):
            _, ju = torch.func.jvp(f, primals, u)
            trace.append(_bnorm(ju).detach())
            jtju = vjp_fn(ju)
            u = _bscale(jtju, 1.0 / _bnorm(jtju))
        _, ju = torch.func.jvp(f, primals, u)
    sigma = _bnorm(ju).detach()
    return (sigma, torch.stack(trace + [sigma], dim=1)) if return_trace else sigma


# ---------------------------------------------------------------------------
# SDEdit rollout
# ---------------------------------------------------------------------------


@torch.no_grad()
def sdedit(m: Wrapped, x1, noise, text, mask, t0: float = 0.5, steps: int = 50, cfg: float = 6.0, loops=None):
    """Noise x1 to t0 with the given (fixed) noise, then Euler-integrate the CFG velocity to t=1."""
    x = t0 * x1 + (1 - t0) * common.NOISE_SCALE * noise
    ts = torch.linspace(t0, 1.0, steps + 1).tolist()
    for i in range(steps):
        x0 = cfg_x0(m, x, text, mask, cfg, loops)
        x = x + m.velocity(x0, x, ts[i]) * (ts[i + 1] - ts[i])
    return x.float().clamp(-1, 1)


# ---------------------------------------------------------------------------
# Metrics (perceptual nets are loaded lazily; tests use perceptual=False)
# ---------------------------------------------------------------------------


def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-sample PSNR for images in [-1,1] (peak-to-peak range 2)."""
    mse = (a.float() - b.float()).pow(2).flatten(1).mean(1)
    return 10 * torch.log10(4.0 / mse.clamp_min(1e-12))


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.flatten(1).float(), b.flatten(1).float(), dim=1)


class Metrics:
    CLIP_ID = "openai/clip-vit-base-patch16"

    def __init__(self, device, perceptual: bool = True):
        self.device, self.perceptual = device, perceptual
        self._lpips = self._clip = None

    @torch.no_grad()
    def lpips(self, a, b) -> torch.Tensor:
        if not self.perceptual:
            return torch.full((a.shape[0],), float("nan"))
        if self._lpips is None:
            import lpips

            self._lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        return self._lpips(a.float().to(self.device), b.float().to(self.device)).flatten().cpu()

    @torch.no_grad()
    def clip_embed(self, x) -> torch.Tensor:
        if self._clip is None:
            from transformers import CLIPModel

            self._clip = CLIPModel.from_pretrained(self.CLIP_ID).to(self.device).eval()
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=self.device).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=self.device).view(1, 3, 1, 1)
        x = (x.float().to(self.device) + 1) / 2
        x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", align_corners=False, antialias=True)
        return self._clip.get_image_features(pixel_values=(x - mean) / std).float()

    def clip_sim(self, a, b) -> torch.Tensor:
        if not self.perceptual:
            return torch.full((a.shape[0],), float("nan"))
        return cos_sim(self.clip_embed(a), self.clip_embed(b)).cpu()

    def all(self, a, b) -> dict[str, torch.Tensor]:
        return {"lpips": self.lpips(a, b), "psnr": psnr(a, b).cpu(), "clip_sim": self.clip_sim(a, b)}
