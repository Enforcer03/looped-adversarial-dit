"""PGD / APGD, attack specs, Jacobian spectral norms, SDEdit rollout and image metrics (math in docs/METHOD.md)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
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


def _projector(x: torch.Tensor, eps: float, box: tuple[float, float] | None):
    def project(d):
        d = d.clamp(-eps, eps)
        return (x + d).clamp(*box) - x if box else d

    return project


def _finite(loss: torch.Tensor, grad: torch.Tensor | None = None) -> torch.Tensor:
    ok = torch.isfinite(loss)
    if grad is not None:
        ok &= torch.isfinite(grad).flatten(1).all(1)
    return ok


class _Best:
    """Per-sample best-so-far loss/delta, plus copies of the best delta at requested step indices."""

    def __init__(self, loss, delta, checkpoints):
        self.loss, self.delta = loss.clone(), delta.clone()
        self.marks = set(checkpoints)
        self.ckpt: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def update(self, loss, delta) -> torch.Tensor:
        imp = loss > self.loss  # NaN never improves
        self.loss = torch.where(imp, loss, self.loss)
        self.delta[imp] = delta[imp]
        return imp

    def mark(self, k: int) -> None:
        if k in self.marks:
            self.ckpt[k] = (self.loss.clone().cpu(), self.delta.half().cpu())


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
    return_best: bool = False,
    checkpoints: tuple[int, ...] | None = None,
) -> dict:
    """L_inf PGD ascent on loss_fn(delta) -> per-sample loss [B]. eps/alpha are in model units.

    random_start defaults to True: every objective here measures a change from the clean output
    (e.g. ||v(x+d) - v(x)||^2), which is minimal at d = 0 with an exactly zero gradient, so sign-PGD
    started at 0 would never move. The start is uniform in the eps-ball (seed it via `generator`),
    or pass `init` (e.g. common.fixed_uniform per sample id) to make it independent of batching.

    box=(-1, 1) also keeps x + delta a valid image. Returns delta (fp32), loss_init (delta = 0 or the
    random start), loss_final (at the returned delta), and the per-step mean loss trace.

    return_best / checkpoints (both off by default, which leaves the return value as above) add:
    trace_ps / best_ps [B, steps+1] (loss at iterate k / best so far), best_delta, nan_ps [B], and
    ckpt {k: (best loss [B], best delta fp16 on CPU)} for k in checkpoints. trace_ps[:, -1] is
    loss_final; the returned `delta` stays the last iterate.
    """
    alpha = eps / 10 if alpha is None else alpha
    delta = torch.zeros_like(x, dtype=torch.float32)
    if init is not None:
        delta = init.to(device=x.device, dtype=torch.float32) * eps
    elif random_start:
        delta = (torch.rand(x.shape, generator=generator, dtype=torch.float32) * 2 - 1).to(x.device) * eps
    project = _projector(x, eps, box)
    delta = project(delta)
    track = return_best or bool(checkpoints)
    trace, trace_ps, best_ps = [], [], []
    best, nan_ok = None, None
    loss_init = None
    for k in range(steps):
        delta.requires_grad_(True)
        loss = loss_fn(delta)
        (grad,) = torch.autograd.grad(loss.sum(), delta)
        if loss_init is None:
            loss_init = loss.detach()
        trace.append(loss.detach().mean().item())
        if track:
            ld, dd = loss.detach().float(), delta.detach()
            ok = _finite(ld, grad)
            nan_ok = ok if nan_ok is None else nan_ok & ok
            best = _Best(ld, dd, checkpoints or ()) if best is None else best
            best.update(ld, dd)
            best.mark(k)
            trace_ps.append(ld)
            best_ps.append(best.loss.clone())
        delta = project(delta.detach() + alpha * grad.sign())
    with torch.no_grad():
        loss_final = loss_fn(delta)
    trace.append(loss_final.mean().item())
    out = {"delta": delta.detach(), "loss_init": loss_init, "loss_final": loss_final.detach(), "trace": trace}
    if track:
        lf = loss_final.detach().float()
        if best is None:  # steps == 0
            best, nan_ok = _Best(lf, delta, checkpoints or ()), _finite(lf)
        else:
            best.update(lf, delta)
            nan_ok &= _finite(lf)
        best.mark(steps)
        trace_ps.append(lf)
        best_ps.append(best.loss.clone())
        out.update(trace_ps=torch.stack(trace_ps, 1), best_ps=torch.stack(best_ps, 1), best_delta=best.delta,
                   nan_ps=~nan_ok, ckpt=best.ckpt)  # fmt: skip
    return out


def apgd_schedule(steps: int) -> list[int]:
    """Croce & Hein (2020) checkpoint iterations w_j = ceil(p_j * steps): p0=0, p1=0.22,
    p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06)."""
    p = [0.0, 0.22]
    while p[-1] + max(p[-1] - p[-2] - 0.03, 0.06) <= 1:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    w = {math.ceil(round(q * steps, 6)) for q in p}  # round: 0.57 * 100 must not ceil to 58
    return sorted(k for k in w if k <= steps)


def apgd(
    loss_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    eps: float,
    steps: int = 100,
    n_restarts: int = 1,
    eta0: float = 2.0,
    momentum: float = 0.75,
    rho: float = 0.75,
    box: tuple[float, float] | None = None,
    init_fn: Callable[[int], torch.Tensor] | None = None,
    generator: torch.Generator | None = None,
    checkpoints: tuple[int, ...] = (),
) -> dict:
    """L_inf APGD (Croce & Hein 2020) ascent on loss_fn(delta) -> per-sample loss [B]. eps in model units.

    Per-sample step size eta (starts at eta0 * eps). Step 1 is plain sign ascent; after that
    z = P(d + eta sign g), d <- P(d + momentum (z - d) + (1 - momentum)(d - d_prev)). At each checkpoint
    of apgd_schedule(steps) a sample's eta is halved if fewer than rho of the steps since the last
    checkpoint raised its loss, or if both its best loss and eta are unchanged since then; a halved
    sample restarts from its best delta. Everything is per sample, so results do not depend on batching.

    init_fn(r) gives restart r's start in U[-1, 1] (scaled by eps), e.g.
    lambda r: common.fixed_uniform(ids, shape, salt=base + 1000 * r); default: uniform from `generator`.
    Returns the pgd keys (delta = best over iterates and restarts, loss_final = its loss) plus
    trace_ps / best_ps / eta_ps [B, steps+1] of each sample's winning restart, n_halvings, best_restart,
    nan_ps [B], and ckpt {k: (loss, delta fp16 CPU)}: per sample, the best over restarts of each
    restart's best after k steps (so a k-step checkpoint of R restarts used R * k steps of compute).
    """
    project = _projector(x, eps, box)
    marks = sorted({int(k) for k in checkpoints if 0 <= k <= steps})
    sched = set(apgd_schedule(steps)[1:])
    B = x.shape[0]
    view = (-1,) + (1,) * (x.ndim - 1)

    def loss_grad(d, need_grad=True):
        if not need_grad:
            with torch.no_grad():
                return loss_fn(d).detach().float(), None
        d = d.detach().requires_grad_(True)
        loss = loss_fn(d)
        (g,) = torch.autograd.grad(loss.sum(), d)
        return loss.detach().float(), g.detach()

    out = None
    for r in range(n_restarts):
        if init_fn is not None:
            u = init_fn(r).to(device=x.device, dtype=torch.float32)
        else:
            u = (torch.rand(x.shape, generator=generator, dtype=torch.float32) * 2 - 1).to(x.device)
        delta = project(u * eps)
        loss, g = loss_grad(delta, steps > 0)
        ok = _finite(loss, g)
        best = _Best(loss, delta, marks)
        best_g = g.clone() if g is not None else None
        best.mark(0)
        eta = torch.full((B,), eta0 * eps, device=x.device)
        trace_ps, best_ps, eta_ps = [loss], [best.loss.clone()], [eta.clone()]
        n_incr = torch.zeros(B, device=x.device)
        ck_best, ck_eta, last_w = best.loss.clone(), eta.clone(), 0
        halvings = torch.zeros(B, dtype=torch.long, device=x.device)
        loss_init = loss.clone()
        delta_prev = delta.clone()
        for k in range(1, steps + 1):
            z = project(delta + eta.view(view) * g.sign())
            new = z if k == 1 else project(delta + momentum * (z - delta) + (1 - momentum) * (delta - delta_prev))
            delta_prev, delta = delta, new
            prev = loss
            loss, g_new = loss_grad(delta, k < steps)
            ok &= _finite(loss, g_new)
            n_incr += (loss > prev).float()
            imp = best.update(loss, delta)
            if g_new is not None:
                best_g[imp] = g_new[imp]
                g = g_new
            if k in sched:
                halve = (n_incr < rho * (k - last_w)) | ((eta == ck_eta) & (best.loss == ck_best))
                eta = torch.where(halve, eta / 2, eta)
                halvings += halve.long()
                if halve.any() and k < steps:
                    delta[halve] = best.delta[halve]
                    delta_prev[halve] = best.delta[halve]
                    loss = torch.where(halve, best.loss, loss)
                    g[halve] = best_g[halve]
                n_incr.zero_()
                ck_best, ck_eta, last_w = best.loss.clone(), eta.clone(), k
            best.mark(k)
            trace_ps.append(loss.clone())
            best_ps.append(best.loss.clone())
            eta_ps.append(eta.clone())
        res = {"best": best, "nan": ~ok, "loss_init": loss_init, "trace_ps": torch.stack(trace_ps, 1),
               "best_ps": torch.stack(best_ps, 1), "eta_ps": torch.stack(eta_ps, 1), "n_halvings": halvings}  # fmt: skip
        out = _merge_restart(out, res, r)
    return {"delta": out["delta"], "loss_init": out["loss_init"], "loss_final": out["loss"],
            "trace": out["best_ps"].mean(0).tolist(), "trace_ps": out["trace_ps"], "best_ps": out["best_ps"],
            "eta_ps": out["eta_ps"], "n_halvings": out["n_halvings"], "best_restart": out["best_restart"],
            "nan_ps": out["nan"], "ckpt": out["ckpt"]}  # fmt: skip


def _merge_restart(acc: dict | None, res: dict, r: int) -> dict:
    """Keep, per sample, the restart with the higher best loss; checkpoints are merged per step."""
    b = res["best"]
    if acc is None:
        return {"delta": b.delta, "loss": b.loss, "loss_init": res["loss_init"], "trace_ps": res["trace_ps"],
                "best_ps": res["best_ps"], "eta_ps": res["eta_ps"], "n_halvings": res["n_halvings"],
                "best_restart": torch.zeros_like(res["n_halvings"]), "nan": res["nan"], "ckpt": dict(b.ckpt)}  # fmt: skip
    w = b.loss > acc["loss"]
    for k in ("trace_ps", "best_ps", "eta_ps"):
        acc[k][w] = res[k][w]
    acc["delta"][w] = b.delta[w]
    acc["loss"] = torch.where(w, b.loss, acc["loss"])
    acc["n_halvings"] = torch.where(w, res["n_halvings"], acc["n_halvings"])
    acc["best_restart"] = torch.where(w, torch.full_like(acc["best_restart"], r), acc["best_restart"])
    acc["nan"] = acc["nan"] | res["nan"]
    for k, (lk, dk) in b.ckpt.items():
        la, da = acc["ckpt"][k]
        wk = lk > la
        da[wk] = dk[wk]
        acc["ckpt"][k] = (torch.where(wk, lk, la), da)
    return acc


# ---------------------------------------------------------------------------
# Attack specs: one entry point for every experiment
# ---------------------------------------------------------------------------

CONV_MARKS = (10, 20, 50, 100, 200, 300)


@dataclass(frozen=True)
class AttackSpec:
    """A complete, serialisable attack description (goes into config.json and the row key via `name`).

    kind 'pgd': sign steps of alpha * eps (alpha default 0.1 = exp1-4). kind 'apgd': see apgd().
    dtype is the precision the caller's loss_fn should run in (common.attack_autocast(dev, spec.dtype)).
    """

    name: str
    kind: str = "apgd"
    steps: int = 100
    restarts: int = 1
    alpha: float = 0.1
    eta0: float = 2.0
    momentum: float = 0.75
    rho: float = 0.75
    checkpoints: tuple[int, ...] = ()
    dtype: str = "bf16"

    def to_dict(self) -> dict:
        return asdict(self)


def run_attack(spec: AttackSpec, loss_fn, x, eps: float, ids, base_salt: int, box=None) -> dict:
    """Run `spec` from per-sample seeded starts (restart r uses salt base_salt + 1000 r; restart 0 is the
    salt exp1-4 used). Always returns the tracked keys: delta (best), loss_init, loss_final (at delta),
    trace_ps, best_ps, eta_ps, n_halvings, best_restart, nan_ps, ckpt."""
    shape = x.shape[1:]

    def init_fn(r):
        return common.fixed_uniform(ids, shape, salt=base_salt + 1000 * r)

    if spec.kind == "pgd":
        best_loss, best_delta, best_res, best_r = None, None, None, None
        for r in range(spec.restarts):
            res = pgd(loss_fn, x, eps, spec.steps, alpha=spec.alpha * eps, box=box, init=init_fn(r),
                      return_best=True, checkpoints=spec.checkpoints)  # fmt: skip
            res["best_restart"] = torch.full((x.shape[0],), r, dtype=torch.long)
            if best_res is None:
                best_res = res
                continue
            w = res["best_ps"][:, -1] > best_res["best_ps"][:, -1]
            for k in ("trace_ps", "best_ps", "best_delta"):
                best_res[k][w] = res[k][w]
            best_res["best_restart"][w.cpu()] = r
            best_res["nan_ps"] = best_res["nan_ps"] | res["nan_ps"]
            for k, (lk, dk) in res["ckpt"].items():
                la, da = best_res["ckpt"][k]
                wk = lk > la
                da[wk] = dk[wk]
                best_res["ckpt"][k] = (torch.where(wk, lk, la), da)
        out = {"delta": best_res["best_delta"], "loss_init": best_res["loss_init"],
               "loss_final": best_res["best_ps"][:, -1], "trace_ps": best_res["trace_ps"],
               "best_ps": best_res["best_ps"], "eta_ps": None,
               "n_halvings": torch.zeros(x.shape[0], dtype=torch.long), "best_restart": best_res["best_restart"],
               "nan_ps": best_res["nan_ps"], "ckpt": best_res["ckpt"]}  # fmt: skip
    elif spec.kind == "apgd":
        out = apgd(loss_fn, x, eps, spec.steps, spec.restarts, spec.eta0, spec.momentum, spec.rho, box, init_fn,
                   checkpoints=spec.checkpoints)  # fmt: skip
    else:
        raise ValueError(f"unknown attack kind {spec.kind!r}")
    return out


def convergence_fields(res: dict, j: int, steps: int) -> dict:
    """Flat per-sample row fields: loss_at_{k} (best so far), rel_gain_last25, converged, n_halvings,
    best_restart, nan_flag. rel_gain_last25 = (best[T] - best[ceil(0.75 T)]) / |best[T]|."""
    bp = res["best_ps"][j].float()
    T = bp.shape[0] - 1
    row = {f"loss_at_{k}": bp[k] for k in CONV_MARKS if k <= T}
    q = math.ceil(0.75 * T)
    rel = ((bp[T] - bp[q]) / bp[T].abs().clamp_min(1e-30)).item()
    row.update(rel_gain_last25=rel, converged=bool(rel < 0.01), n_halvings=int(res["n_halvings"][j]),
               best_restart=int(res["best_restart"][j]), nan_flag=bool(res["nan_ps"][j]))  # fmt: skip
    return row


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


def spectral_norm_img(core_fn: Callable, img: torch.Tensor, txt: torch.Tensor, iters: int = 20, sample_ids=None,
                      seed: int = common.SEED) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Image-stream Jacobian norm of one core pass, and its scale-free version.

    sigma_img = ||d img_out / d img_in||_2 with the text state held fixed (text tangent 0, text output
    ignored), so text directions cannot inflate it. kappa = sigma_img * ||img_in|| / ||img_out||: the
    gain in relative units, which removes any 1/||h|| scaling from normalisation layers (kappa = 1 means
    a relative perturbation keeps its relative size). Both [B]; same seeding rules as spectral_norm.
    """
    txt = txt.detach()
    sigma = spectral_norm(lambda i: (core_fn(i, txt)[0],), (img,), iters, sample_ids, seed)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        out = core_fn(img, txt)[0]
    kappa = sigma * _bnorm((img,)) / _bnorm((out,))
    return sigma, kappa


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


def sdedit_grad(m: Wrapped, x1, noise, text, mask, t0: float = 0.5, steps: int = 5, cfg: float = 6.0, loops=None,
                checkpoint: bool = True):  # fmt: skip
    """Differentiable sdedit() (same Euler/CFG update), for attacks that backprop through the edit.

    checkpoint=True recomputes each Euler step in the backward pass (torch.utils.checkpoint, non-reentrant,
    which keeps the autocast state), so memory holds one state per step instead of every activation.
    The caller controls precision with autocast, as for every other forward here.
    """
    x = t0 * x1 + (1 - t0) * common.NOISE_SCALE * noise
    ts = torch.linspace(t0, 1.0, steps + 1).tolist()

    def step(x, i):
        x0 = cfg_x0(m, x, text, mask, cfg, loops)
        return x + m.velocity(x0, x, ts[i]) * (ts[i + 1] - ts[i])

    for i in range(steps):
        x = torch.utils.checkpoint.checkpoint(step, x, i, use_reentrant=False) if checkpoint else step(x, i)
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

    def _load_clip(self):
        if self._clip is None:
            from transformers import CLIPModel

            self._clip = CLIPModel.from_pretrained(self.CLIP_ID).to(self.device).eval().requires_grad_(False)
        return self._clip

    @torch.no_grad()
    def clip_embed(self, x) -> torch.Tensor:
        return self.clip_embed_grad(x)

    @torch.no_grad()
    def clip_text(self, captions: list[str]) -> torch.Tensor:
        """CLIP text features [B, D] (fp32) for prompt-alignment scores."""
        from transformers import CLIPTokenizer

        tok = CLIPTokenizer.from_pretrained(self.CLIP_ID)
        t = tok(list(captions), padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.device)
        return self._load_clip().get_text_features(**t).float()

    def clip_text_sim(self, img, text_feats: torch.Tensor) -> torch.Tensor:
        """Cosine between CLIP image features of `img` and precomputed text features (NaN without CLIP)."""
        if not self.perceptual:
            return torch.full((img.shape[0],), float("nan"))
        return cos_sim(self.clip_embed(img), text_feats).cpu()

    def clip_embed_grad(self, x) -> torch.Tensor:
        """clip_embed with gradients flowing back to x (CLIP weights stay frozen)."""
        self._load_clip()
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
