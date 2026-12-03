"""Forward-only readouts shared by experiments: velocity split, hidden-state norms, relative gain, spectra.

Every function returns per-sample tensors on CPU ([B] or [B, k]), so callers can log row j directly.
"""

from __future__ import annotations

import torch

import attacks
import common


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x.float().flatten(1).norm(dim=1)


def velocity_split(v_adv, v_clean, delta, t: float) -> dict[str, torch.Tensor]:
    """exp1's columns. v(x+d) - v(x) = (dx0_hat - d)/(1-t): x0_mse is the network's change, trivial_mse the
    input-blind -d/(1-t) part every function of x_t pays (delta lives in x_t space)."""
    dv = v_adv.float() - v_clean.float()
    d = delta.float()
    return {"vel_mse": dv.pow(2).flatten(1).mean(1).cpu(),
            "vel_cos_sim": attacks.cos_sim(v_adv, v_clean).cpu(),
            "x0_mse": (dv * (1 - t) + d).pow(2).flatten(1).mean(1).cpu(),
            "trivial_mse": (d.pow(2).flatten(1).mean(1) / (1 - t) ** 2).cpu()}  # fmt: skip


@torch.no_grad()
def velocity_readout(m, x_t, t: float, text, mask, loops, delta, v_clean=None, dev=None) -> dict[str, torch.Tensor]:
    """velocity_split of delta at depth `loops` (bf16 autocast, like every attack evaluation)."""
    dev = dev or x_t.device
    with common.autocast(dev):
        if v_clean is None:
            v_clean = m.predict_velocity(x_t, t, text, mask, loops)
        v_adv = m.predict_velocity(x_t + delta, t, text, mask, loops)
    return velocity_split(v_adv, v_clean, delta, t)


def stage_index(m, loops) -> dict[str, int]:
    """Positions in the captured hidden list: end of pre, end of each core pass, end of post."""
    n, L = m.net, m._L(loops)
    out = {"pre": n.pre - 1, **{f"core{r}": n.pre - 1 + n.core * r for r in range(1, L + 1)}}
    out["final"] = m.depth(loops) - 1
    return out


@torch.no_grad()
def hidden(m, x, text, mask, loops, dev=None) -> list[torch.Tensor]:
    """Image-stream output of every block application (bf16 autocast), as fp32."""
    with common.autocast(dev or x.device):
        _, hs = m.predict_velocity(x, 0.5, text, mask, loops, return_hidden=True)  # t only enters v, not h
    return [h.float() for h in hs]


def gain_profiles(h_clean: list, h_adv: list, delta, x_t) -> dict[str, torch.Tensor]:
    """[B, depth] each: hnorm = ||h_l(x_t)||, gamma = ||dh_l|| / ||d|| (exp1), gamma_rel =
    (||dh_l|| / ||h_l||) / (||d|| / ||x_t||), i.e. the gain of a *relative* perturbation."""
    dn, xn = _norm(delta).clamp_min(1e-12), _norm(x_t).clamp_min(1e-12)
    hn = torch.stack([_norm(h) for h in h_clean], 1)
    dh = torch.stack([_norm(a - c) for a, c in zip(h_adv, h_clean)], 1)
    return {"hnorm": hn.cpu(), "gamma": (dh / dn[:, None]).cpu(),
            "gamma_rel": (dh / hn.clamp_min(1e-12) / (dn / xn)[:, None]).cpu()}  # fmt: skip


def pass_ratios(rel: torch.Tensor, m, loops) -> torch.Tensor:
    """rho_r = rel(end of core pass r) / rel(end of pass r-1) (pass 0 = end of pre), [B, L]. rel is a
    [B, depth] relative-size profile (e.g. gamma_rel). rho < 1: the pass shrinks the perturbation."""
    idx = stage_index(m, loops)
    L = m._L(loops)
    pts = [idx["pre"]] + [idx[f"core{r}"] for r in range(1, L + 1)]
    return torch.stack([rel[:, pts[r]] / rel[:, pts[r - 1]].clamp_min(1e-30) for r in range(1, L + 1)], 1)


def spectral_per_pass(m, x_t, text, mask, loops, iters: int = 20, sample_ids=None) -> dict[str, torch.Tensor]:
    """Per core pass r (clean state entering it, fp32, no autocast): sn_joint (old joint (img, txt) norm),
    sn_img (image stream only, text fixed) and kappa_img (sn_img * ||h_in|| / ||h_out||). Each [B, L]."""
    states = m.loop_states(x_t, text, mask, loops)
    joint, img, kap = [], [], []
    for im, tx in states:
        im, tx = im.float(), tx.float()
        joint.append(attacks.spectral_norm(m.core_fn, (im, tx), iters, sample_ids=sample_ids))
        s, k = attacks.spectral_norm_img(m.core_fn, im, tx, iters, sample_ids=sample_ids)
        img.append(s)
        kap.append(k)
    return {"sn_joint": torch.stack(joint, 1).cpu(), "sn_img": torch.stack(img, 1).cpu(),
            "kappa_img": torch.stack(kap, 1).cpu()}  # fmt: skip
