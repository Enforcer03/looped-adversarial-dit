"""Exp 1: velocity-field PGD fragility, layer-wise amplification gamma(l), core Jacobian spectral norm.

    python exp1_velocity_amp.py --models b32 --limit 10                       # smoke (brief: B32, 10 images)
    python exp1_velocity_amp.py                                               # full: minit2i-b16 + b16, 200 images
    python exp1_velocity_amp.py --tiny --limit 2                              # CPU test

Per (sample, model, L, t, eps): x_t = t x1 + (1-t) 2n with fixed n; PGD (20 steps, random start) on
||v(x_t + d) - v(x_t)||^2 in ||d||_inf <= 2 eps (model units). Logged:
  vel_mse, vel_cos_sim            attacked vs clean velocity
  x0_mse, trivial_mse             split of vel_mse: network change ||dx0_hat||^2 vs the input-blind ||d||^2/(1-t)^2
  gamma_max, gamma_final          over gamma(l) = ||h_l(x_t+d) - h_l(x_t)|| / ||d||, l over all block applications
  spectral_norm_est, sn_loop{r}   ||J_F|| of the 5-block core at the clean state entering loop r
                                  (estimate = mean over loops; the stacked model has one pass through the
                                  same block span blocks[6:11]). Computed once per (sample, L, t), fp32,
                                  by --spectral-iters (20) power iterations from a per-sample seeded start.
  spectral_norm_est5              the same estimate after 5 iterations (the brief's setting; it is a lower
                                  bound and can be ~10% low), for comparison
  spectral_rel_change             max over loops of (s_last - s_prev) / s_last: ~0 means the iteration settled
Tensors: tensors/gamma_parts/*.npz (merged into tensors/gamma.npz at exit) and, at t=0.5 and
eps in --save-delta-eps, tensors/deltas/<model>_L<L>_eps<k>/<sample_id>.pt (fp16) for Exp 2.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import attacks
import common
import models
from logger import RunLogger

EXPERIMENT = "exp1-velocity-amp"


def cfg_tag(model: str, L, t: float, eps_k: float) -> str:
    return f"{model}_L{L if L is not None else 'na'}_t{t:g}_eps{eps_k:g}"


def run_model(args, lg: RunLogger, name: str, data: dict, dev) -> None:
    m = models.load(name, dev)
    loops = [L for L in common.parse_list(args.loops, int)] if m.looped else [None]
    ts, eps_list = common.parse_list(args.ts), common.parse_list(args.eps)
    save_eps = set(common.parse_list(args.save_delta_eps))
    x1_all = common.to_model_range(data["images"])
    print(f"[{name}] loops={loops} t={ts} eps={eps_list}/255 depth={[m.depth(L) for L in loops]}", flush=True)

    for idx in common.batches(len(data["ids"]), args.bs):
        ids = [data["ids"][i] for i in idx]
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        for L in loops:
            for t in ts:
                todo = [e for e in eps_list if not all(
                    lg.is_done(sample_id=s, model_name=name, loops_src=L, loops_tgt=L, eps=e / 255, t=t, tag="exp1")
                    for s in ids)]  # fmt: skip
                if not todo:
                    continue
                x_t = t * x1 + (1 - t) * common.NOISE_SCALE * noise
                with torch.no_grad(), common.autocast(dev):
                    v_clean, h_clean = m.predict_velocity(x_t, t, text, mask, L, return_hidden=True)
                h_clean = [h.float() for h in h_clean]
                sn = sn5 = sn_rel = torch.full((len(ids), 0), float("nan"))
                if args.spectral_iters > 0:  # fp32, outside autocast; once per (L, t), reused for every eps
                    states = m.loop_states(x_t, text, mask, L)
                    out = [attacks.spectral_norm(m.core_fn, tuple(s.float() for s in st), args.spectral_iters,
                                                 sample_ids=ids, return_trace=True) for st in states]  # fmt: skip
                    sn = torch.stack([o[0] for o in out], dim=1).cpu()  # [B, n_loops]
                    tr = torch.stack([o[1] for o in out], dim=1).cpu()  # [B, n_loops, iters + 1]; tr[..., k] = ||J u_k||
                    sn5 = tr[..., 5] if args.spectral_iters >= 5 else torch.full_like(sn, float("nan"))
                    sn_rel = (tr[..., -1] - tr[..., -2]) / tr[..., -1].clamp_min(1e-12)
                for e in todo:
                    t0 = time.time()
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(dev)
                    eps = attacks.eps_model(e / 255)
                    init = common.fixed_uniform(ids, x1.shape[1:], salt=common.config_salt(name, L, t, e))

                    def loss_fn(d):
                        with common.autocast(dev):
                            v = m.predict_velocity(x_t + d, t, text, mask, L)
                        return attacks.per_sample((v.float() - v_clean.float()) ** 2)

                    res = attacks.pgd(loss_fn, x_t, eps, steps=args.steps, init=None if args.no_random_start else init,
                                      random_start=not args.no_random_start)  # fmt: skip
                    d = res["delta"]
                    with torch.no_grad(), common.autocast(dev):
                        v_adv, h_adv = m.predict_velocity(x_t + d, t, text, mask, L, return_hidden=True)
                    d_l2 = d.flatten(1).norm(dim=1).clamp_min(1e-12)
                    gamma = torch.stack([(ha.float() - hc).flatten(1).norm(dim=1) / d_l2
                                         for ha, hc in zip(h_adv, h_clean)], dim=1).cpu()  # [B, depth]  # fmt: skip
                    dv = (v_adv.float() - v_clean.float())
                    vel_mse = dv.pow(2).flatten(1).mean(1).cpu()
                    vel_cos = attacks.cos_sim(v_adv, v_clean).cpu()
                    # v(x+d) - v(x) = (dx0_hat - d)/(1-t): split off the input-blind -d/(1-t) term
                    dx0 = dv * (1 - t) + d
                    x0_mse = dx0.pow(2).flatten(1).mean(1).cpu()
                    trivial_mse = (d.pow(2).flatten(1).mean(1) / (1 - t) ** 2).cpu()
                    el = (time.time() - t0) / len(ids)
                    vram = common.peak_vram_gb(dev)
                    rows = []
                    for j, s in enumerate(ids):
                        row = {"sample_id": s, "model_name": name, "loops_src": L, "loops_tgt": L, "eps": e / 255,
                               "t": t, "tag": "exp1", "depth": m.depth(L),
                               "loss_init": res["loss_init"][j], "loss_final": res["loss_final"][j],
                               "linf_norm": d[j].abs().max(), "l2_norm": d_l2[j], "vel_mse": vel_mse[j],
                               "vel_cos_sim": vel_cos[j], "x0_mse": x0_mse[j], "trivial_mse": trivial_mse[j], "gamma_max": gamma[j].max(), "gamma_final": gamma[j, -1],
                               "spectral_norm_est": sn[j].mean() if sn.shape[1] else None,
                               "spectral_norm_est5": sn5[j].mean() if sn.shape[1] else None,
                               "spectral_rel_change": sn_rel[j].max() if sn.shape[1] else None,
                               "elapsed_sec": el, "peak_vram_gb": vram}  # fmt: skip
                        row.update({f"sn_loop{r + 1}": sn[j, r] for r in range(sn.shape[1])})
                        rows.append(row)
                    lg.log(rows)
                    tag = cfg_tag(name, L, t, e)
                    parts = lg.dir / "tensors" / "gamma_parts"
                    parts.mkdir(exist_ok=True)
                    np.savez_compressed(parts / f"{tag}__{ids[0]}.npz", sample_ids=np.array(ids), gamma=gamma.numpy(),
                                        spectral=sn.numpy(), trace=np.array(res["trace"]))  # fmt: skip
                    if t == 0.5 and e in save_eps:
                        ddir = lg.dir / "tensors" / "deltas" / f"{name}_L{L if L is not None else 'na'}_eps{e:g}"
                        ddir.mkdir(parents=True, exist_ok=True)
                        for j, s in enumerate(ids):
                            torch.save(d[j].half().cpu().clone(), ddir / f"{s}.pt")
                    print(f"  ids {ids[0]}..{ids[-1]} L={L} t={t} eps={e:g}/255: loss {res['loss_init'].mean():.3g}->"
                          f"{res['loss_final'].mean():.3g} vel_mse {vel_mse.mean():.3g} cos {vel_cos.mean():.3f} "
                          f"gamma_max {gamma.max(1).values.mean():.3g} sn {sn.mean():.3g} "
                          f"{el * len(ids):.1f}s {vram:.1f}GB", flush=True)  # fmt: skip
    del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def merge_gamma(root: Path, out: Path) -> None:
    """All runs' gamma parts -> one npz: per config tag, sample_ids [N], gamma [N, depth], spectral [N, loops]."""
    acc: dict[str, dict[int, tuple]] = {}
    for f in sorted(root.glob("*/tensors/gamma_parts/*.npz")):
        tag = f.name.split("__")[0]
        z = np.load(f)
        for j, s in enumerate(z["sample_ids"]):
            acc.setdefault(tag, {})[int(s)] = (z["gamma"][j], z["spectral"][j])
    arrays = {}
    for tag, d in acc.items():
        sids = sorted(d)
        arrays[f"{tag}/sample_ids"] = np.array(sids)
        arrays[f"{tag}/gamma"] = np.stack([d[s][0] for s in sids])
        arrays[f"{tag}/spectral"] = np.stack([d[s][1] for s in sids])
    np.savez_compressed(out, **arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--models", default="minit2i-b16,b16")
    ap.add_argument("--loops", default="1,2,3,4,6")
    ap.add_argument("--ts", default="0.2,0.5,0.8")
    ap.add_argument("--eps", default="2,4,8", help="in 1/255 units of the [0,1] pixel scale")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--spectral-iters", type=int, default=20,
                    help="power iterations for ||J_F|| (0 disables; 5 underestimates, see docs/METHOD.md)")
    ap.add_argument("--save-delta-eps", default="4", help="eps values (1/255) whose t=0.5 deltas are saved for Exp 2")
    ap.add_argument("--no-random-start", action="store_true", help="debug only: PGD cannot leave d=0 on this loss")
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    names = [common.model_name(n, args.tiny) for n in args.models.split(",")]
    lg = RunLogger(EXPERIMENT, args, {"models": names, "dtype": "bf16 autocast" if dev.type == "cuda" else "fp32",
                                      "gpu": common.gpu_name(dev), "n_samples": len(data["ids"]),
                                      "eps_units": "1/255 of [0,1]; model-space radius = 2*eps"},
                   root=args.out)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged)", flush=True)
    for name in names:
        run_model(args, lg, name, data, dev)
    merge_gamma(lg.root, lg.dir / "tensors" / "gamma.npz")
    out = lg.finish(["model_name", "loops_src", "t", "eps"])
    print(f"done: {out}")


if __name__ == "__main__":
    main()
