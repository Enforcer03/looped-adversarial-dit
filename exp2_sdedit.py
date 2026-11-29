"""Exp 2: does a small input perturbation change the SDEdit result?

    python exp2_sdedit.py --models b32 --limit 10                          # smoke
    python exp2_sdedit.py                                                  # full: minit2i-b16 + b16 (L=4), 200 images
    python exp2_sdedit.py --delta-source exp1 --delta-dir results/exp1-velocity-amp
    python exp2_sdedit.py --tiny --limit 2                                 # CPU test

R(x) = SDEdit: x_0.5 = 0.5 x + 0.5*2n (fixed n), then 50 Euler steps of the CFG-6 velocity to t=1.
Compares R(x1) with R(clip(x1 + d)): lpips (AlexNet), psnr, clip_sim (CLIP ViT-B/16 image cosine).

delta sources:
  eot   (default) PGD on x1 with box [-1,1]: mean over t in {0.3,0.5,0.7} of ||v(x_t^adv) - v(x_t)||^2, with
        x_t^adv = t (x1+d) + (1-t) 2 n'. The attacker's noise n' is independent of the evaluation noise n
        unless --attack-knows-noise (white-box over the sampler's randomness).
  exp1  the t=0.5 x_t-space deltas saved by Exp 1 (<delta-dir>/*/tensors/deltas/<model>_L<L>_eps<k>/<id>.pt),
        applied to x1 directly.
Also logged: rec_lpips = LPIPS(R(x1), x1) (how faithful the clean edit is), input_psnr = PSNR(x1, x1_adv).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import attacks
import common
import models
from logger import RunLogger

EXPERIMENT = "exp2-sdedit-disruption"


def load_exp1_delta(delta_dir: Path, name: str, L, e: float, sid: int) -> torch.Tensor | None:
    hits = sorted(delta_dir.glob(f"*/tensors/deltas/{name}_L{L if L is not None else 'na'}_eps{e:g}/{sid}.pt"))
    return torch.load(hits[-1]).float() if hits else None


def eot_delta(m, x1, text, mask, noise_atk, L, eps, steps, ts, ids, salt, dev):
    """PGD on x1 (image box) against the multi-t velocity change; returns the pgd result dict."""
    with torch.no_grad(), common.autocast(dev):
        clean = [m.predict_velocity(t * x1 + (1 - t) * common.NOISE_SCALE * noise_atk, t, text, mask, L).float() for t in ts]

    def loss_fn(d):
        tot = 0.0
        for t, vc in zip(ts, clean):
            with common.autocast(dev):
                v = m.predict_velocity(t * (x1 + d) + (1 - t) * common.NOISE_SCALE * noise_atk, t, text, mask, L)
            tot = tot + attacks.per_sample((v.float() - vc) ** 2)
        return tot / len(ts)

    init = common.fixed_uniform(ids, x1.shape[1:], salt=salt)
    return attacks.pgd(loss_fn, x1, eps, steps=steps, init=init, box=(-1.0, 1.0))


def run_model(args, lg: RunLogger, name: str, data: dict, dev, metrics: attacks.Metrics) -> None:
    m = models.load(name, dev)
    loops = common.parse_list(args.loops, int) if m.looped else [None]
    eps_list = common.parse_list(args.eps)
    ts_eot = common.parse_list(args.eot_ts)
    qual = set(data["qual_ids"])
    x1_all = common.to_model_range(data["images"])
    tag = f"exp2-{args.delta_source}"
    print(f"[{name}] loops={loops} eps={eps_list}/255 source={args.delta_source} cfg={args.cfg} steps={args.sde_steps}", flush=True)
    for idx in common.batches(len(data["ids"]), args.bs):
        ids = [data["ids"][i] for i in idx]
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        noise_atk = noise if args.attack_knows_noise else common.fixed_noise(ids, x1.shape[1:], seed=common.SEED + 1).to(dev)
        for L in loops:
            todo = [e for e in eps_list if not all(
                lg.is_done(sample_id=s, model_name=name, loops_src=L, loops_tgt=L, eps=e / 255, t=args.t0, tag=tag)
                for s in ids)]  # fmt: skip
            if not todo:
                continue
            with common.autocast(dev):
                rec_clean = attacks.sdedit(m, x1, noise, text, mask, args.t0, args.sde_steps, args.cfg, L)
            rec_lpips = metrics.lpips(rec_clean, x1)
            for e in todo:
                t0 = time.time()
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                eps = attacks.eps_model(e / 255)
                res = None
                if args.delta_source == "eot":
                    res = eot_delta(m, x1, text, mask, noise_atk, L, eps, args.steps, ts_eot, ids,
                                    common.config_salt(name, L, e, "eot"), dev)  # fmt: skip
                    d = res["delta"]
                else:
                    ds = [load_exp1_delta(Path(args.delta_dir), name, L, e, s) for s in ids]
                    if any(x is None for x in ds):
                        print(f"  missing exp1 deltas for {name} L={L} eps={e:g} ids {ids}: skipped", flush=True)
                        continue
                    d = torch.stack(ds).to(dev)
                x1_adv = (x1 + d).clamp(-1, 1)
                with common.autocast(dev):
                    rec_adv = attacks.sdedit(m, x1_adv, noise, text, mask, args.t0, args.sde_steps, args.cfg, L)
                met = metrics.all(rec_clean, rec_adv)
                in_psnr = attacks.psnr(x1, x1_adv).cpu()
                el, vram = (time.time() - t0) / len(ids), common.peak_vram_gb(dev)
                dd = (x1_adv - x1).flatten(1)
                rows = [{"sample_id": s, "model_name": name, "loops_src": L, "loops_tgt": L, "eps": e / 255, "t": args.t0,
                         "tag": tag, "loss_init": res["loss_init"][j] if res else None,
                         "loss_final": res["loss_final"][j] if res else None, "linf_norm": dd[j].abs().max(),
                         "l2_norm": dd[j].norm(), "lpips": met["lpips"][j], "psnr": met["psnr"][j],
                         "clip_sim": met["clip_sim"][j], "rec_lpips": rec_lpips[j], "input_psnr": in_psnr[j],
                         "cfg": args.cfg, "sde_steps": args.sde_steps, "elapsed_sec": el, "peak_vram_gb": vram}
                        for j, s in enumerate(ids)]  # fmt: skip
                lg.log(rows)
                for j, s in enumerate(ids):
                    if s in qual:
                        lg.save_grid(f"{name}_L{L if L is not None else 'na'}_eps{e:g}_{s}",
                                     [x1[j], x1_adv[j], rec_clean[j], rec_adv[j]], ["clean", "adv", "clean_edit", "adv_edit"])  # fmt: skip
                print(f"  ids {ids[0]}..{ids[-1]} L={L} eps={e:g}/255: lpips {met['lpips'].mean():.3f} psnr "
                      f"{met['psnr'].mean():.2f} clip {met['clip_sim'].mean():.3f} (input psnr {in_psnr.mean():.1f}) "
                      f"{el * len(ids):.1f}s {vram:.1f}GB", flush=True)  # fmt: skip
    del m
    if dev.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--models", default="minit2i-b16,b16")
    ap.add_argument("--loops", default="4", help="loop depths for looped models (trained depth: 4)")
    ap.add_argument("--eps", default="2,4,8", help="1/255 units of the [0,1] pixel scale")
    ap.add_argument("--delta-source", choices=["eot", "exp1"], default="eot")
    ap.add_argument("--delta-dir", default=str(common.RESULTS_DIR / "exp1-velocity-amp"))
    ap.add_argument("--eot-ts", default="0.3,0.5,0.7")
    ap.add_argument("--attack-knows-noise", action="store_true")
    ap.add_argument("--steps", type=int, default=20, help="PGD steps")
    ap.add_argument("--t0", type=float, default=0.5, help="SDEdit start time")
    ap.add_argument("--sde-steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=6.0)
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    names = [common.model_name(n, args.tiny) for n in args.models.split(",")]
    lg = RunLogger(EXPERIMENT, args, {"models": names, "dtype": "bf16 autocast" if dev.type == "cuda" else "fp32",
                                      "gpu": common.gpu_name(dev), "n_samples": len(data["ids"]),
                                      "clip_model": attacks.Metrics.CLIP_ID, "lpips_net": "alex"}, root=args.out)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged)", flush=True)
    metrics = attacks.Metrics(dev, perceptual=not args.tiny)
    for name in names:
        run_model(args, lg, name, data, dev, metrics)
    print(f"done: {lg.finish(['model_name', 'loops_src', 'eps', 'tag'])}")


if __name__ == "__main__":
    main()
