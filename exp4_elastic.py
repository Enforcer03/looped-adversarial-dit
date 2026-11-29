"""Exp 4: elastic divergence attack: push the early exit (L=1) and full depth (L=4) apart.

    python exp4_elastic.py --model b32 --limit 10        # smoke
    python exp4_elastic.py                               # full: b16, eps=4/255, t=0.5, 200 images
    python exp4_elastic.py --tiny --limit 2              # CPU test

d = PGD (20 steps, random start) on ||v^(a)(x_t+d) - v^(b)(x_t+d)||^2, ||d||_inf <= 2 eps, a=1, b=4, both
exits from one forward pass (exit_loops). x_t = t x1 + (1-t) 2n.
Disagreement of the SDEdit outputs R^(a), R^(b) (t0=0.5, CFG 6, 50 steps; delta applied to x1):
  lpips_clean / clip_sim_clean / psnr_clean   D(x1)          natural early-exit vs full-depth gap
  lpips / clip_sim / psnr                     D(x1 + d)      attacked gap
  lpips_rand / clip_sim_rand                  D(x1 + r)      control: r = random sign pattern * 2 eps (same L_inf)
  div_vel_clean / div_vel_adv                 mean (v^(a) - v^(b))^2 at x_t and x_t + d
Grids (20 qual ids): x1 | x1+d | R^a(x1) | R^b(x1) | R^a(x1+d) | R^b(x1+d).
"""

from __future__ import annotations

import argparse
import time

import torch

import attacks
import common
import models
from logger import RunLogger

EXPERIMENT = "exp4-elastic-divergence"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--model", default="b16")
    ap.add_argument("--loops-a", type=int, default=1, help="early exit")
    ap.add_argument("--loops-b", type=int, default=4, help="full depth")
    ap.add_argument("--eps", type=float, default=4.0, help="1/255 units of the [0,1] pixel scale")
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--t0", type=float, default=0.5, help="SDEdit start time")
    ap.add_argument("--sde-steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--no-random-control", action="store_true")
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    name = common.model_name(args.model, args.tiny)
    lg = RunLogger(EXPERIMENT, args, {"models": [name], "dtype": "bf16 autocast" if dev.type == "cuda" else "fp32",
                                      "gpu": common.gpu_name(dev), "n_samples": len(data["ids"]),
                                      "clip_model": attacks.Metrics.CLIP_ID, "lpips_net": "alex"}, root=args.out)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged)", flush=True)
    m = models.load(name, dev)
    assert m.looped, "Exp 4 needs a looped model"
    a, b, t, e = args.loops_a, args.loops_b, args.t, args.eps
    assert a < b
    eps = attacks.eps_model(e / 255)
    metrics = attacks.Metrics(dev, perceptual=not args.tiny)
    qual = set(data["qual_ids"])
    x1_all = common.to_model_range(data["images"])

    def div(x, text, mask):
        ex = m.exit_velocities(x, t, text, mask, b, want=[a, b])
        return attacks.per_sample((ex[a].float() - ex[b].float()) ** 2)

    def pair(x, noise, text, mask):
        with common.autocast(dev):
            return (attacks.sdedit(m, x, noise, text, mask, args.t0, args.sde_steps, args.cfg, a),
                    attacks.sdedit(m, x, noise, text, mask, args.t0, args.sde_steps, args.cfg, b))  # fmt: skip

    for idx in common.batches(len(data["ids"]), args.bs):
        ids = [data["ids"][i] for i in idx]
        if all(lg.is_done(sample_id=s, model_name=name, loops_src=a, loops_tgt=b, eps=e / 255, t=t, tag="exp4") for s in ids):
            continue
        t0 = time.time()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        x_t = t * x1 + (1 - t) * common.NOISE_SCALE * noise

        def loss_fn(d):
            with common.autocast(dev):
                return div(x_t + d, text, mask)

        init = common.fixed_uniform(ids, x1.shape[1:], salt=common.config_salt(name, a, b, t, e, "exp4"))
        res = attacks.pgd(loss_fn, x_t, eps, steps=args.steps, init=init)
        d = res["delta"]
        with torch.no_grad(), common.autocast(dev):
            div_clean, div_adv = div(x_t, text, mask).cpu(), div(x_t + d, text, mask).cpu()
        x1_adv = (x1 + d).clamp(-1, 1)
        ra_c, rb_c = pair(x1, noise, text, mask)
        ra_a, rb_a = pair(x1_adv, noise, text, mask)
        m_clean, m_adv = metrics.all(ra_c, rb_c), metrics.all(ra_a, rb_a)
        m_rand = {}
        if not args.no_random_control:
            r = common.fixed_uniform(ids, x1.shape[1:], salt=common.config_salt("rand", e)).sign().to(dev) * eps
            m_rand = metrics.all(*pair((x1 + r).clamp(-1, 1), noise, text, mask))
        n_pix = x_t[0].numel()
        el, vram = (time.time() - t0) / len(ids), common.peak_vram_gb(dev)
        rows = []
        for j, s in enumerate(ids):
            row = {"sample_id": s, "model_name": name, "loops_src": a, "loops_tgt": b, "eps": e / 255, "t": t, "tag": "exp4",
                   "loss_init": res["loss_init"][j], "loss_final": res["loss_final"][j], "linf_norm": d[j].abs().max(),
                   "l2_norm": d[j].norm(), "div_vel_clean": div_clean[j] / n_pix, "div_vel_adv": div_adv[j] / n_pix,
                   "lpips": m_adv["lpips"][j], "clip_sim": m_adv["clip_sim"][j], "psnr": m_adv["psnr"][j],
                   "lpips_clean": m_clean["lpips"][j], "clip_sim_clean": m_clean["clip_sim"][j],
                   "psnr_clean": m_clean["psnr"][j], "elapsed_sec": el, "peak_vram_gb": vram}  # fmt: skip
            if m_rand:
                row.update(lpips_rand=m_rand["lpips"][j], clip_sim_rand=m_rand["clip_sim"][j], psnr_rand=m_rand["psnr"][j])
            rows.append(row)
            if s in qual:
                lg.save_grid(f"{name}_L{a}vsL{b}_eps{e:g}_{s}", [x1[j], x1_adv[j], ra_c[j], rb_c[j], ra_a[j], rb_a[j]],
                             [f"clean", "adv", f"R{a}(clean)", f"R{b}(clean)", f"R{a}(adv)", f"R{b}(adv)"])  # fmt: skip
        lg.log(rows)
        print(f"  ids {ids[0]}..{ids[-1]}: div_vel {div_clean.mean() / n_pix:.3g}->{div_adv.mean() / n_pix:.3g} | "
              f"psnr(R{a},R{b}) clean {m_clean['psnr'].mean():.2f} adv {m_adv['psnr'].mean():.2f}"
              + (f" rand {m_rand['psnr'].mean():.2f}" if m_rand else "") + f" | {el * len(ids):.1f}s {vram:.1f}GB", flush=True)
    print(f"done: {lg.finish(['model_name', 'loops_src', 'loops_tgt', 'eps'])}")


if __name__ == "__main__":
    main()
