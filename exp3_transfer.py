"""Exp 3: cross-loop transferability on Looped-DiT: craft at L_src, evaluate at every L_tgt.

    python exp3_transfer.py --model b32 --limit 10        # smoke
    python exp3_transfer.py                               # full: b16, eps=4/255, t=0.5, 200 images
    python exp3_transfer.py --tiny --limit 2              # CPU test

For each L_src in {1,2,3,4}: d = PGD (20 steps, random start) on ||v^(L_src)(x_t+d) - v^(L_src)(x_t)||^2,
||d||_inf <= 2 eps, x_t = t x1 + (1-t) 2n. For each L_tgt in {1..6}:
  vel_mse  = mean (v^(L_tgt)(x_t+d) - v^(L_tgt)(x_t))^2,  x0_mse (network part, see Exp 1), vel_cos_sim
  lpips/psnr/clip_sim between R^(L_tgt)(x1) and R^(L_tgt)(clip(x1+d))  (SDEdit from t0=0.5, CFG 6, 50 steps;
  the x_t-space delta is applied to x1 as in Exp 2's exp1 source). --sde-steps 0 skips SDEdit.
All 24 (L_src, L_tgt) pairs per sample go to metrics.jsonl; summary.csv carries 4x6 pivots of vel_mse,
x0_mse and lpips (also pivot_<metric>.csv). The diagonal is the white-box attack.
"""

from __future__ import annotations

import argparse
import time

import torch

import attacks
import common
import models
from logger import RunLogger

EXPERIMENT = "exp3-cross-loop-transfer"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap)
    ap.add_argument("--model", default="b16")
    ap.add_argument("--src-loops", default="1,2,3,4")
    ap.add_argument("--tgt-loops", default="1,2,3,4,5,6")
    ap.add_argument("--eps", type=float, default=4.0, help="1/255 units of the [0,1] pixel scale")
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--t0", type=float, default=0.5, help="SDEdit start time")
    ap.add_argument("--sde-steps", type=int, default=50, help="0 = skip the SDEdit metrics")
    ap.add_argument("--cfg", type=float, default=6.0)
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    name = common.model_name(args.model, args.tiny)
    lg = RunLogger(EXPERIMENT, args, {"models": [name], "dtype": "bf16 autocast" if dev.type == "cuda" else "fp32",
                                      "gpu": common.gpu_name(dev), "n_samples": len(data["ids"])}, root=args.out)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged)", flush=True)
    m = models.load(name, dev)
    assert m.looped, "Exp 3 needs a looped model"
    src, tgt = common.parse_list(args.src_loops, int), common.parse_list(args.tgt_loops, int)
    t, e = args.t, args.eps
    eps = attacks.eps_model(e / 255)
    metrics = attacks.Metrics(dev, perceptual=not args.tiny)
    x1_all = common.to_model_range(data["images"])

    def done(s, ls, lt):
        return lg.is_done(sample_id=s, model_name=name, loops_src=ls, loops_tgt=lt, eps=e / 255, t=t, tag="exp3")

    for idx in common.batches(len(data["ids"]), args.bs):
        ids = [data["ids"][i] for i in idx]
        if all(done(s, ls, lt) for s in ids for ls in src for lt in tgt):
            continue
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        x_t = t * x1 + (1 - t) * common.NOISE_SCALE * noise
        with torch.no_grad(), common.autocast(dev):
            v_clean = {L: m.predict_velocity(x_t, t, text, mask, L).float() for L in sorted(set(src) | set(tgt))}
            rec_clean = ({L: attacks.sdedit(m, x1, noise, text, mask, args.t0, args.sde_steps, args.cfg, L) for L in tgt}
                         if args.sde_steps else {})  # fmt: skip
        for ls in src:
            if all(done(s, ls, lt) for s in ids for lt in tgt):
                continue
            t0 = time.time()
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            def loss_fn(d):
                with common.autocast(dev):
                    v = m.predict_velocity(x_t + d, t, text, mask, ls)
                return attacks.per_sample((v.float() - v_clean[ls]) ** 2)

            init = common.fixed_uniform(ids, x1.shape[1:], salt=common.config_salt(name, ls, t, e, "exp3"))
            res = attacks.pgd(loss_fn, x_t, eps, steps=args.steps, init=init)
            d = res["delta"]
            x1_adv = (x1 + d).clamp(-1, 1)
            craft_s = time.time() - t0
            rows = []
            for lt in tgt:
                t1 = time.time()
                with torch.no_grad(), common.autocast(dev):
                    v_adv = m.predict_velocity(x_t + d, t, text, mask, lt).float()
                    rec_adv = attacks.sdedit(m, x1_adv, noise, text, mask, args.t0, args.sde_steps, args.cfg, lt) if args.sde_steps else None
                dv = v_adv - v_clean[lt]
                x0_mse = (dv * (1 - t) + d).pow(2).flatten(1).mean(1).cpu()
                vel_mse = dv.pow(2).flatten(1).mean(1).cpu()
                cos = attacks.cos_sim(v_adv, v_clean[lt]).cpu()
                met = metrics.all(rec_clean[lt], rec_adv) if rec_adv is not None else {}
                el = (craft_s / len(tgt) + time.time() - t1) / len(ids)
                for j, s in enumerate(ids):
                    rows.append({"sample_id": s, "model_name": name, "loops_src": ls, "loops_tgt": lt, "eps": e / 255,
                                 "t": t, "tag": "exp3", "white_box": ls == lt, "extrapolated": lt > m.trained_loops,
                                 "loss_init": res["loss_init"][j], "loss_final": res["loss_final"][j],
                                 "linf_norm": d[j].abs().max(), "l2_norm": d[j].norm(), "vel_mse": vel_mse[j],
                                 "x0_mse": x0_mse[j], "vel_cos_sim": cos[j],
                                 **{k: v[j] for k, v in met.items()}, "elapsed_sec": el,
                                 "peak_vram_gb": common.peak_vram_gb(dev)})  # fmt: skip
            lg.log(rows)
            print(f"  ids {ids[0]}..{ids[-1]} L_src={ls}: vel_mse by L_tgt "
                  + " ".join(f"{r['loops_tgt']}:{float(r['vel_mse']):.3g}" for r in rows[:: len(ids)])
                  + f"  ({time.time() - t0:.1f}s)", flush=True)  # fmt: skip
    pivots = [{"index": "loops_src", "columns": "loops_tgt", "values": v} for v in ("vel_mse", "x0_mse", "lpips")]
    print(f"done: {lg.finish(['model_name', 'loops_src', 'loops_tgt'], pivot=pivots)}")


if __name__ == "__main__":
    main()
