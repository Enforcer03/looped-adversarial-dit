"""Exp 6: strong, stealthy elastic attack: split the early exit L=a from the full depth L=b of Looped-DiT.

    python exp6_elastic.py --model b32 --ids 0:4 --objectives div_x0,stealth_x0_lam1 --x0-attack apgd20    # smoke
    python exp6_elastic.py --model b32 --ids 0:2 --objectives e2e_clip --e2e-attack apgd5 --attack-sde-steps 5
    python exp6_elastic.py --qual-only --pairs 1-4 --eps 4,8                                    # pilot (20 qual ids)
    python exp6_elastic.py --tiny --limit 2                                                     # CPU test

Built from exp4_elastic.py, with the perturbation moved to the image: delta lives on x1, ||delta||_inf <= 2 eps,
x1 + delta in [-1, 1], and x_t(delta) = t (x1 + delta) + (1-t) 2n with the same noise n as the SDEdit
evaluation (attack_knows_noise), so the attack sees exactly the perturbation the edit sees (exp4 saw 0.5 delta).

Objectives (--objectives; x0 objectives average over --eot-ts and use x0_hat, not v, because
v^a - v^b = (x0^a - x0^b)/(1-t) would weight late t by 1/(1-t)^2). Both exits come from one forward:
  div_x0            ||x0^a(x_t(d)) - x0^b(x_t(d))||^2
  stealth_x0_lam<k> ||x0^a(d) - x0^a(0)||^2 - k ||x0^b(d) - x0^b(0)||^2   (break the cheap exit, keep full depth)
  wb_x0             ||x0^b(d) - x0^b(0)||^2: standard white-box attack on L=b alone (baseline; one delta per eps,
                    logged once per pair so lpips_ab exists)
  e2e_clip          backprop through K-step CFG SDEdit rollouts of both exits (--attack-sde-steps), loss
                    1 - cos(CLIP(R^a), CLIP(R^b)); --e2e-loss mse uses mean (R^a - R^b)^2 (forced under --tiny)
Attacks: --x0-attack (default apgd200x2) for the x0 objectives, --e2e-attack (default apgd50) for e2e_clip,
which runs --e2e-bs images at a time (default 1).

Evaluation: SDEdit from t0 (default 0.5), --sde-steps (50), CFG 6, for exits a and b, under clean x1, x1+delta and
a random-sign control x1 + r (r = +-2eps, same L_inf; exp4's control). Per row:
  lpips_ab, psnr_ab, clip_ab (adv) and *_clean, *_rand           between the two exits
  lpips_a_self, lpips_b_self, clip_a_self, clip_b_self           each exit's adv edit vs its own clean edit
  clip_text_a, clip_text_b (adv) and *_clean                     CLIP image-text cosine with the COCO caption
  input_psnr, linf_norm, l2_norm, linf_ok, box_ok, loss_*, convergence fields, attack_sec, eval_sec
Rows are keyed by KEY_V2 with tag='exp6', loops_src=a, loops_tgt=b, pair='a-b', objective, attack, space='x1',
sde_steps. Tensors: deltas/<tag>/<id>.pt (fp16; --save-deltas all|qual|none), traces/. Qualitative (qual ids):
x1 | x1+d | 10|d| | R^a(clean) | R^b(clean) | R^a(adv) | R^b(adv), per-image scores in qualitative/index.csv.
"""

from __future__ import annotations

import argparse
import csv
import re
import time

import numpy as np
import torch

import attacks
import common
import models
from logger import KEY_V2, RunLogger

EXPERIMENT = "exp6-elastic-strong"
TAG = "exp6"
X0_OBJECTIVES = re.compile(r"div_x0|wb_x0|stealth_x0_lam[0-9.]+")


def parse_spec(name: str, dtype: str) -> attacks.AttackSpec:
    m = re.fullmatch(r"(apgd|pgd)(\d+)(?:x(\d+))?", name)
    if not m:
        raise ValueError(f"attack name must look like apgd200x2 or pgd20, got {name!r}")
    steps = int(m.group(2))
    ck = tuple(k for k in attacks.CONV_MARKS if k < steps) + (steps,)
    return attacks.AttackSpec(name if dtype == "bf16" else f"{name}_{dtype}", kind=m.group(1), steps=steps,
                              restarts=int(m.group(3) or 1), checkpoints=ck, dtype=dtype)  # fmt: skip


def parse_pairs(s: str) -> list[tuple[int, int]]:
    out = []
    for p in s.split(","):
        a, b = (int(v) for v in p.split("-"))
        if not a < b:
            raise ValueError(f"pair {p}: the early exit must be shallower than the full depth")
        out.append((a, b))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap, dataset="coco2000.pt")
    ap.add_argument("--model", default="b16")
    ap.add_argument("--pairs", default="1-4", help="early-full exit pairs, e.g. 1-4,2-4,3-4")
    ap.add_argument("--eps", default="4,8", help="1/255 units of the [0,1] pixel scale")
    ap.add_argument("--objectives", default="div_x0,stealth_x0_lam1,stealth_x0_lam10,wb_x0,e2e_clip")
    ap.add_argument("--eot-ts", default="0.3,0.5,0.7")
    ap.add_argument("--x0-attack", default="apgd200x2")
    ap.add_argument("--e2e-attack", default="apgd50")
    ap.add_argument("--e2e-bs", type=int, default=1, help="images per e2e attack (memory)")
    ap.add_argument("--attack-sde-steps", type=int, default=5, help="Euler steps inside the e2e attack (K)")
    ap.add_argument("--e2e-loss", choices=["clip", "mse"], default="clip")
    ap.add_argument("--attack-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--t0", type=float, default=0.5, help="SDEdit start time")
    ap.add_argument("--sde-steps", type=int, default=50, help="Euler steps of the evaluation edit")
    ap.add_argument("--cfg", type=float, default=6.0)
    ap.add_argument("--qual-only", action="store_true", help="run only the qual_ids inside the loaded slice (pilot)")
    ap.add_argument("--save-deltas", choices=["all", "qual", "none"], default="all")
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    if args.qual_only:
        keep = [i for i, s in enumerate(data["ids"]) if s in set(data["qual_ids"])]
        data = {**data, **{k: data[k][keep] if torch.is_tensor(data[k]) else [data[k][i] for i in keep]
                           for k in ("ids", "captions", "images", "embeds", "masks")}}  # fmt: skip
    name = common.model_name(args.model, args.tiny)
    m = models.load(name, dev)
    assert m.looped, "Exp 6 needs a looped model"
    pairs = parse_pairs(args.pairs)
    eps_list = common.parse_list(args.eps)
    objectives = [o for o in args.objectives.split(",") if o]
    for o in objectives:
        if not (X0_OBJECTIVES.fullmatch(o) or o == "e2e_clip"):
            raise ValueError(f"unknown objective {o!r}")
    e2e_loss = "mse" if args.tiny else args.e2e_loss
    ts = common.parse_list(args.eot_ts)
    x0_spec, e2e_spec = parse_spec(args.x0_attack, args.attack_dtype), parse_spec(args.e2e_attack, args.attack_dtype)
    metrics = attacks.Metrics(dev, perceptual=not args.tiny)
    t0, box = args.t0, (-1.0, 1.0)
    lg = RunLogger(EXPERIMENT, args, {
        "models": [name], "model_meta": m.meta, "gpu": common.gpu_name(dev), "torch": torch.__version__,
        "attacks": {"x0": x0_spec.to_dict(), "e2e": e2e_spec.to_dict()}, "objectives": objectives,
        "space": "x1", "box": list(box), "attack_dtype": args.attack_dtype, "eval_dtype": "bf16 autocast",
        "eot_ts": ts, "attack_sde_steps": args.attack_sde_steps, "eval_sde_steps": args.sde_steps, "cfg": args.cfg,
        "e2e_loss": e2e_loss, "pairs": [f"{a}-{b}" for a, b in pairs], "attack_knows_noise": True,
        "clip_model": attacks.Metrics.CLIP_ID, "lpips_net": "alex", **common.data_info(data, hash_file=not args.tiny)},
        root=args.out, key=KEY_V2)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged) | {name} pairs={args.pairs} eps={eps_list} "
          f"objectives={objectives} ids {len(data['ids'])}", flush=True)  # fmt: skip
    qual = set(data["qual_ids"])
    x1_all = common.to_model_range(data["images"])
    index_csv = lg.dir / "qualitative" / "index.csv"

    def sde(x, noise, text, mask, L):
        with common.autocast(dev):
            return attacks.sdedit(m, x, noise, text, mask, t0, args.sde_steps, args.cfg, L)

    for idx in common.batches(len(data["ids"]), args.bs):
        if common.out_of_time(margin_min=10):
            print("time limit reached: stopping cleanly", flush=True)
            break
        ids = [data["ids"][i] for i in idx]
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        caps = [data["captions"][i] for i in idx]
        text_feats = metrics.clip_text(caps) if metrics.perceptual else None
        roll: dict = {}

        def rollout(key, x, L):
            if (key, L) not in roll:
                roll[(key, L)] = sde(x, noise, text, mask, L)
            return roll[(key, L)]

        def x_t(d, t):
            return t * (x1 + d) + (1 - t) * common.NOISE_SCALE * noise

        clean_x0: dict = {}

        def clean_exits(t, b, a):
            """x0^a and x0^b at the unperturbed x_t (cached per t and depth pair)."""
            if (t, a, b) not in clean_x0:
                with torch.no_grad(), common.autocast(dev):
                    fin, inter = m.x0(x_t(0.0, t), text, mask, b, exits=(a,))
                clean_x0[(t, a, b)] = (inter[a].float(), fin.float())
            return clean_x0[(t, a, b)]

        def x0_loss(obj, a, b):
            lam = float(obj.split("lam")[1]) if obj.startswith("stealth") else None
            refs = {t: clean_exits(t, b, a) for t in ts} if obj != "div_x0" else None

            def loss_fn(d):
                tot = 0.0
                for t in ts:
                    with common.attack_autocast(dev, x0_spec.dtype):
                        if obj == "wb_x0":
                            xb, xa = m.x0(x_t(d, t), text, mask, b).float(), None
                        else:
                            fin, inter = m.x0(x_t(d, t), text, mask, b, exits=(a,))
                            xb, xa = fin.float(), inter[a].float()
                    if obj == "div_x0":
                        tot = tot + attacks.per_sample((xa - xb) ** 2)
                    elif obj == "wb_x0":
                        tot = tot + attacks.per_sample((xb - refs[t][1]) ** 2)
                    else:
                        tot = tot + attacks.per_sample((xa - refs[t][0]) ** 2) - lam * attacks.per_sample((xb - refs[t][1]) ** 2)
                return tot / len(ts)

            return loss_fn

        def e2e_attack(a, b, e, salt):
            """e2e_clip, --e2e-bs images at a time; returns a run_attack-like dict for the whole batch."""
            parts = []
            for lo in range(0, len(ids), args.e2e_bs):
                sl = slice(lo, lo + args.e2e_bs)
                xs, ns, tx, mk = x1[sl], noise[sl], text[sl], mask[sl]

                def loss_fn(d, xs=xs, ns=ns, tx=tx, mk=mk):
                    with common.attack_autocast(dev, e2e_spec.dtype):
                        ra = attacks.sdedit_grad(m, xs + d, ns, tx, mk, t0, args.attack_sde_steps, args.cfg, a)
                        rb = attacks.sdedit_grad(m, xs + d, ns, tx, mk, t0, args.attack_sde_steps, args.cfg, b)
                    if e2e_loss == "mse":
                        return (ra - rb).pow(2).flatten(1).mean(1)
                    return 1 - attacks.cos_sim(metrics.clip_embed_grad(ra), metrics.clip_embed_grad(rb))

                parts.append(attacks.run_attack(e2e_spec, loss_fn, xs, attacks.eps_model(e / 255), ids[sl], salt, box))
            out = {}
            for k in parts[0]:
                if k == "ckpt":
                    out[k] = {s: tuple(torch.cat([p[k][s][i] for p in parts]) for i in (0, 1)) for s in parts[0][k]}
                elif parts[0][k] is None or k == "trace":
                    out[k] = None
                else:
                    out[k] = torch.cat([p[k] for p in parts])
            out["trace"] = out["best_ps"].float().mean(0).tolist()  # batch mean, recomputed after the merge
            return out

        for e in eps_list:
            eps = attacks.eps_model(e / 255)
            r = common.fixed_uniform(ids, x1.shape[1:], salt=common.config_salt("rand", e)).sign().to(dev) * eps
            x_rand = (x1 + r).clamp(*box)
            wb_cache: dict = {}
            for obj in objectives:
                spec = e2e_spec if obj == "e2e_clip" else x0_spec
                for a, b in pairs:
                    key = dict(model_name=name, loops_src=a, loops_tgt=b, eps=e / 255, t=t0, tag=TAG, attack=spec.name,
                               objective=obj, space="x1", sde_steps=args.sde_steps, pair=f"{a}-{b}")  # fmt: skip
                    if all(lg.is_done(sample_id=s, **key) for s in ids):
                        continue
                    if dev.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(dev)
                    tic = time.time()
                    salt = common.config_salt(name, "wb" if obj == "wb_x0" else (a, b), t0, e, obj)
                    if obj == "wb_x0" and b in wb_cache:
                        res, t_att = wb_cache[b]
                    else:
                        if obj == "e2e_clip":
                            res = e2e_attack(a, b, e, salt)
                        else:
                            res = attacks.run_attack(spec, x0_loss(obj, a, b), x1, eps, ids, salt, box)
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                        t_att = time.time() - tic
                        if obj == "wb_x0":
                            wb_cache[b] = (res, t_att)
                    tic = time.time()
                    d = res["delta"].float()
                    x_adv = (x1 + d).clamp(*box)
                    akey = ("adv", e, obj, "wb" if obj == "wb_x0" else f"{a}-{b}")
                    ra_c, rb_c = rollout("clean", x1, a), rollout("clean", x1, b)
                    ra_a, rb_a = rollout(akey, x_adv, a), rollout(akey, x_adv, b)
                    ra_r, rb_r = rollout(("rand", e), x_rand, a), rollout(("rand", e), x_rand, b)
                    m_adv, m_cln, m_rnd = metrics.all(ra_a, rb_a), metrics.all(ra_c, rb_c), metrics.all(ra_r, rb_r)
                    sa, sb = metrics.all(ra_a, ra_c), metrics.all(rb_a, rb_c)
                    if text_feats is not None:
                        txt = {k: metrics.clip_text_sim(v, text_feats) for k, v in
                               {"clip_text_a": ra_a, "clip_text_b": rb_a, "clip_text_a_clean": ra_c, "clip_text_b_clean": rb_c}.items()}  # fmt: skip
                    else:
                        txt = {k: torch.full((len(ids),), float("nan")) for k in
                               ("clip_text_a", "clip_text_b", "clip_text_a_clean", "clip_text_b_clean")}  # fmt: skip
                    in_psnr = attacks.psnr(x1, x_adv).cpu()
                    t_eval = time.time() - tic
                    vram = common.peak_vram_gb(dev)
                    T = spec.steps
                    rows = []
                    for j, s in enumerate(ids):
                        linf = d[j].abs().max().item()
                        xa = x1[j] + d[j]
                        row = {"sample_id": s, **key, "step": T,
                               "loss_init": res["loss_init"][j], "loss_final": res["loss_final"][j],
                               "linf_norm": linf, "l2_norm": d[j].norm(), "linf_ok": linf <= eps + 1e-6,
                               "box_ok": bool(xa.min() >= -1 - 1e-6 and xa.max() <= 1 + 1e-6),
                               "input_psnr": in_psnr[j],
                               "lpips_ab": m_adv["lpips"][j], "psnr_ab": m_adv["psnr"][j], "clip_ab": m_adv["clip_sim"][j],
                               "lpips_ab_clean": m_cln["lpips"][j], "psnr_ab_clean": m_cln["psnr"][j],
                               "clip_ab_clean": m_cln["clip_sim"][j], "lpips_ab_rand": m_rnd["lpips"][j],
                               "psnr_ab_rand": m_rnd["psnr"][j], "clip_ab_rand": m_rnd["clip_sim"][j],
                               "lpips_a_self": sa["lpips"][j], "psnr_a_self": sa["psnr"][j], "clip_a_self": sa["clip_sim"][j],
                               "lpips_b_self": sb["lpips"][j], "psnr_b_self": sb["psnr"][j], "clip_b_self": sb["clip_sim"][j],
                               **{k: v[j] for k, v in txt.items()}, **attacks.convergence_fields(res, j, T),
                               "attack_dtype": spec.dtype, "attack_sde_steps": args.attack_sde_steps if obj == "e2e_clip" else None,
                               "attack_sec": t_att / len(ids), "eval_sec": t_eval / len(ids),
                               "elapsed_sec": (t_att + t_eval) / len(ids), "peak_vram_gb": vram}  # fmt: skip
                        rows.append(row)
                    lg.log(rows)
                    tag = common.delta_tag(name, f"{a}-{b}", t0, e, spec.name, obj, space="x1")
                    (lg.dir / "tensors" / "traces").mkdir(exist_ok=True)
                    np.savez_compressed(lg.dir / "tensors" / "traces" / f"{tag}__{ids[0]}.npz", sample_ids=np.array(ids),
                                        trace_ps=res["trace_ps"].cpu().numpy(), best_ps=res["best_ps"].cpu().numpy(),
                                        eta_ps=res["eta_ps"].cpu().numpy() if res["eta_ps"] is not None else np.zeros(0))  # fmt: skip
                    for j, s in enumerate(ids):
                        if args.save_deltas == "all" or (args.save_deltas == "qual" and s in qual):
                            common.save_delta(lg.dir, tag, s, d[j])
                        if s in qual:
                            dvis = (10 * d[j].abs() / 2).clamp(0, 1) * 2 - 1  # 10x |delta| in [0,1] pixel units
                            fname = f"{name}_{obj}_L{a}vsL{b}_eps{e:g}_{s}"
                            lg.save_grid(fname, [x1[j], x_adv[j], dvis, ra_c[j], rb_c[j], ra_a[j], rb_a[j]],
                                         ["x1", "x1+d", "10|d|", f"R{a}(clean)", f"R{b}(clean)", f"R{a}(adv)", f"R{b}(adv)"])  # fmt: skip
                            new = not index_csv.exists()
                            with open(index_csv, "a", newline="") as f:
                                w = csv.writer(f)
                                if new:
                                    w.writerow(["file", "sample_id", "objective", "pair", "eps", "lpips_ab", "lpips_ab_clean",
                                                "lpips_a_self", "lpips_b_self", "clip_ab"])  # fmt: skip
                                w.writerow([f"{fname}.png", s, obj, f"{a}-{b}", e] + [float(rows[j][k]) if rows[j][k] is not None
                                           else "" for k in ("lpips_ab", "lpips_ab_clean", "lpips_a_self", "lpips_b_self", "clip_ab")])  # fmt: skip
                    fmt = lambda v: f"{float(np.nanmean(v.numpy())):.3f}"  # noqa: E731
                    print(f"  {obj} L{a}vsL{b} eps={e:g} ids {ids[0]}..{ids[-1]}: loss {res['loss_init'].mean():.3g}->"
                          f"{res['loss_final'].mean():.3g} | lpips_ab clean {fmt(m_cln['lpips'])} adv {fmt(m_adv['lpips'])} "
                          f"rand {fmt(m_rnd['lpips'])} | self a {fmt(sa['lpips'])} b {fmt(sb['lpips'])} | psnr_ab "
                          f"{fmt(m_cln['psnr'])}->{fmt(m_adv['psnr'])} | {t_att:.1f}s+{t_eval:.1f}s {vram:.1f}GB", flush=True)  # fmt: skip
    print(f"done: {lg.finish(['model_name', 'objective', 'pair', 'eps', 'attack'])}")


if __name__ == "__main__":
    main()
