"""Exp 5: converged white-box attack on the velocity, one (t, eps), many images.

    python exp5_convergence.py --model b16 --loops 1,4 --ids 0:250                 # one shard
    python exp5_convergence.py --model b16 --loops 4 --attacks apgd300x2,pgd20 --ids 0:32   # calibration
    python exp5_convergence.py --model b32 --loops 1,4 --ids 0:8                   # GPU smoke test
    python exp5_convergence.py --tiny --limit 2                                    # CPU test

Objective exactly as exp1: x_t = t x1 + (1-t) 2n (fixed n), maximise ||v(x_t + d) - v(x_t)||^2 over
||d||_inf <= 2 eps (model units), d in x_t space, no box; restart 0 starts where exp1 did
(salt config_salt(model, L, t, eps)). --attacks lists specs by name: apgd<T>[x<R>] or pgd<T>[x<R>]
(pgd = exp1's sign steps of eps/10). For each attack and each checkpoint step k (best-so-far delta at k):
  loss, vel_mse, vel_cos_sim, x0_mse, trivial_mse            (x0_mse is the comparison metric)
  loss_last (final step row only): loss at the last iterate, which is what exp1 logged as loss_final
  loss_at_{k}, rel_gain_last25, converged, n_halvings, best_restart, nan_flag, linf_ok
At the final step only (forward-only, same delta):
  hnorm_{stage}, gamma_{stage}, gamma_rel_{stage}            stage = pre, core1..coreL, final
  rho_pass{r}                                                 gamma_rel(core r) / gamma_rel(core r-1)
  transfer rows (objective='transfer', loops_tgt=Lt) for --transfer-to: the same delta at depth Lt,
  with that depth's velocity split and rho_pass (an L1 delta at Lt=6 is the erasure test)
  --diagnostics: sn_joint_loop{r}, sn_img_loop{r}, kappa_img_loop{r} at the clean state (fp32)
Tensors: traces/<tag>__<first id>.npz (per-sample trace_ps, best_ps, eta_ps), profiles/<tag>__<first id>.npz
([B, depth] hnorm, gamma, gamma_rel), deltas/<delta_tag>/<id>.pt (final-step delta, fp16).
"""

from __future__ import annotations

import argparse
import re
import time

import numpy as np
import torch

import attacks
import common
import evals
import models
from logger import KEY_V2, RunLogger

EXPERIMENT = "exp5-attack-convergence"
TAG = "exp5"


def parse_attack(name: str, checkpoints: list[int], dtype: str) -> attacks.AttackSpec:
    m = re.fullmatch(r"(apgd|pgd)(\d+)(?:x(\d+))?", name)
    if not m:
        raise ValueError(f"attack name must look like apgd200x2 or pgd20, got {name!r}")
    kind, steps, restarts = m.group(1), int(m.group(2)), int(m.group(3) or 1)
    ck = tuple(sorted({k for k in checkpoints if k <= steps} | {steps}))
    full = name if dtype == "bf16" else f"{name}_{dtype}"
    return attacks.AttackSpec(full, kind=kind, steps=steps, restarts=restarts, checkpoints=ck, dtype=dtype)


def stage_cols(prefix: str, prof: torch.Tensor, idx: dict, j: int) -> dict:
    return {f"{prefix}_{s}": prof[j, i] for s, i in idx.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_args(ap, dataset="coco2000.pt")
    ap.add_argument("--model", default="b16")
    ap.add_argument("--loops", default="1,4", help="loop depths to attack (looped models; stacked ignores it)")
    ap.add_argument("--t", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=4.0, help="1/255 units of the [0,1] pixel scale")
    ap.add_argument("--attacks", default="apgd100", help="comma-separated specs, e.g. apgd300x2,pgd20")
    ap.add_argument("--checkpoints", default="10,20,50,100,200,300")
    ap.add_argument("--attack-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--weights", choices=list(models.WEIGHT_DTYPES), default="fp32", help="master weight dtype")
    ap.add_argument("--transfer-to", default="", help="extra target depths for the final delta, e.g. 1,4,6")
    ap.add_argument("--diagnostics", action="store_true", help="per-pass spectral norms (fp32, expensive)")
    ap.add_argument("--spectral-iters", type=int, default=20)
    ap.add_argument("--no-save-delta", action="store_true")
    args = ap.parse_args()
    common.seed_all()
    dev = common.get_device(args.device)
    data = common.get_data(args)
    name = common.model_name(args.model, args.tiny)
    t, e = args.t, args.eps
    eps = attacks.eps_model(e / 255)
    specs = [parse_attack(a, common.parse_list(args.checkpoints, int), args.attack_dtype)
             for a in args.attacks.split(",") if a]  # fmt: skip
    m = models.load(name, dev, dtype=models.WEIGHT_DTYPES[args.weights])
    loops = common.parse_list(args.loops, int) if m.looped else [None]
    tgt_extra = common.parse_list(args.transfer_to, int) if m.looped else []
    lg = RunLogger(EXPERIMENT, args, {"models": [name], "model_meta": m.meta, "gpu": common.gpu_name(dev),
                                      "torch": torch.__version__, "attacks": [s.to_dict() for s in specs],
                                      "objective": "vel: ||v(x_t+d) - v(x_t)||^2", "space": "xt", "box": None,
                                      "attack_dtype": args.attack_dtype, "eval_dtype": "bf16 autocast",
                                      "weights": args.weights, "eps_units": "1/255 of [0,1]; radius 2*eps",
                                      "checkpoint_semantics": "best-so-far after k steps per restart, max over restarts",
                                      **common.data_info(data, hash_file=not args.tiny)},
                   root=args.out, key=KEY_V2)  # fmt: skip
    print(f"run dir {lg.dir} ({len(lg.done)} rows already logged) | {name} L={loops} t={t} eps={e:g}/255 "
          f"attacks={[s.name for s in specs]} ids {data['ids'][:1]}..{data['ids'][-1:]} ({len(data['ids'])})", flush=True)  # fmt: skip
    x1_all = common.to_model_range(data["images"])

    for idx in common.batches(len(data["ids"]), args.bs):
        if common.out_of_time(margin_min=5):
            print("time limit reached: stopping cleanly", flush=True)
            break
        ids = [data["ids"][i] for i in idx]
        x1 = x1_all[idx].to(dev)
        text, mask = data["embeds"][idx].float().to(dev), data["masks"][idx].to(dev)
        noise = common.fixed_noise(ids, x1.shape[1:]).to(dev)
        x_t = t * x1 + (1 - t) * common.NOISE_SCALE * noise
        v_cache: dict = {}

        def v_clean(L):
            if L not in v_cache:
                with torch.no_grad(), common.autocast(dev):
                    v_cache[L] = m.predict_velocity(x_t, t, text, mask, L).float()
            return v_cache[L]

        h_cache: dict = {}

        def h_clean(L):
            if L not in h_cache:
                h_cache[L] = evals.hidden(m, x_t, text, mask, L, dev)
            return h_cache[L]

        for L in loops:
            for spec in specs:
                T = spec.steps
                key = dict(model_name=name, loops_src=L, loops_tgt=L, eps=e / 255, t=t, tag=TAG, attack=spec.name,
                           objective="vel", space="xt", step=T)  # fmt: skip
                if all(lg.is_done(sample_id=s, **key) for s in ids):
                    continue
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(dev)
                t0 = time.time()
                vc = v_clean(L)

                def loss_fn(d):
                    with common.attack_autocast(dev, spec.dtype):
                        v = m.predict_velocity(x_t + d, t, text, mask, L)
                    return attacks.per_sample((v.float() - vc) ** 2)

                res = attacks.run_attack(spec, loss_fn, x_t, eps, ids, common.config_salt(name, L, t, e))
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t_att = time.time() - t0
                t0 = time.time()
                conv = [attacks.convergence_fields(res, j, T) for j in range(len(ids))]
                rows = []
                for k in sorted(res["ckpt"]):
                    lk, dk = res["ckpt"][k]
                    d = dk.float().to(dev)
                    vs = evals.velocity_readout(m, x_t, t, text, mask, L, d, vc, dev)
                    for j, s in enumerate(ids):
                        linf = d[j].abs().max().item()
                        rows.append({"sample_id": s, **key, "step": k, "depth": m.depth(L), "loss": lk[j],
                                     "loss_init": res["loss_init"][j], "loss_final": res["loss_final"][j],
                                     "linf_norm": linf, "linf_ok": linf <= eps + 1e-6, "l2_norm": d[j].norm(),
                                     **{c: vs[c][j] for c in vs}, **conv[j], "attack_dtype": spec.dtype,
                                     "weights": args.weights})  # fmt: skip
                # final-step, forward-only readouts on the returned (best) delta
                d = res["delta"].float()
                final = [r for r in rows if r["step"] == T]
                sidx = evals.stage_index(m, L)
                prof = evals.gain_profiles(h_clean(L), evals.hidden(m, x_t + d, text, mask, L, dev), d, x_t)
                rho = evals.pass_ratios(prof["gamma_rel"], m, L)
                for j, r in enumerate(final):
                    r["loss_last"] = res["trace_ps"][j, T]  # last iterate (exp1's loss_final), not the best
                    for p in ("hnorm", "gamma", "gamma_rel"):
                        r.update(stage_cols(p, prof[p], sidx, j))
                    r.update({f"rho_pass{q + 1}": rho[j, q] for q in range(rho.shape[1])})
                if args.diagnostics:
                    sp = evals.spectral_per_pass(m, x_t, text, mask, L, args.spectral_iters, sample_ids=ids)
                    for j, r in enumerate(final):
                        for c, arr in sp.items():
                            r.update({f"{c}_loop{q + 1}": arr[j, q] for q in range(arr.shape[1])})
                for Lt in [x for x in tgt_extra if x != L]:
                    vs = evals.velocity_readout(m, x_t, t, text, mask, Lt, d, v_clean(Lt), dev)
                    pt = evals.gain_profiles(h_clean(Lt), evals.hidden(m, x_t + d, text, mask, Lt, dev), d, x_t)
                    rt = evals.pass_ratios(pt["gamma_rel"], m, Lt)
                    st = evals.stage_index(m, Lt)
                    for j, s in enumerate(ids):
                        row = {"sample_id": s, **key, "loops_tgt": Lt, "objective": "transfer", "depth": m.depth(Lt),
                               **{c: vs[c][j] for c in vs}, **stage_cols("gamma_rel", pt["gamma_rel"], st, j),
                               **{f"rho_pass{q + 1}": rt[j, q] for q in range(rt.shape[1])},
                               "linf_norm": final[j]["linf_norm"], "l2_norm": final[j]["l2_norm"]}  # fmt: skip
                        rows.append(row)
                t_eval = time.time() - t0
                vram = common.peak_vram_gb(dev)
                for r in rows:
                    r.update(attack_sec=t_att / len(ids), eval_sec=t_eval / len(ids), peak_vram_gb=vram,
                             elapsed_sec=(t_att + t_eval) / len(ids))  # fmt: skip
                lg.log(rows)
                tag = common.delta_tag(name, L, t, e, spec.name, step=T)
                tdir = lg.dir / "tensors"
                (tdir / "traces").mkdir(exist_ok=True)
                (tdir / "profiles").mkdir(exist_ok=True)
                np.savez_compressed(tdir / "traces" / f"{tag}__{ids[0]}.npz", sample_ids=np.array(ids),
                                    trace_ps=res["trace_ps"].cpu().numpy(), best_ps=res["best_ps"].cpu().numpy(),
                                    eta_ps=res["eta_ps"].cpu().numpy() if res["eta_ps"] is not None else np.zeros(0))  # fmt: skip
                np.savez_compressed(tdir / "profiles" / f"{tag}__{ids[0]}.npz", sample_ids=np.array(ids),
                                    **{p: prof[p].numpy() for p in prof})  # fmt: skip
                if not args.no_save_delta:
                    for j, s in enumerate(ids):
                        common.save_delta(lg.dir, tag, s, d[j])
                bp = res["best_ps"].float().mean(0)
                marks = " ".join(f"{k}:{bp[k]:.4g}" for k in sorted(res["ckpt"]) if k)
                fr = sum(c["converged"] for c in conv) / len(conv)
                x0 = np.mean([float(r["x0_mse"]) for r in final])
                print(f"  {name} L={L} {spec.name} ids {ids[0]}..{ids[-1]}: loss {marks} | conv {fr:.2f} | "
                      f"x0_mse {x0:.4g} | {t_att:.1f}s+{t_eval:.1f}s {vram:.1f}GB", flush=True)  # fmt: skip
    out = lg.finish(["model_name", "loops_src", "loops_tgt", "attack", "objective", "step"])
    print(f"done: {out}")


if __name__ == "__main__":
    main()
