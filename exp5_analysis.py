"""Exp 5 tables from pulled results (local, no GPU). Writes into --out (default <root>/analysis/):

    python exp5_analysis.py --root results/exp5-attack-convergence --exp1 results/exp1

  convergence.csv           per (model, L, attack, step): n, mean/median x0_mse, mean loss, frac converged,
                            mean rel_gain_last25, mean n_halvings
  analysis_convergence.csv  per (attack, step, contrast): paired x0_mse difference A - B on the same ids:
                            mean, sem, median, fraction A > B, n. Contrasts: L4-L1, L6-L1, L4-Mini, L1-Mini, L6-Mini
  transfer.csv              per (attack, Ls, Lt): mean x0_mse, median and mean ratio to the same image's
                            white-box value at Lt, fraction weaker than white-box, n
  rankings.txt              model/depth ordering by mean x0_mse at each step, per attack
  exp1_check.csv            pgd20 loss_last vs exp1 loss_final on shared ids (relative difference, > 2% flag)
Rows are deduplicated on the exp5 row key across every run directory under --root. Tables only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logger import KEY_V2

CONTRASTS = [("tiny L4", "tiny L1"), ("b16 L4", "b16 L1"), ("b16 L6", "b16 L1"), ("b16 L4", "MiniT2I"), ("b16 L1", "MiniT2I"),
             ("b16 L6", "MiniT2I")]  # fmt: skip


def load_rows(root: Path) -> pd.DataFrame:
    recs = [json.loads(line) for f in sorted(root.glob("*/metrics.jsonl"))
            for line in f.read_text().splitlines() if line.strip().endswith("}")]  # fmt: skip
    df = pd.DataFrame(recs)
    if not len(df):
        raise SystemExit(f"no rows under {root}")
    df = df.drop_duplicates(subset=[k for k in KEY_V2 if k in df], keep="last")
    df["arm"] = np.where(df.model_name.str.startswith("minit2i"), "MiniT2I",
                         df.model_name + " L" + df.loops_src.astype("Int64").astype(str))  # fmt: skip
    return df


def paired(a: pd.Series, b: pd.Series) -> dict:
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    d = j.a - j.b
    n = len(d)
    return {"n": n, "mean": d.mean(), "sem": d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "median": d.median(), "frac_a_gt_b": (d > 0).mean() if n else np.nan}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/exp5-attack-convergence")
    ap.add_argument("--exp1", default="results/exp1", help="folder holding exp1 run dirs (full/, one-config/)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    df = load_rows(root)
    wb = df[df.objective == "vel"]
    tr = df[df.objective == "transfer"]

    g = wb.groupby(["arm", "attack", "step"])
    conv = g.agg(n=("x0_mse", "size"), x0_mse_mean=("x0_mse", "mean"), x0_mse_median=("x0_mse", "median"),
                 loss_mean=("loss", "mean"), frac_converged=("converged", "mean"),
                 rel_gain_last25=("rel_gain_last25", "mean"), n_halvings=("n_halvings", "mean")).reset_index()  # fmt: skip
    conv.to_csv(out / "convergence.csv", index=False)

    rows = []
    for (att, step), grp in wb.groupby(["attack", "step"]):
        by = {arm: s.set_index("sample_id").x0_mse for arm, s in grp.groupby("arm")}
        for A, B in CONTRASTS:
            if A in by and B in by:
                rows.append({"attack": att, "step": step, "contrast": f"{A} - {B}", **paired(by[A], by[B])})
    pd.DataFrame(rows).to_csv(out / "analysis_convergence.csv", index=False)

    lines = []
    for att, grp in wb.groupby("attack"):
        for step, gs in grp.groupby("step"):
            means = gs.groupby("arm").x0_mse.agg(["mean", "size"]).sort_values("mean", ascending=False)
            lines.append(f"{att} step {step}: " + " > ".join(f"{k} ({v['mean']:.5g}, n={int(v['size'])})"
                                                           for k, v in means.iterrows()))  # fmt: skip
    (out / "rankings.txt").write_text("\n".join(lines) + "\n")

    if len(tr):
        last = wb.loc[wb.groupby(["arm", "attack"]).step.transform("max") == wb.step]
        own = last.set_index(["sample_id", "model_name", "loops_tgt", "attack"]).x0_mse
        t = tr.copy()
        t["wb"] = own.reindex(pd.MultiIndex.from_frame(t[["sample_id", "model_name", "loops_tgt", "attack"]])).to_numpy()
        t["ratio"] = t.x0_mse / t.wb
        tt = t.groupby(["attack", "loops_src", "loops_tgt"]).agg(
            n=("x0_mse", "size"), x0_mse_mean=("x0_mse", "mean"), ratio_median=("ratio", "median"),
            ratio_mean=("ratio", "mean"), frac_weaker=("ratio", lambda r: (r < 1).mean())).reset_index()  # fmt: skip
        tt.to_csv(out / "transfer.csv", index=False)

    e1 = Path(a.exp1)
    pg = wb[wb.attack.str.fullmatch(r"pgd20") & (wb.step == 20)]
    if len(pg) and e1.exists():
        old = pd.DataFrame([json.loads(line) for f in sorted(e1.glob("*/metrics.jsonl"))
                            for line in f.read_text().splitlines() if line.strip()])  # fmt: skip
        old = old[(old.t == 0.5) & np.isclose(old.eps, pg.eps.iloc[0])]
        key = ["sample_id", "model_name", "loops_src"]
        old["loops_src"] = old.loops_src.astype("Int64")
        p = pg.assign(loops_src=pg.loops_src.astype("Int64"))
        j = p[key + ["loss_last"]].merge(old[key + ["loss_final"]].rename(columns={"loss_final": "exp1_loss_final"}), on=key)
        j["rel_diff"] = (j.loss_last - j.exp1_loss_final) / j.exp1_loss_final
        j["mismatch_gt_2pct"] = j.rel_diff.abs() > 0.02
        j.to_csv(out / "exp1_check.csv", index=False)
        print(f"exp1 check: {len(j)} pairs, median |rel diff| {j.rel_diff.abs().median():.4f}, "
              f"{int(j.mismatch_gt_2pct.sum())} above 2%")  # fmt: skip
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
