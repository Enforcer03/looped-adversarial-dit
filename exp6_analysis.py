"""Exp 6 tables from pulled results (local, no GPU). Writes into --out (default <root>/analysis/):

    python exp6_analysis.py --root results/exp6-elastic-strong

  analysis_elastic.csv  per (objective, attack, eps, pair): the pre-registered criteria, each with mean, median,
                        sem and the fraction of images meeting it:
                          (i)   delta_ab = lpips_ab - lpips_ab_clean            (criterion: > 0.1)
                          (ii)  clip_ab (adv)                                   (criterion: < 0.85)
                          (iii) stealth: lpips_a_self > 0.2 and lpips_b_self < 0.05 (joint fraction)
                        plus paired adv - random-control differences for lpips_ab, psnr_ab, clip_ab, and the means
                        of lpips_a_self / lpips_b_self / clip_text_a / clip_text_b / input_psnr.
  baseline.csv          the wb_x0 rows next to each elastic objective at the same (eps, pair): does the elastic
                        objective split the exits more (lpips_ab) at a lower visible cost (lpips_b_self)?
Rows are deduplicated on the exp6 row key across every run directory under --root. Tables only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from logger import KEY_V2


def stats(x: pd.Series, prefix: str) -> dict:
    x = x.astype(float).dropna()
    n = len(x)
    return {f"{prefix}_mean": x.mean(), f"{prefix}_median": x.median(),
            f"{prefix}_sem": x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan}  # fmt: skip


def frac(mask: pd.Series, valid: pd.Series) -> float:
    return float(mask[valid].mean()) if valid.any() else np.nan


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="results/exp6-elastic-strong")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    recs = [json.loads(line) for f in sorted(root.glob("*/metrics.jsonl"))
            for line in f.read_text().splitlines() if line.strip().endswith("}")]  # fmt: skip
    df = pd.DataFrame(recs)
    if not len(df):
        raise SystemExit(f"no rows under {root}")
    df = df.drop_duplicates(subset=[k for k in KEY_V2 if k in df], keep="last")
    df["eps_k"] = (df.eps * 255).round(3)
    df["delta_ab"] = df.lpips_ab - df.lpips_ab_clean

    rows = []
    for (obj, att, e, pair), g in df.groupby(["objective", "attack", "eps_k", "pair"]):
        r = {"objective": obj, "attack": att, "eps": e, "pair": pair, "n": len(g)}
        r.update(stats(g.delta_ab, "delta_ab"))
        r["frac_delta_ab_gt_0.1"] = frac(g.delta_ab > 0.1, g.delta_ab.notna())
        r.update(stats(g.clip_ab, "clip_ab"))
        r["frac_clip_ab_lt_0.85"] = frac(g.clip_ab < 0.85, g.clip_ab.notna())
        valid = g.lpips_a_self.notna() & g.lpips_b_self.notna()
        r["frac_stealth_joint"] = frac((g.lpips_a_self > 0.2) & (g.lpips_b_self < 0.05), valid)
        for m in ("lpips_ab", "psnr_ab", "clip_ab"):
            r.update(stats(g[m] - g[f"{m}_rand"], f"{m}_adv_minus_rand"))
        for m in ("lpips_a_self", "lpips_b_self", "clip_a_self", "clip_b_self", "clip_text_a", "clip_text_b",
                  "clip_text_a_clean", "clip_text_b_clean", "input_psnr", "psnr_ab", "psnr_ab_clean"):  # fmt: skip
            if m in g:
                r[f"{m}_mean"] = g[m].astype(float).mean()
        r["frac_converged"] = g.converged.astype(float).mean() if "converged" in g else np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "analysis_elastic.csv", index=False)

    keys = ["sample_id", "eps_k", "pair"]
    wb = df.loc[df.objective == "wb_x0", keys + ["lpips_ab", "lpips_b_self", "lpips_a_self"]]
    base = []
    for (obj, e, pair), g in df[df.objective != "wb_x0"].groupby(["objective", "eps_k", "pair"]):
        j = g.merge(wb, on=keys, how="inner", suffixes=("", "_wb"))
        if not len(j):
            continue
        r = {"objective": obj, "eps": e, "pair": pair, "n": len(j)}
        for m in ("lpips_ab", "lpips_b_self", "lpips_a_self"):
            r.update(stats(j[m] - j[f"{m}_wb"], f"{m}_minus_wb"))
            r[f"frac_{m}_gt_wb"] = float((j[m] > j[f"{m}_wb"]).mean())
        base.append(r)
    pd.DataFrame(base).to_csv(out / "baseline.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
