"""Run directory, flat JSONL metrics (flushed per batch), resume keys, summary CSV, tensors, PNG grids.

results/<experiment>/<YYYYMMDD_HHMMSS>_<6 hex>/{config.json, metrics.jsonl, summary.csv, tensors/, qualitative/}
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch

import common

# Columns every metrics row carries (None/NaN when an experiment does not produce them).
SCHEMA = ["sample_id", "model_name", "loops_src", "loops_tgt", "eps", "t", "seed",
          "loss_init", "loss_final", "linf_norm", "l2_norm", "vel_mse", "vel_cos_sim",
          "gamma_max", "gamma_final", "spectral_norm_est", "lpips", "psnr", "clip_sim",
          "elapsed_sec", "peak_vram_gb"]  # fmt: skip
KEY = ("sample_id", "model_name", "loops_src", "loops_tgt", "eps", "t", "tag")  # exp1-4 (the default)
# Key for new experiments: also separates attacks, objectives, perturbation spaces, attack steps, restarts,
# SDEdit step counts and loop pairs. Missing fields read as None, so a row only needs the ones it uses.
KEY_V2 = KEY + ("attack", "objective", "space", "step", "restart", "sde_steps", "pair")


def _scalar(v):
    if isinstance(v, torch.Tensor):
        v = v.item()
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None  # strict JSON; pandas reads null as NaN
    return v


def row_key(row: dict, key: tuple = KEY) -> tuple:
    """Identity of a logged measurement; floats are rounded so 4/255 matches across runs."""
    return tuple(round(row[k], 8) if isinstance(row.get(k), float) else row.get(k) for k in key)


class RunLogger:
    """key: the fields that identify a row for resume/dedupe. Default KEY keeps exp1-4 behaviour; new
    experiments pass KEY_V2 (or their own tuple). It is recorded in config.json."""

    def __init__(self, experiment: str, args, extra: dict | None = None, root: Path | None = None,
                 key: tuple | None = None):  # fmt: skip
        self.key = tuple(key or KEY)
        self.root = Path(root or common.RESULTS_DIR) / experiment
        # Random suffix: parallel containers on a shared volume cannot see each other's uncommitted dirs, so an
        # exists() check cannot prevent two jobs started in the same second from writing (and, on commit,
        # overwriting each other's files in) one directory.
        self.dir = self.root / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        while self.dir.exists():
            self.dir = self.root / f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        (self.dir / "tensors").mkdir(parents=True)
        (self.dir / "qualitative").mkdir()
        self.done = self._scan_done()
        cfg = {"experiment": experiment, "args": vars(args) if not isinstance(args, dict) else args,
               "seed": common.SEED, **common.git_info(), **(extra or {}),
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "resumed_keys": len(self.done),
               "row_key": list(self.key)}  # fmt: skip
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=1, default=str))
        self._f = open(self.dir / "metrics.jsonl", "a")
        self.t0 = time.time()

    def _scan_done(self) -> set:
        done = set()
        for f in self.root.glob("*/metrics.jsonl"):
            if f.parent == self.dir:
                continue
            for line in f.read_text().splitlines():
                try:
                    done.add(row_key(json.loads(line), self.key))
                except json.JSONDecodeError:  # half-written last line of a killed run
                    pass
        return done

    def is_done(self, **key) -> bool:
        return row_key(key, self.key) in self.done

    def log(self, rows: list[dict]) -> None:
        """Append rows (one flat dict each), then flush + fsync so a killed run loses nothing logged."""
        for r in rows:
            full = {k: None for k in SCHEMA} | {"seed": common.SEED, "tag": None} | r
            full = {k: _scalar(v) for k, v in full.items()}
            self._f.write(json.dumps(full) + "\n")
            self.done.add(row_key(full, self.key))
        self._f.flush()
        os.fsync(self._f.fileno())

    def rows(self, all_runs: bool = True):
        """All rows for this experiment (every run dir, so resumed sweeps summarize as one)."""
        import pandas as pd

        files = sorted(self.root.glob("*/metrics.jsonl")) if all_runs else [self.dir / "metrics.jsonl"]
        recs = [json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip().endswith("}")]
        df = pd.DataFrame(recs)
        return df.drop_duplicates(subset=[k for k in self.key if k in df], keep="last") if len(df) else df

    def finish(self, groupby: list[str], pivot: dict | list[dict] | None = None) -> Path:
        """summary.csv = mean/std/count of numeric columns per group; pivots appended below (and as pivot_<v>.csv)."""
        self._f.close()
        df = self.rows()
        out = self.dir / "summary.csv"
        if not len(df):
            out.write_text("")
            return out
        num = [c for c in df.columns if c not in groupby and c not in ("sample_id", "seed")
               and df[c].dtype.kind in "fi" and df[c].notna().any()]  # fmt: skip
        g = df.groupby([c for c in groupby], dropna=False)[num].agg(["mean", "std", "count"])
        g.columns = [f"{a}_{b}" for a, b in g.columns]
        g.reset_index().to_csv(out, index=False)
        for pv in [pivot] if isinstance(pivot, dict) else (pivot or []):
            if pv["values"] not in df or df[pv["values"]].isna().all():
                continue
            p = df.pivot_table(index=pv["index"], columns=pv["columns"], values=pv["values"], aggfunc="mean")
            p.to_csv(self.dir / f"pivot_{pv['values']}.csv")
            with open(out, "a") as f:
                f.write(f"\n# pivot: mean {pv['values']} ({pv['index']} x {pv['columns']})\n")
                p.to_csv(f)
        return out

    # -- artifacts --------------------------------------------------------------
    def save_npz(self, name: str, **arrays) -> Path:
        p = self.dir / "tensors" / f"{name}.npz"
        np.savez_compressed(p, **{k: np.asarray(v) for k, v in arrays.items()})
        return p

    def save_grid(self, name: str, panels: list[torch.Tensor], labels: list[str] | None = None) -> Path:
        """Side-by-side PNG of [3,H,W] images in [-1,1] (labels go in the file name order, see config)."""
        from PIL import Image

        row = torch.cat([common.to_uint8(p.cpu()) for p in panels], dim=-1)
        p = self.dir / "qualitative" / f"{name}.png"
        Image.fromarray(row.permute(1, 2, 0).numpy()).save(p)
        if labels:
            (self.dir / "qualitative" / "PANELS.txt").write_text(" | ".join(labels) + "\n")
        return p
