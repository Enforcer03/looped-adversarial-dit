import subprocess
import sys

import numpy as np
import pandas as pd
import torch

import common

BASE = ["--tiny", "--limit", "3", "--bs", "2", "--models", "b16,minit2i-b16", "--loops", "1,4", "--eps", "4,8",
        "--steps", "2", "--sde-steps", "3", "--device", "cpu"]


def _run(out, *extra):
    r = subprocess.run([sys.executable, str(common.ROOT / "exp2_sdedit.py"), *BASE, *extra, "--out", str(out)],
                       capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp2_eot_end_to_end_and_resume(tmp_path):
    _run(tmp_path)
    root = tmp_path / "exp2-sdedit-disruption"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    assert len(df) == (2 * 2 + 1 * 2) * 3  # looped: 2 L x 2 eps; stacked: 2 eps
    assert (df.tag == "exp2-eot").all() and (df.t == 0.5).all()
    assert (df.loss_final > df.loss_init).all() and (df.linf_norm <= 2 * df.eps + 1e-6).all()
    assert np.isfinite(df.psnr).all() and df.lpips.isna().all()  # perceptual nets off in --tiny
    assert (df.input_psnr > 20).all()
    grids = sorted(p.name for p in (run / "qualitative").glob("*.png"))
    assert len(grids) == 6 * 2 and "tiny_L4_eps8_1000.png" in grids  # 2 qual ids per config
    from PIL import Image

    assert Image.open(run / "qualitative" / "tiny_L4_eps8_1000.png").size == (4 * 32, 32)
    assert "18 rows already logged" in _run(tmp_path)


def _write_deltas(base, name, L, e, ids, value):
    d = base / "20990101_000000" / "tensors" / "deltas" / f"{name}_L{L}_eps{e}"
    d.mkdir(parents=True)
    for s in ids:
        torch.save(torch.full((3, 32, 32), value).half(), d / f"{s}.pt")


def test_exp2_exp1_source_zero_delta_reproduces_clean_edit(tmp_path):
    ids = common.fake_dataset(3)["ids"]
    ddir = tmp_path / "exp1"
    _write_deltas(ddir, "tiny", 4, 4, ids, 0.0)  # zero delta -> R(x1_adv) == R(x1) exactly
    _write_deltas(ddir, "tiny", 4, 8, ids[:2], 0.05)  # third sample missing -> its batch is skipped
    out = _run(tmp_path / "r", "--models", "b16", "--loops", "4", "--delta-source", "exp1", "--delta-dir", str(ddir))
    assert "missing exp1 deltas" in out
    df = pd.read_json(next((tmp_path / "r" / "exp2-sdedit-disruption").iterdir()) / "metrics.jsonl", lines=True)
    z = df[np.isclose(df.eps, 4 / 255)]
    assert len(z) == 3 and (z.psnr > 120).all() and (z.l2_norm == 0).all()  # identical edits (psnr at the mse floor)
    nz = df[np.isclose(df.eps, 8 / 255)]
    assert len(nz) == 2 and np.isfinite(nz.psnr).all() and (nz.linf_norm <= 0.05 + 1e-3).all()
    assert nz.loss_init.isna().all()
