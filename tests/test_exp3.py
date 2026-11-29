import subprocess
import sys

import numpy as np
import pandas as pd

import common

ARGS = ["--tiny", "--limit", "3", "--bs", "2", "--src-loops", "1,2", "--tgt-loops", "1,2,3,5", "--steps", "3",
        "--sde-steps", "2", "--device", "cpu"]


def _run(out, *extra):
    r = subprocess.run([sys.executable, str(common.ROOT / "exp3_transfer.py"), *ARGS, *extra, "--out", str(out)],
                       capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp3_matrix_end_to_end_and_resume(tmp_path):
    _run(tmp_path)
    root = tmp_path / "exp3-cross-loop-transfer"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    assert len(df) == 2 * 4 * 3 and not df.duplicated(["sample_id", "loops_src", "loops_tgt"]).any()
    assert (df.white_box == (df.loops_src == df.loops_tgt)).all()
    assert (df.extrapolated == (df.loops_tgt > 4)).all()
    assert np.isfinite(df[["vel_mse", "x0_mse", "vel_cos_sim", "psnr"]].to_numpy(float)).all()
    # one delta per (sample, L_src): identical attack stats across targets
    assert df.groupby(["sample_id", "loops_src"]).loss_final.nunique().eq(1).all()
    # diagonal = the PGD objective evaluated at the returned delta
    wb = df[df.white_box]
    assert np.allclose(wb.vel_mse * 3 * 32 * 32, wb.loss_final, rtol=1e-3)
    pv = pd.read_csv(run / "pivot_vel_mse.csv", index_col=0)
    assert pv.shape == (2, 4) and list(pv.columns) == ["1", "2", "3", "5"]
    assert not (run / "pivot_lpips.csv").exists()  # lpips is NaN without perceptual nets
    assert "# pivot: mean x0_mse" in (run / "summary.csv").read_text()
    assert "24 rows already logged" in _run(tmp_path)
    assert (sorted(root.iterdir())[1] / "metrics.jsonl").read_text() == ""


def test_exp3_without_sdedit(tmp_path):
    _run(tmp_path, "--sde-steps", "0")
    df = pd.read_json(next((tmp_path / "exp3-cross-loop-transfer").iterdir()) / "metrics.jsonl", lines=True)
    assert len(df) == 24 and df.psnr.isna().all()
