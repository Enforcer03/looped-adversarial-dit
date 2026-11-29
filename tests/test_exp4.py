import subprocess
import sys

import numpy as np
import pandas as pd

import common

ARGS = ["--tiny", "--limit", "3", "--bs", "2", "--steps", "4", "--sde-steps", "2", "--device", "cpu"]


def _run(out, *extra):
    r = subprocess.run([sys.executable, str(common.ROOT / "exp4_elastic.py"), *ARGS, *extra, "--out", str(out)],
                       capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp4_end_to_end_and_resume(tmp_path):
    _run(tmp_path)
    root = tmp_path / "exp4-elastic-divergence"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    assert len(df) == 3 and (df.loops_src == 1).all() and (df.loops_tgt == 4).all()
    cols = ["div_vel_clean", "div_vel_adv", "psnr", "psnr_clean", "psnr_rand", "loss_init", "loss_final"]
    assert np.isfinite(df[cols].to_numpy(float)).all()
    assert (df.linf_norm <= 2 * df.eps + 1e-6).all()
    # the attack increases the L1-vs-L4 velocity gap; loss_final is that gap (summed) at the returned delta
    assert (df.div_vel_adv > df.div_vel_clean).all()
    assert np.allclose(df.div_vel_adv * 3 * 32 * 32, df.loss_final, rtol=1e-3)
    assert len(list((run / "qualitative").glob("*.png"))) == 2
    from PIL import Image

    assert Image.open(run / "qualitative" / "tiny_L1vsL4_eps4_1000.png").size == (6 * 32, 32)
    assert "3 rows already logged" in _run(tmp_path)


def test_exp4_custom_pair_without_control(tmp_path):
    _run(tmp_path, "--loops-a", "2", "--loops-b", "3", "--no-random-control")
    df = pd.read_json(next((tmp_path / "exp4-elastic-divergence").iterdir()) / "metrics.jsonl", lines=True)
    assert (df.loops_src == 2).all() and (df.loops_tgt == 3).all() and "psnr_rand" not in df
