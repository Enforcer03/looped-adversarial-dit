import subprocess
import sys

import numpy as np
import pandas as pd

import common

ARGS = ["--tiny", "--limit", "3", "--bs", "2", "--models", "b16,minit2i-b16", "--loops", "1,3",
        "--ts", "0.5,0.8", "--eps", "4,8", "--steps", "3", "--spectral-iters", "6", "--device", "cpu"]


def _run(out):
    r = subprocess.run([sys.executable, str(common.ROOT / "exp1_velocity_amp.py"), *ARGS, "--out", str(out)],
                       capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp1_end_to_end_and_resume(tmp_path):
    _run(tmp_path)
    root = tmp_path / "exp1-velocity-amp"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    # looped: 2 loops x 2 t x 2 eps; stacked: 1 x 2 x 2 -> 12 configs x 3 samples
    assert len(df) == 36 and df.duplicated(["sample_id", "model_name", "loops_src", "t", "eps"]).sum() == 0
    num = ["loss_init", "loss_final", "vel_mse", "vel_cos_sim", "gamma_max", "gamma_final", "spectral_norm_est", "l2_norm"]
    assert np.isfinite(df[num].to_numpy(float)).all()
    assert (df.loss_final > df.loss_init).all()
    assert (df.linf_norm <= 2 * df.eps + 1e-6).all()
    # vel_mse is the per-pixel mean of the PGD objective at the returned delta
    assert np.allclose(df.vel_mse * 3 * 32 * 32, df.loss_final, rtol=1e-3)
    # x0_mse isolates the network: delta = (1-t) dv + d reproduces the clean-x0 change
    assert (df.x0_mse > 0).all() and (df.trivial_mse > 0).all()
    st = df[df.model_name == "tiny-stacked"]
    assert st.loops_src.isna().all() and st.depth.eq(6).all() and st.sn_loop1.notna().all() and st.sn_loop3.isna().all()
    lp = df[(df.model_name == "tiny") & (df.loops_src == 3)]
    assert lp.depth.eq(10).all() and lp[["sn_loop1", "sn_loop2", "sn_loop3"]].notna().all().all()
    # spectral norm does not depend on eps (computed once per sample, L, t)
    g = df[df.model_name == "tiny"].groupby(["sample_id", "loops_src", "t"]).spectral_norm_est.nunique()
    assert g.eq(1).all()
    # power iteration only climbs: the 5-iteration value is a lower bound of the final one
    assert (df.spectral_norm_est5 <= df.spectral_norm_est * (1 + 1e-5)).all()
    assert np.isfinite(df.spectral_rel_change).all() and (df.spectral_rel_change >= -1e-5).all()
    # tensors
    z = np.load(run / "tensors" / "gamma.npz")
    assert z["tiny_L3_t0.5_eps4/gamma"].shape == (3, 10) and z["tiny-stacked_Lna_t0.8_eps8/gamma"].shape == (3, 6)
    assert z["tiny_L3_t0.5_eps4/spectral"].shape == (3, 3)
    deltas = sorted((run / "tensors" / "deltas").iterdir())
    assert [d.name for d in deltas] == ["tiny-stacked_Lna_eps4", "tiny_L1_eps4", "tiny_L3_eps4"]
    assert len(list(deltas[0].glob("*.pt"))) == 3
    summ = pd.read_csv(run / "summary.csv")
    assert len(summ) == 12 and "vel_mse_mean" in summ
    # restart: everything is skipped, the new run logs nothing, summary still covers all rows
    out = _run(tmp_path)
    assert "36 rows already logged" in out
    runs = sorted(root.iterdir())
    assert len(runs) == 2 and (runs[1] / "metrics.jsonl").read_text() == ""
    assert len(pd.read_csv(runs[1] / "summary.csv")) == 12


def test_exp1_is_deterministic(tmp_path):
    _run(tmp_path / "a")
    _run(tmp_path / "b")
    a, b = [pd.read_json(next((tmp_path / k / "exp1-velocity-amp").iterdir()) / "metrics.jsonl", lines=True)
            for k in ("a", "b")]
    cols = ["vel_mse", "gamma_max", "spectral_norm_est"]
    assert np.allclose(a[cols].to_numpy(float), b[cols].to_numpy(float))
