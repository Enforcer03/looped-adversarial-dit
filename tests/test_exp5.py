import subprocess
import sys

import numpy as np
import pandas as pd

import common

ARGS = ["--tiny", "--limit", "3", "--bs", "2", "--loops", "1,4", "--attacks", "apgd8x2,pgd4", "--checkpoints", "2,4",
        "--transfer-to", "1,4,6", "--device", "cpu"]  # fmt: skip


def _run(out, *extra, script="exp5_convergence.py"):
    r = subprocess.run([sys.executable, str(common.ROOT / script), *extra, "--out" if script.startswith("exp5_c") else "--root", str(out)],
                       capture_output=True, text=True, cwd=common.ROOT)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp5_end_to_end_resume_and_analysis(tmp_path):
    _run(tmp_path, *ARGS, "--diagnostics", "--spectral-iters", "3")
    root = tmp_path / "exp5-attack-convergence"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    wb, tr = df[df.objective == "vel"], df[df.objective == "transfer"]
    # per image and depth: apgd at steps {2, 4, 8}, pgd at {2, 4}; transfer to the two other depths per attack
    assert len(wb) == 3 * 2 * (3 + 2) and len(tr) == 3 * 2 * 2 * 2
    cols = ["x0_mse", "vel_mse", "trivial_mse", "vel_cos_sim", "loss", "rel_gain_last25"]
    assert np.isfinite(wb[cols].to_numpy(float)).all() and np.isfinite(tr.x0_mse).all()
    assert (wb.linf_ok == 1).all() and (wb.nan_flag == 0).all() and (wb.linf_norm <= 2 * wb.eps + 1e-6).all()
    # best-so-far: the loss never decreases with the checkpoint step
    for _, g in wb.groupby(["sample_id", "loops_src", "attack"]):
        assert (np.diff(g.sort_values("step").loss.to_numpy()) >= -1e-6).all()
    fin = wb[(wb.attack == "apgd8x2") & (wb.step == 8)]
    assert fin[["sn_img_loop1", "kappa_img_loop1", "rho_pass1", "gamma_rel_final", "loss_last"]].notna().all().all()
    assert fin[fin.loops_src == 4][["sn_joint_loop4", "rho_pass4"]].notna().all().all()
    assert (tr[tr.loops_src == 1].loops_tgt.isin([4, 6])).all()
    assert len(list((run / "tensors" / "deltas").glob("*/*.pt"))) == 3 * 2 * 2
    assert len(list((run / "tensors" / "traces").glob("*.npz"))) == 2 * 2 * 2  # 2 batches x 2 depths x 2 attacks
    assert "54 rows already logged" in _run(tmp_path, *ARGS)
    # analysis tables
    _run(root, script="exp5_analysis.py")
    a = pd.read_csv(root / "analysis" / "analysis_convergence.csv")
    assert set(a.contrast) == {"tiny L4 - tiny L1"} and (a.n == 3).all()
    t = pd.read_csv(root / "analysis" / "transfer.csv")
    assert len(t) == 2 * 2 * 2 and t[t.loops_tgt != 6].ratio_median.notna().all()  # no white-box L6 here
    assert (root / "analysis" / "rankings.txt").read_text().count("step") == 5


def test_exp5_stacked_model_ignores_loops(tmp_path):
    _run(tmp_path, "--tiny", "--limit", "2", "--model", "minit2i-b16", "--attacks", "apgd3", "--checkpoints", "",
         "--transfer-to", "1,4", "--device", "cpu", "--no-save-delta")  # fmt: skip
    df = pd.read_json(next((tmp_path / "exp5-attack-convergence").iterdir()) / "metrics.jsonl", lines=True)
    assert len(df) == 2 and df.loops_src.isna().all() and (df.objective == "vel").all() and (df.step == 3).all()
