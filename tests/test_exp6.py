import subprocess
import sys

import numpy as np
import pandas as pd

import common

ARGS = ["--tiny", "--limit", "3", "--bs", "2", "--pairs", "1-4,2-4", "--eps", "4", "--x0-attack", "apgd6x2",
        "--e2e-attack", "apgd3", "--attack-sde-steps", "2", "--sde-steps", "2", "--device", "cpu"]  # fmt: skip
OBJ = {"div_x0", "stealth_x0_lam1", "stealth_x0_lam10", "wb_x0", "e2e_clip"}


def _run(script, *args):
    r = subprocess.run([sys.executable, str(common.ROOT / script), *args], capture_output=True, text=True, cwd=common.ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_exp6_end_to_end_resume_and_analysis(tmp_path):
    _run("exp6_elastic.py", *ARGS, "--out", str(tmp_path))
    root = tmp_path / "exp6-elastic-strong"
    (run,) = list(root.iterdir())
    df = pd.read_json(run / "metrics.jsonl", lines=True)
    assert set(df.objective) == OBJ and set(df.pair) == {"1-4", "2-4"} and len(df) == 3 * len(OBJ) * 2
    assert (df.space == "x1").all() and (df.sde_steps == 2).all() and (df.loops_tgt == 4).all()
    assert (df.linf_ok == 1).all() and (df.box_ok == 1).all() and (df.nan_flag == 0).all()
    cols = ["psnr_ab", "psnr_ab_clean", "psnr_ab_rand", "psnr_a_self", "psnr_b_self", "input_psnr", "loss_final"]
    assert np.isfinite(df[cols].to_numpy(float)).all()
    # the random control is the same image edit for every objective; the clean gap is the same for every row
    g = df.groupby(["sample_id", "pair"])
    assert (g.psnr_ab_clean.nunique() == 1).all() and (g.psnr_ab_rand.nunique() == 1).all()
    # wb_x0 is one delta per eps, shared by both pairs: identical attack loss and b-self change
    wb = df[df.objective == "wb_x0"].pivot(index="sample_id", columns="pair", values="loss_final")
    assert np.allclose(wb["1-4"], wb["2-4"])
    # the divergence objective increases its own loss
    div = df[df.objective == "div_x0"]
    assert (div.loss_final > div.loss_init).all()
    assert (df[df.objective == "e2e_clip"].attack_sde_steps == 2).all()
    assert len(list((run / "tensors" / "deltas").glob("*/*.pt"))) == 3 * len(OBJ) * 2
    assert len(list((run / "qualitative").glob("*.png"))) == 2 * len(OBJ) * 2  # 2 qual ids
    idx = pd.read_csv(run / "qualitative" / "index.csv")
    assert len(idx) == 2 * len(OBJ) * 2 and {"lpips_ab", "lpips_a_self", "lpips_b_self"} <= set(idx.columns)
    from PIL import Image

    assert Image.open(run / "qualitative" / idx.file[0]).size == (7 * 32, 32)
    assert f"{len(df)} rows already logged" in _run("exp6_elastic.py", *ARGS, "--out", str(tmp_path))
    _run("exp6_analysis.py", "--root", str(root))
    a = pd.read_csv(root / "analysis" / "analysis_elastic.csv")
    assert len(a) == len(OBJ) * 2 and (a.n == 3).all()
    assert {"frac_delta_ab_gt_0.1", "frac_clip_ab_lt_0.85", "frac_stealth_joint", "psnr_ab_adv_minus_rand_mean"} <= set(a.columns)
    b = pd.read_csv(root / "analysis" / "baseline.csv")
    assert len(b) == (len(OBJ) - 1) * 2


def test_exp6_qual_only_and_rejects_bad_inputs(tmp_path):
    _run("exp6_elastic.py", "--tiny", "--limit", "4", "--qual-only", "--pairs", "3-4", "--eps", "2",
         "--objectives", "div_x0", "--x0-attack", "pgd2", "--sde-steps", "1", "--save-deltas", "none",
         "--device", "cpu", "--out", str(tmp_path))  # fmt: skip
    df = pd.read_json(next((tmp_path / "exp6-elastic-strong").iterdir()) / "metrics.jsonl", lines=True)
    assert len(df) == 2 and (df.attack == "pgd2").all()  # fake dataset: 2 qual ids
    for bad in (["--pairs", "4-1"], ["--objectives", "nope"]):
        r = subprocess.run([sys.executable, str(common.ROOT / "exp6_elastic.py"), "--tiny", "--limit", "2", "--device", "cpu",
                            "--out", str(tmp_path), *bad], capture_output=True, text=True, cwd=common.ROOT)  # fmt: skip
        assert r.returncode != 0


def test_exp6_eps_rollout_cache_not_shared(tmp_path):
    _run("exp6_elastic.py", "--tiny", "--limit", "2", "--bs", "2", "--pairs", "1-4", "--eps", "4,8",
         "--objectives", "div_x0", "--x0-attack", "pgd2", "--sde-steps", "2", "--save-deltas", "none",
         "--device", "cpu", "--out", str(tmp_path))  # fmt: skip
    df = pd.read_json(next((tmp_path / "exp6-elastic-strong").iterdir()) / "metrics.jsonl", lines=True)
    e4 = df[np.isclose(df.eps, 4 / 255)].sort_values("sample_id")
    e8 = df[np.isclose(df.eps, 8 / 255)].sort_values("sample_id")
    assert len(e4) == 2 and len(e8) == 2
    assert not np.allclose(e4.psnr_a_self.to_numpy(float), e8.psnr_a_self.to_numpy(float))
