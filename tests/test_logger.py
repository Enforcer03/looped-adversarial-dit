import json

import pandas as pd

import logger
from logger import RunLogger


def _rows(model, n=3):
    return [{"sample_id": i, "model_name": model, "loops_src": 2, "eps": 4 / 255, "t": 0.5,
             "vel_mse": float(i), "lpips": float("nan")} for i in range(n)]


def test_rows_are_flat_complete_and_pandas_loadable():
    lg = RunLogger("expT", {"a": 1})
    lg.log(_rows("tiny"))
    lines = (lg.dir / "metrics.jsonl").read_text().splitlines()
    recs = [json.loads(l) for l in lines]
    assert all(set(logger.SCHEMA) <= set(r) for r in recs)
    assert all(not isinstance(v, (dict, list)) for r in recs for v in r.values())
    df = pd.read_json(lg.dir / "metrics.jsonl", lines=True)
    assert len(df) == 3 and df["lpips"].isna().all() and df["seed"].eq(42).all()
    cfg = json.loads((lg.dir / "config.json").read_text())
    assert {"git_sha", "git_branch", "args", "seed"} <= set(cfg)


def test_resume_skips_logged_keys_across_runs_and_tolerates_truncated_line():
    a = RunLogger("expR", {})
    a.log(_rows("tiny", 2))
    with open(a.dir / "metrics.jsonl", "a") as f:
        f.write('{"sample_id": 99, "model_na')  # killed mid-write
    b = RunLogger("expR", {})
    assert b.dir != a.dir
    assert b.is_done(sample_id=0, model_name="tiny", loops_src=2, eps=4 / 255, t=0.5)
    assert b.is_done(sample_id=1, model_name="tiny", loops_src=2, eps=4 / 255, t=0.5)
    assert not b.is_done(sample_id=2, model_name="tiny", loops_src=2, eps=4 / 255, t=0.5)
    assert not b.is_done(sample_id=0, model_name="tiny", loops_src=3, eps=4 / 255, t=0.5)
    b.log(_rows("tiny", 3)[2:])
    assert len(b.rows()) == 3  # summary spans both runs, no duplicates, truncated line ignored


def test_summary_groupby_and_pivot():
    lg = RunLogger("expS", {})
    rows = [{"sample_id": s, "model_name": "m", "loops_src": ls, "loops_tgt": lt, "vel_mse": float(ls * 10 + lt)}
            for s in range(2) for ls in (1, 2) for lt in (1, 2, 3)]
    lg.log(rows)
    out = lg.finish(["model_name", "loops_src", "loops_tgt"], pivot={"index": "loops_src", "columns": "loops_tgt", "values": "vel_mse"})
    text = out.read_text()
    main, piv = text.split("# pivot")
    df = pd.read_csv(out, nrows=6)
    assert len(df) == 6 and "vel_mse_mean" in df and df["vel_mse_count"].eq(2).all()
    import pandas as pd2

    pv = pd2.read_csv(lg.dir / "pivot_vel_mse.csv", index_col=0)
    assert pv.shape == (2, 3) and pv.loc[2, "3"] == 23.0


def test_artifacts():
    import torch

    lg = RunLogger("expA", {})
    p = lg.save_npz("gamma", a=torch.arange(3).numpy())
    g = lg.save_grid("q1", [torch.zeros(3, 8, 8), torch.ones(3, 8, 8)], ["clean", "adv"])
    from PIL import Image

    assert p.exists() and Image.open(g).size == (16, 8)
