import json
import subprocess
import sys

import common


def test_bench_tiny_writes_one_row_per_config(tmp_path):
    r = subprocess.run([sys.executable, str(common.ROOT / "bench.py"), "--tiny", "--bs", "1,2", "--steps", "1",
                        "--configs", "b16:2,minit2i-b16:na", "--weights", "fp32", "--device", "cpu", "--price", "1.0",
                        "--out", str(tmp_path)], capture_output=True, text=True, cwd=common.ROOT)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    (f,) = list((tmp_path / "bench").glob("*.json"))
    rows = json.loads(f.read_text())["rows"]
    assert len(rows) == 4 and all(row["s_per_img_step"] > 0 and "usd_per_1k_img_steps" in row for row in rows)
