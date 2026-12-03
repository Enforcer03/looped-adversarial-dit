"""Modal app: CUDA image from requirements.txt, Volume `looped-adv` at /vol (HF cache, data, results).

Launch only after the CPU test suite passes; `guard()` enforces it.
    modal run infra/modal_app.py --script prepare_data.py
    modal run infra/modal_app.py --script models.py --args "--check --model b32 --limit 2"
Fire-and-forget (Mac can sleep): see infra/submit.py. Same scripts run unchanged over SSH (`python <script> ...`).
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_NAME, VOLUME_NAME, MOUNT = "looped-adv", "looped-adv", "/vol"
PRICE = {"T4": 0.59, "L4": 0.80, "A10": 1.10, "L40S": 1.95, "A100-40GB": 2.10, "A100-80GB": 2.50, "H100": 3.95}  # $/h
CPU_PRICE, MEM_PRICE = 0.047, 0.008  # $/h per reserved core and per GiB
DEFAULT_CPU, DEFAULT_MEM_GB = 2.0, 12  # container size per job; override per job in submit.py


def job_price(gpu: str, cpu: float = DEFAULT_CPU, mem_gb: float = DEFAULT_MEM_GB) -> float:
    """$/h of one job: GPU plus the reserved CPU and memory."""
    return PRICE.get(gpu, 0.0) + cpu * CPU_PRICE + mem_gb * MEM_PRICE


# Inside the container this file is /root/modal_app.py, so ROOT is "/" and there is no requirements.txt:
# the image is only *defined* locally; remotely the definition just has to import without touching files.
if modal.is_local():
    REQS = [ln.split("#")[0].strip() for ln in (ROOT / "requirements.txt").read_text().splitlines()]
    REQS = [r for r in REQS if r and r != "pytest"]
else:
    REQS = []
UPLOAD_IGNORE = [".venv", ".git", "**/.git", "**/__pycache__", "results", "data", "third_party/Looped-DiT/assets"]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*REQS)
    .env({"HF_HOME": f"{MOUNT}/hf", "TORCH_HOME": f"{MOUNT}/torch", "LADV_DATA": f"{MOUNT}/data",
          "LADV_RESULTS": f"{MOUNT}/results", "PYTHONUNBUFFERED": "1"})  # fmt: skip
    .add_local_dir(str(ROOT), "/repo", ignore=UPLOAD_IGNORE)
)
GPU = dict(image=image, gpu="A100-80GB", cpu=DEFAULT_CPU, memory=DEFAULT_MEM_GB * 1024, timeout=12 * 3600,
           volumes={MOUNT: vol})  # fmt: skip


def guard() -> None:
    """Refuse to launch unless the CPU test suite passes locally."""
    py = ROOT / ".venv" / "bin" / "python"
    r = subprocess.run([str(py if py.exists() else sys.executable), "-m", "pytest", "-q"], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("test suite failed: not launching on Modal")


@app.function(**GPU)
def gpu_task(script: str, args: list[str], env: dict[str, str] | None = None) -> dict:
    """`python <script> <args>` in /repo; streams output, commits the volume every 5 min and at exit."""
    import os

    stop = threading.Event()

    def committer():
        while not stop.wait(300):
            vol.commit()

    threading.Thread(target=committer, daemon=True).start()
    t0, tail = time.time(), []
    p = subprocess.Popen([sys.executable, script, *args], cwd="/repo", env={**os.environ, **(env or {})},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)  # fmt: skip
    for ln in p.stdout:
        print(f"[t+{time.time() - t0:.0f}s] {ln}", end="", flush=True)
        tail = (tail + [ln])[-30:]
    rc = p.wait()
    stop.set()
    vol.commit()
    dev = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return {"rc": rc, "wall_s": time.time() - t0, "device": dev, "tail": "".join(tail)}


def git_env() -> dict[str, str]:
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"LADV_GIT_SHA": git("rev-parse", "HEAD") or "unknown", "LADV_GIT_BRANCH": git("rev-parse", "--abbrev-ref", "HEAD"),
            "LADV_GIT_DIRTY": str(bool(git("status", "--porcelain", "--untracked-files=no")))}  # fmt: skip


@app.local_entrypoint()
def main(script: str, args: str = "", gpu: str = "A100-80GB") -> None:
    guard()
    r = gpu_task.with_options(gpu=gpu).remote(script, shlex.split(args), git_env())
    print(f"\nrc={r['rc']} on {r['device']} wall {r['wall_s']:.0f}s ≈${r['wall_s'] / 3600 * job_price(gpu):.2f}")
    if r["rc"]:
        print(r["tail"])
