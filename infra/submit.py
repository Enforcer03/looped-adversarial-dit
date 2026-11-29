"""Fire-and-forget jobs on the deployed app; results land on the `looped-adv` volume.

`run` tests, then redeploys the working tree, then spawns, so the git SHA recorded in config.json is
the code that actually runs (a stale `modal deploy` would otherwise run old code under a new SHA).

    python infra/submit.py run exp1-smoke --gpu A100-80GB -- exp1_velocity_amp.py --model b32 --limit 10
    python infra/submit.py status                                     # RUNNING / DONE (+wall, cost)
    python infra/submit.py pull exp1-velocity-amp                     # modal volume get -> ./results/
    modal app logs looped-adv                                         # live logs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))
from modal_app import APP_NAME, PRICE, VOLUME_NAME, git_env, guard  # noqa: E402

JOBS = ROOT / "results" / "jobs.json"


def _jobs() -> list[dict]:
    return json.loads(JOBS.read_text()) if JOBS.exists() else []


def deploy() -> None:
    """Upload the current working tree as the deployed app (image layers are cached, so this is quick)."""
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(ROOT / "infra" / "modal_app.py")], cwd=ROOT, check=True)


def run(name: str, gpu: str, script_args: list[str]) -> None:
    guard()
    env = git_env()  # taken right before deploy: describes exactly the tree that gets uploaded
    deploy()
    if env["LADV_GIT_DIRTY"] == "True":
        print("warning: uncommitted changes; config.json will record git_dirty=True")
    call = modal.Function.from_name(APP_NAME, "gpu_task").with_options(gpu=gpu).spawn(script_args[0], script_args[1:], env)
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    JOBS.write_text(json.dumps(_jobs() + [{"name": name, "id": call.object_id, "gpu": gpu, "argv": script_args, **env,
                                           "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}], indent=1))  # fmt: skip
    print(f"submitted {name}: {call.object_id}")


def status() -> None:
    for j in _jobs():
        try:
            r = modal.FunctionCall.from_id(j["id"]).get(timeout=0)
        except TimeoutError:
            print(f"{j['name']:<28} RUNNING  since {j['submitted']}")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"{j['name']:<28} FAILED   {type(e).__name__}: {str(e)[:200]}")
            continue
        cost = r["wall_s"] / 3600 * (PRICE.get(j["gpu"], 0) + 4 * 0.047 + 32 * 0.008)
        print(f"{j['name']:<28} DONE rc={r['rc']} on {r['device']} wall {r['wall_s']:.0f}s ≈${cost:.2f}")
        if r["rc"]:
            print(r["tail"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("name")
    r.add_argument("--gpu", default="A100-80GB")
    r.add_argument("rest", nargs=argparse.REMAINDER)
    sub.add_parser("status")
    p = sub.add_parser("pull")
    p.add_argument("experiment")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.name, a.gpu, [t for t in a.rest if t != "--"])
    elif a.cmd == "pull":
        dest = ROOT / "results"
        dest.mkdir(exist_ok=True)
        subprocess.run(["modal", "volume", "get", "--force", VOLUME_NAME, f"results/{a.experiment}", str(dest)], check=True)
    else:
        status()


if __name__ == "__main__":
    main()
