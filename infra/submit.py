"""Fire-and-forget jobs on the deployed app; results land on the `looped-adv` volume.

`run` / `sweep` test, then redeploy the working tree, then spawn, so the git SHA recorded in config.json
is the code that actually runs (a stale `modal deploy` would otherwise run old code under a new SHA).

    python infra/submit.py run exp1-smoke --gpu A100-40GB -- exp1_velocity_amp.py --model b32 --limit 10
    python infra/submit.py sweep exp5-L4 --shards 4 --ids 0:2000 --gpu L40S -- exp5_convergence.py --model b16 --loops 4
    python infra/submit.py status                                     # RUNNING / DONE, $ per job and in total
    python infra/submit.py pull exp1-velocity-amp                     # modal volume get -> ./results/
    modal app logs looped-adv                                         # live logs

Container size: --cpu / --memory (GiB) per job (default 2 cores, 12 GiB). --max-minutes sets
LADV_MAX_MINUTES (scripts stop cleanly between batches, see common.out_of_time) and a hard timeout
15 minutes later. Jobs are recorded per Modal profile in results/jobs.<profile>.json; other accounts'
manifests (e.g. results/jobs.json from the exp1-4 runs) are never read or written.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infra"))
from modal_app import APP_NAME, DEFAULT_CPU, DEFAULT_MEM_GB, VOLUME_NAME, git_env, guard, job_price  # noqa: E402


def modal_profile() -> str:
    """Active Modal profile: $MODAL_PROFILE, else the `active = true` entry of ~/.modal.toml."""
    if os.environ.get("MODAL_PROFILE"):
        return os.environ["MODAL_PROFILE"]
    try:
        import tomllib

        cfg = tomllib.loads((Path.home() / ".modal.toml").read_text())
        return next((k for k, v in cfg.items() if isinstance(v, dict) and v.get("active")), "default")
    except (OSError, ValueError):
        return "default"


JOBS = ROOT / "results" / f"jobs.{modal_profile()}.json"


def _jobs() -> list[dict]:
    return json.loads(JOBS.read_text()) if JOBS.exists() else []


def _record(entries: list[dict]) -> None:
    JOBS.parent.mkdir(parents=True, exist_ok=True)
    JOBS.write_text(json.dumps(_jobs() + entries, indent=1))


def deploy() -> None:
    """Upload the current working tree as the deployed app (image layers are cached, so this is quick)."""
    subprocess.run([sys.executable, "-m", "modal", "deploy", str(ROOT / "infra" / "modal_app.py")], cwd=ROOT, check=True)


def _spawn(name: str, gpu: str, script_args: list[str], env: dict, cpu: float, mem_gb: float,
           max_minutes: float | None) -> dict:  # fmt: skip
    env = dict(env)
    opts = {"gpu": gpu, "cpu": cpu, "memory": int(mem_gb * 1024)}
    if max_minutes:
        env["LADV_MAX_MINUTES"] = str(max_minutes)
        opts["timeout"] = int(max_minutes * 60 + 900)
    call = modal.Function.from_name(APP_NAME, "gpu_task").with_options(**opts).spawn(script_args[0], script_args[1:], env)
    print(f"submitted {name}: {call.object_id}")
    return {"name": name, "id": call.object_id, "gpu": gpu, "cpu": cpu, "mem_gb": mem_gb, "max_minutes": max_minutes,
            "argv": script_args, **env, "submitted": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip


def _prepare() -> dict:
    guard()
    env = git_env()  # taken right before deploy: describes exactly the tree that gets uploaded
    deploy()
    if env["LADV_GIT_DIRTY"] == "True":
        print("warning: uncommitted changes; config.json will record git_dirty=True")
    return env


def run(name: str, gpu: str, script_args: list[str], cpu: float = DEFAULT_CPU, mem_gb: float = DEFAULT_MEM_GB,
        max_minutes: float | None = None) -> None:  # fmt: skip
    env = _prepare()
    _record([_spawn(name, gpu, script_args, env, cpu, mem_gb, max_minutes)])


def shard_ranges(ids: str, shards: int) -> list[tuple[int, int]]:
    """'0:2000', 4 -> [(0, 500), (500, 1000), (1000, 1500), (1500, 2000)] (contiguous, near-equal)."""
    a, _, b = ids.partition(":")
    a, b = int(a or 0), int(b)
    n = b - a
    cuts = [a + (n * k) // shards for k in range(shards + 1)]
    return [(cuts[k], cuts[k + 1]) for k in range(shards) if cuts[k + 1] > cuts[k]]


def sweep(name: str, gpu: str, script_args: list[str], ids: str, shards: int, cpu: float = DEFAULT_CPU,
          mem_gb: float = DEFAULT_MEM_GB, max_minutes: float | None = None) -> None:  # fmt: skip
    """One test + deploy, then one job per id shard (`--ids a:b` appended to the script args)."""
    env = _prepare()
    _record([_spawn(f"{name}-{a}-{b}", gpu, script_args + ["--ids", f"{a}:{b}"], env, cpu, mem_gb, max_minutes)
             for a, b in shard_ranges(ids, shards)])  # fmt: skip


def status() -> None:
    total = 0.0
    for j in _jobs():
        price = job_price(j["gpu"], j.get("cpu", 4), j.get("mem_gb", 32))
        try:
            r = modal.FunctionCall.from_id(j["id"]).get(timeout=0)
        except TimeoutError:
            run_s = max(0.0, time.time() - time.mktime(time.strptime(j["submitted"], "%Y-%m-%d %H:%M:%S")))
            cost = run_s / 3600 * price
            total += cost
            print(f"{j['name']:<32} RUNNING  since {j['submitted']} (≤${cost:.2f} so far)")
            continue
        except Exception as e:  # noqa: BLE001
            print(f"{j['name']:<32} FAILED   {type(e).__name__}: {str(e)[:200]}")
            continue
        cost = r["wall_s"] / 3600 * price
        total += cost
        print(f"{j['name']:<32} DONE rc={r['rc']} on {r['device']} wall {r['wall_s']:.0f}s ≈${cost:.2f}")
        if r["rc"]:
            print(r["tail"])
    print(f"{'total':<32} ≈${total:.2f}  ({JOBS.name}; excludes failed jobs and image builds)")


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Options for submit.py come before `--`; everything after it is the script and its arguments.
    (An argparse REMAINDER positional would swallow `--gpu ...` into the script's argv.)"""
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1 :]
    else:
        rest = []
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("run", "sweep"):
        r = sub.add_parser(cmd, usage=f"%(prog)s NAME [options] -- SCRIPT [script args]")
        r.add_argument("name")
        r.add_argument("--gpu", default="A100-40GB")
        r.add_argument("--cpu", type=float, default=DEFAULT_CPU)
        r.add_argument("--memory", type=float, default=DEFAULT_MEM_GB, help="GiB")
        r.add_argument("--max-minutes", type=float, default=None)
        if cmd == "sweep":
            r.add_argument("--ids", required=True, help="START:END dataset positions to split")
            r.add_argument("--shards", type=int, required=True)
    sub.add_parser("status")
    p = sub.add_parser("pull")
    p.add_argument("experiment")
    a = ap.parse_args(argv)
    if a.cmd in ("run", "sweep") and not rest:
        ap.error("missing `-- SCRIPT [args]`")
    return a, rest


def main() -> None:
    a, rest = parse(sys.argv[1:])
    if a.cmd == "run":
        run(a.name, a.gpu, rest, a.cpu, a.memory, a.max_minutes)
    elif a.cmd == "sweep":
        sweep(a.name, a.gpu, rest, a.ids, a.shards, a.cpu, a.memory, a.max_minutes)
    elif a.cmd == "pull":
        dest = ROOT / "results"
        dest.mkdir(exist_ok=True)
        subprocess.run(["modal", "volume", "get", "--force", VOLUME_NAME, f"results/{a.experiment}", str(dest)], check=True)
    else:
        status()


if __name__ == "__main__":
    main()
