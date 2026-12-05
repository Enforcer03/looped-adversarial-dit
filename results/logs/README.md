# Job logs

Modal output for the GPU jobs, by Modal account. Each job is listed in `results/jobs.<account>.json`, and file names
here are `<index in that manifest>_<job name>_<function-call id>`.

| account | experiments | what is here |
|---|---|---|
| `vedumrajkar` | exp5 (data, warmup, benchmark, smoke, calibration, main run), 2026-12-03/04 | `calls/`: the stored return value of all 29 jobs; `live-captures/`: partial log streams |
| `enforcer03` | exp6 `e2e_clip` ε = 8 top-up (56 images) and its warmup, 2026-12-05 | `*.log`: full console logs of all 4 jobs; `calls/`: their return values |
| `divo12` | exp6 (pilot, re-evaluation, main, first e2e shards), 2026-12-04 | none: that account is the collaborator's and isn't accessible from here |
| collaborator's account (`jobs.json`) | exp1–4, 2026-11-30 | none, for the same reason |

- **`calls/*.json`**: `{"job": <manifest entry>, "result": {"rc", "wall_s", "device", "tail"}}`, where `tail` is the
  last 30 lines of the job's output. Retrieved on 2026-12-05 with `modal.FunctionCall.from_id(id).get()`. `rc` is the
  script's exit code and `device` is the GPU that actually ran the job. The first three `vedumrajkar` jobs
  (`data`, `warmup`, `data`) exited with rc 2 in 0 s; they were argument-parsing failures, and the next `data` and
  `warmup` jobs redid them.
- **`*.log`** (enforcer03): `modal app logs looped-adv --function-call <id> --timestamps`. Timestamps are IST, and each
  line carries the job's `[t+Ns]` offset.
- **`live-captures/`** (vedumrajkar): snapshots of `modal app logs looped-adv` taken while exp5 was running. Each one
  is the last ~100 log entries at that moment. They overlap, cover only part of the run and carry no job ids. Modal had
  already dropped the full console logs of these jobs when they were collected on 2026-12-05, so `calls/` is the
  complete per-job record for exp5.

Per-batch numbers for every job are also in each run directory's `metrics.jsonl`. Those rows, not these logs, are the
data the analyses use.
