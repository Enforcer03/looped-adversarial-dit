# Running experiments on Modal

Everything runs through `infra/submit.py` on your own Modal account: it runs the CPU tests, uploads the
current working tree, and spawns a GPU job that writes to the Modal volume `looped-adv`. Results come back
with `submit.py pull`.

## 1. One-time setup (per machine and per Modal account)

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt modal
.venv/bin/python -m pytest -q          # must pass: every submit refuses to launch otherwise
modal token new                        # or `modal profile activate <name>`; `modal profile current` to check
```

On a fresh account, build the data and cache the checkpoints once, before any parallel job (two jobs
downloading into the shared HF cache at the same time can corrupt it):

```bash
python infra/submit.py run data   --gpu L4 --cpu 4 --memory 16 --max-minutes 45 -- prepare_data.py --n 200,2000
python infra/submit.py run warmup --gpu T4 --max-minutes 30 -- models.py --download b16,minit2i-b16,b32
```

`coco2000.pt` is the default dataset of exp5/exp6. Its first 200 images are exactly `coco200.pt`, the exp1–4
set, so `--ids 0:200` reproduces the old sample. If `coco200.pt` already exists, only `coco2000.pt` is built.

## 2. Submitting jobs

`submit.py` options go **before** `--`, the script and its arguments **after** it.

```bash
# one job
python infra/submit.py run NAME --gpu H100 --max-minutes 60 -- SCRIPT.py [script args]

# K jobs over contiguous id ranges (appends --ids a:b to each); one test + deploy for all of them
python infra/submit.py sweep NAME --shards 4 --ids 0:1000 --gpu H100 --max-minutes 75 -- SCRIPT.py [args]

python infra/submit.py status                    # RUNNING / DONE per job, $ per job and in total
python infra/submit.py pull exp6-elastic-strong  # volume results/<experiment>/ -> ./results/
modal app logs looped-adv                        # live logs (Ctrl-C to stop)
```

- **GPU:** H100 at `--bs 16` was the cheapest per image-step for these models (`bench.py`; L40S and A100
  cost the same per step but are slower; L4 and A10 cost 45–65% more). Default container: 2 CPU, 12 GiB
  (`--cpu`, `--memory`).
- **`--max-minutes`:** the script stops cleanly between batches when time is up, and a hard timeout follows
  15 minutes later. Everything logged so far is kept.
- **Resume:** rerun the same command. Rows already in any run directory of that experiment are skipped.
- **Smoke tests:** pass `--out /vol/results/smoke` so their rows are never mistaken for real results
  (resume would otherwise skip them in the real run).
- **Parallel jobs** are safe: every run gets its own directory, `<timestamp>_<6 hex>`. Shards should
  cover different ids or different configurations.
- **Job records** go to `results/jobs.<your modal profile>.json`. Other accounts' manifests (for example
  `results/jobs.json` from the exp1–4 runs) are never read.
- **Git:** commit before submitting. `config.json` records the SHA and a dirty flag.

## 3. Running exp6 (elastic early-exit attack)

The code is on the branch `exp6-elastic-strong`: `git checkout exp6-elastic-strong`. Method and objectives
are in the docstring of `exp6_elastic.py`; brief v2 §3 is the design. Run these steps in order, and check
the numbers after each one.

**a. Smoke test** (b32, about 5 minutes): check s/image, peak VRAM and that rows are finite.

```bash
python infra/submit.py run e6-smoke --gpu H100 --max-minutes 30 -- exp6_elastic.py --model b32 --ids 0:4 --bs 4 \
    --x0-attack apgd20 --e2e-attack apgd5 --attack-sde-steps 5 --out /vol/results/smoke
```

**b. Pilot** (b16, the 20 qualitative ids, pair 1-4, ε 4 and 8, all objectives). Rough estimate is about
$6 on H100. Re-estimate from the smoke test's `attack_sec` and `eval_sec`.

```bash
python infra/submit.py run e6-pilot --gpu H100 --max-minutes 120 -- exp6_elastic.py --ids 0:200 --qual-only \
    --pairs 1-4 --eps 4,8 --bs 4
```

`--qual-only` keeps only the `qual_ids` inside `--ids`. For more parallelism, split by objective, with one
job per `--objectives` value; the jobs write separate directories and resume independently.

**c. Analyse**, locally after pulling:

```bash
python infra/submit.py pull exp6-elastic-strong
python exp6_analysis.py --root results/exp6-elastic-strong   # analysis/analysis_elastic.csv, analysis/baseline.csv
```

**d. Full grid** only after reviewing the pilot. The brief's full grid is 200 ids × ε {2, 4, 8, 16} ×
pairs {1-4, 2-4, 3-4} × 3 x0 objectives, plus the baseline. At the default `apgd200x2` that is roughly
$200 on H100, so shrink it first. Options:
- `--x0-attack apgd100` (one restart);
- fewer ε values or pairs;
- only the objectives the pilot found promising;
- `--save-deltas qual`, since δ files are 1.5 MB per row.

Example shard over ids:

```bash
python infra/submit.py sweep e6-full --shards 4 --ids 0:200 --gpu H100 --max-minutes 180 -- exp6_elastic.py \
    --pairs 1-4,2-4,3-4 --eps 4,8 --objectives div_x0,stealth_x0_lam10,wb_x0 --x0-attack apgd100 --bs 4 --save-deltas qual
```

Useful flags:

| flag | what it sets |
|---|---|
| `--objectives` | `div_x0`, `stealth_x0_lam<k>`, `wb_x0`, `e2e_clip` |
| `--x0-attack`, `--e2e-attack` | attack specs: `apgd<T>[x<R>]` or `pgd<T>` |
| `--e2e-bs` | images per e2e attack (default 1) |
| `--attack-sde-steps` | K, the Euler steps inside e2e |
| `--e2e-loss mse` | pixel-MSE loss instead of CLIP |
| `--attack-dtype fp32` | precision check of the attack |
| `--sde-steps` | Euler steps of the evaluation edit (default 50) |

## 4. Adding a new experiment

Branch off `main` and write one flat script that uses the shared pieces:
- `common.add_common_args(ap, dataset="coco2000.pt")`, which gives `--ids`, `--bs`, `--tiny` and `--out`;
- `attacks.run_attack(AttackSpec(...), loss_fn, x, eps, ids, salt, box)` and `attacks.convergence_fields`;
- the `evals.*` readouts;
- `RunLogger(EXPERIMENT, args, extra, root=args.out, key=logger.KEY_V2)`;
- `common.save_delta` / `common.find_delta`.

Add a `--tiny` test like `tests/test_exp6.py`, then follow steps 2–3 above.
