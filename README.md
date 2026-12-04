# Looped vs. stacked flow-matching DiTs: adversarial robustness audit

Zero-training audit of `MiniT2I` B/16 (stacked) vs `sensenova/Looped-DiT-B16` (looped). Brief: `EXPERIMENT_BRIEF.md`; math: `docs/METHOD.md`; **how to run jobs on Modal (setup, submit, exp6): `docs/RUNNING.md`**; **every experiment and its numbers: `EXPERIMENTS.md`**.

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt modal
.venv/bin/python -m pytest                     # CPU-only, tiny random models, no downloads (~seconds)
python infra/submit.py run <name> -- <script> ...  # tests, redeploys the tree, then runs on GPU
python infra/submit.py run data --gpu L4 -- prepare_data.py --n 200,2000
python infra/submit.py run check-b32 -- models.py --check --model b32 --limit 2
```

| file | role |
|---|---|
| `models.py` | one wrapper for both models (MiniT2I weights are renamed into `LoopedMMDiT`, L=1, no XSA) |
| `attacks.py` | PGD and APGD behind one `AttackSpec` / `run_attack` entry point, JVP/VJP spectral norms (joint and image-stream), SDEdit Euler rollout, LPIPS/PSNR/CLIP |
| `logger.py` | `results/<experiment>/<timestamp>/` with config.json, metrics.jsonl, summary.csv, tensors/, qualitative/ |
| `prepare_data.py` | COCO val2017 pairs at 512² + cached FLAN-T5-Large embeddings (`--n 2000`: the legacy 200 are its first 200) |
| `evals.py` | forward-only readouts shared by experiments: velocity split, hidden norms, relative gain, per-pass spectra |
| `bench.py` | attack throughput / VRAM per (GPU, model, depth, batch size, weight dtype), for choosing the GPU |
| `third_party/` | Looped-DiT (submodule, pinned) and vendored MiniT2I `mmdit.py` (HF revision in `REVISION`) |

Each experiment lives on its own branch (`exp1-velocity-amp` … `exp4-elastic-divergence`, `exp5-attack-convergence`).

Adding an experiment: branch off `main`, write one flat script that uses `common.add_common_args(ap, dataset=...)`
(gives `--ids START:END` shards), `attacks.run_attack(AttackSpec(...), loss_fn, ...)`, `evals.*` readouts,
`RunLogger(..., key=logger.KEY_V2)` and `common.save_delta` / `find_delta`; launch shards with
`python infra/submit.py sweep NAME --shards K --ids 0:N --gpu ... -- script.py ...`. Jobs are recorded per Modal
profile in `results/jobs.<profile>.json`; `submit.py status` sums the $.
