# Looped vs. stacked flow-matching DiTs: adversarial robustness audit

Zero-training audit of `MiniT2I` B/16 (stacked) vs `sensenova/Looped-DiT-B16` (looped). Brief: `EXPERIMENT_BRIEF.md`; math: `docs/METHOD.md`.

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt modal
.venv/bin/python -m pytest                     # CPU-only, tiny random models, no downloads (~seconds)
python infra/submit.py run <name> -- <script> ...  # tests, redeploys the tree, then runs on GPU
python infra/submit.py run data -- prepare_data.py
python infra/submit.py run check-b32 -- models.py --check --model b32 --limit 2
```

| file | role |
|---|---|
| `models.py` | one wrapper for both models (MiniT2I weights are renamed into `LoopedMMDiT`, L=1, no XSA) |
| `attacks.py` | PGD (random start), JVP/VJP spectral norm, SDEdit Euler rollout, LPIPS/PSNR/CLIP |
| `logger.py` | `results/<experiment>/<timestamp>/` with config.json, metrics.jsonl, summary.csv, tensors/, qualitative/ |
| `prepare_data.py` | 200 COCO val2017 pairs at 512² + cached FLAN-T5-Large embeddings |
| `third_party/` | Looped-DiT (submodule, pinned) and vendored MiniT2I `mmdit.py` (HF revision in `REVISION`) |

Each experiment lives on its own branch (`exp1-velocity-amp` … `exp4-elastic-divergence`).
