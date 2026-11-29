# Experiment Brief: Adversarial Robustness Audit of Looped vs. Stacked Flow-Matching Transformers

## 1. Objective
Run a zero-training, controlled adversarial robustness audit on **1× A100** comparing:
- **Stacked Baseline:** `MiniT2I/MiniT2I` (`b16`)
- **Looped / Elastic Target:** `sensenova/Looped-DiT-B16` (use `sensenova/Looped-DiT-B32` for fast smoke tests)

All experiments test two competing hypotheses: whether weight-tied recurrence amplifies perturbations across loops, or whether deep supervision / self-distillation induces contractive self-correction.

---

## 2. Engineering Rules (Strictly Enforce)
- **Do not over-engineer:** Flat, readable PyTorch scripts. No Hydra, no Lightning, no custom training frameworks, no abstract factory patterns. Use `argparse` + simple dataclasses.
- **Compute discipline:** Use `torch.bfloat16` for forward/backward passes, frozen `FLAN-T5-Large` text embeddings pre-computed and cached to disk once.
- **Deterministic & resumable:** Fix global seed (`42`) for noise $x_0$ and data sampling. Every script must skip already-logged `(sample_id, config)` pairs if restarted.
- **Smoke test first:** Before running any 200-image sweep, run `--limit 10 --model b32` and verify logs, shapes, VRAM, and non-NaN gradients.

---

## 3. Git Branching Strategy
Keep `main` clean with shared infrastructure, and isolate each experiment on its own branch created from `main`:

1. `main` — Shared data loader (200 MS-COCO val2017 $512\times 512$ image-caption pairs + 20 fixed qualitative IDs), cached FLAN-T5 embeddings, thin model wrapper (`models.py`), PGD utility (`attacks.py`), and JSONL logger (`logger.py`).
2. `exp1-velocity-amp` — Velocity-field PGD fragility, block-by-block perturbation amplification $\gamma(\ell)$, and local Jacobian spectral norm (JVP power iteration).
3. `exp2-sdedit-disruption` — End-to-end 50-step Euler SDEdit rollouts using perturbations from Exp 1 (LPIPS, PSNR, CLIP-Image similarity).
4. `exp3-cross-loop-transfer` — $4 \times 6$ cross-loop transferability matrix ($L_{\text{src}} \in \{1,2,3,4\} \to L_{\text{tgt}} \in \{1..6\}$) on `Looped-DiT-B16`.
5. `exp4-elastic-divergence` — Elastic divergence attack maximizing $\Vert{}v^{(L=1)}(x_t+\delta) - v^{(L=4)}(x_t+\delta)\Vert{}_2^2$ and measuring early-exit vs. full-depth SDEdit disagreement.

---

## 4. Logging Specification (Post-Hoc Analysis Ready)
Every run writes to `results/<branch_name>/<run_timestamp>/`:

```text
results/<branch_name>/<YYYYMMDD_HHMMSS>/
├── config.json          # Exact CLI args, git SHA, model ID, seed, GPU name, dtype
├── metrics.jsonl        # One flat JSON object per (sample_id, model, eps, t, loops)
├── summary.csv          # Aggregated mean/std table generated at script exit
├── tensors/             # Compressed .npz files (gamma curves, saved deltas for Exp 2)
└── qualitative/         # Side-by-side PNGs (clean | adv | clean_edit | adv_edit) for 20 fixed IDs
```

### `metrics.jsonl` Schema Requirements

Every line must be a flat, pandas-loadable JSON dict containing at minimum:

* Identifiers: `sample_id`, `model_name`, `loops_src`, `loops_tgt`, `eps`, `t`, `seed`
* Attack stats: `loss_init`, `loss_final`, `linf_norm`, `l2_norm`, `vel_mse`, `vel_cos_sim`
* Experiment-specific scalars: `gamma_max`, `gamma_final`, `spectral_norm_est`, `lpips`, `psnr`, `clip_sim`
* Runtime: `elapsed_sec`, `peak_vram_gb`

Flush `metrics.jsonl` after every batch so partial runs are never lost.

---

## 5. Branch-by-Branch Execution Plan

### `main`: Shared Foundation

* `prepare_data.py`: Download/sample 200 MS-COCO val2017 pairs (`512x512`, `[-1, 1]` float range), fix 20 qualitative IDs, pre-compute and save `FLAN-T5-Large` prompt embeddings (`data/coco200_embeds.pt`).
* `models.py`: Thin wrapper exposing:
  * `predict_velocity(x_t, t, text_embeds, loops=None, return_hidden=False)`
  * Forward hooks on every transformer block (recording each recurrent pass separately for Looped-DiT so all 32 effective layers are logged).
* `attacks.py`: Clean 20-step $L_\infty$ PGD (step size $\alpha = \epsilon / 10$, random start optional via flag).

### `exp1-velocity-amp`

* **Grid:** `MiniT2I-B16` and `Looped-DiT-B16` ($L \in \{1, 2, 3, 4, 6\}$), $t \in \{0.2, 0.5, 0.8\}$, $\epsilon \in \{2/255, 4/255, 8/255\}$.
* **Objective:** $\max_{\|\delta\|_\infty \le \epsilon} \|v_\Theta(x_t + \delta, t, c) - v_\Theta(x_t, t, c)\|_2^2$.
* **Diagnostics:**
  * Compute $\gamma(\ell) = \|h^{(\ell)}(x_t + \delta) - h^{(\ell)}(x_t)\|_2 / \|\delta\|_2$ for all effective layers $\ell$. Save per-sample arrays to `tensors/gamma.npz`.
  * Run 5-step power iteration via `torch.func.jvp` on the looped block to log local spectral norm.
* **Artifact:** Save crafted $\delta$ for $t=0.5$ to `tensors/deltas.pt` for reuse in Exp 2.

### `exp2-sdedit-disruption`

* **Setup:** Load $x_1$ and $x_1^{\text{adv}} = \text{clip}(x_1 + \delta, -1, 1)$ from Exp 1 (or craft multi-$t$ EoT $\delta$ over $t \in \{0.3, 0.5, 0.7\}$).
* **Rollout:** Noise to $t = 0.5$ with fixed $x_0$, integrate 50 Euler steps back to $t = 1.0$ (CFG 6.0).
* **Metrics:** Log `lpips` (AlexNet), `psnr`, and `clip_sim` between clean reconstruction and attacked reconstruction. Save 20 qualitative grids.

### `exp3-cross-loop-transfer`

* **Model:** `Looped-DiT-B16` only, $\epsilon = 4/255$, $t = 0.5$.
* **Grid:** Craft $\delta_{L_{\text{src}}}$ for $L_{\text{src}} \in \{1, 2, 3, 4\}$. Evaluate velocity MSE and SDEdit LPIPS at every $L_{\text{tgt}} \in \{1, 2, 3, 4, 5, 6\}$.
* **Output:** Log all 24 pairs to `metrics.jsonl` and emit a $4 \times 6$ pivot table in `summary.csv`.

### `exp4-elastic-divergence`

* **Model:** `Looped-DiT-B16` only, $\epsilon = 4/255$, $t = 0.5$.
* **Objective:** $\max_{\|\delta\|_\infty \le \epsilon} \|v_\Theta^{(L=1)}(x_t + \delta, t, c) - v_\Theta^{(L=4)}(x_t + \delta, t, c)\|_2^2$.
* **Metrics:** Compare LPIPS and CLIP-Image similarity between $L=1$ and $L=4$ SDEdit outputs on **clean** $x_1$ vs. **attacked** $x_1 + \delta$. Save 20 qualitative grids showing $(L=1 \text{ vs } L=4)$ divergence.

---

## 6. Execution Protocol for Agent

1. Inspect the environment (GPU, CUDA, PyTorch, Hugging Face cache) and report back before writing code.
2. Build `main` first and verify checkpoint loading + hook shapes on `Looped-DiT-B32` (10 images).
3. Branch off `main` for each experiment (`git checkout -b expX-...`), implement the script, run the 10-image smoke test, and wait for confirmation before launching the full 200-image A100 run.
