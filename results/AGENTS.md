# Results tree

Navigation for the finished adversarial audit of MiniT2I-B16 against Looped-DiT-B16. Every finished cell below is 200 COCO val2017 images at 512², seed 42, batch size 4. Read this before concatenating files. Several folders hold one experiment between them, and two config files describe a different job than the metrics beside them.

Method and column definitions live in `docs/METHOD.md` and the `exp*.py` scripts. This file only says where the bytes are and which ones are safe to combine.

## Layout

```
results/
  jobs.json
  exp1/
    full/            full grid. summary.csv already includes one-config
    one-config/      two early jobs that shared one directory
  exp2/
    eps4/            matched noise, ε = 4/255
    eps2-8/          matched noise, ε = 2/255 and 8/255
  exp3/
    steps-25/
      partial/       first 32 images, metrics only
      full/          other 168 images. summary.csv is all 200
    steps-50/        all 200 images at 50 SDEdit steps
  exp4/              all 200 images
  exp5-attack-convergence/   11 shard runs, 4 arms x 1000 images (coco2000 positions 0-999); analysis/
  exp6-elastic-strong/       11 run dirs (pilot, eps=8 re-eval, 4 e6-main shards, 5 e6-e2e shards); analysis/
  jobs.vedumrajkar.json      Modal calls for exp5 and later on the vedumrajkar account
  jobs.divo12.json           Modal calls for exp6 on the divo12 account
  exp5-auxiliary/            exp5 bench/ (GPU throughput probe used to choose H100 at bs 16), smoke/, calibration/,
                             calibration2/, as on the vedumrajkar volume minus .pt δ files
  logs/                      Modal job logs and per-job return records (rc, GPU, wall, output tail); see logs/README.md
  jobs.enforcer03.json       Modal calls for the exp6 e2e top-up on the enforcer03 account
```

A run folder contains `config.json`, `metrics.jsonl`, usually `summary.csv`, and sometimes `tensors/` and `qualitative/`. `summary.csv` is mean, std, and count per group. A line that starts with `# pivot:` is a second table appended under the group table. Pivot matrices are also stored as `pivot_<metric>.csv` when that experiment writes them.

`config.json` field `started` is UTC. `jobs.json` field `submitted` is IST (UTC+5:30). `06:51` UTC and `12:21` IST are the same instant.

## Units and identity

Images are in `[-1, 1]`. `eps` in the files is the fraction of the `[0, 1]` pixel scale: `2/255`, `4/255`, `8/255` (`0.0078431373`, `0.0156862745`, `0.0313725490`). The PGD radius in model units is `2 * eps`. `linf_norm` is in model units, so at ε = 4 it is `0.03137`, not `4/255`.

A row's identity is `(sample_id, model_name, loops_src, loops_tgt, eps, t, tag)`, with floats rounded to 8 decimals. `sde_steps` and `attack_knows_noise` are not part of that identity. Two files that share those seven fields are the same measurement, not two conditions.

`model_name` is `minit2i-b16` or `b16`. MiniT2I has `loops_src` null and depth 17. For `b16`, `loops_src` is the number of times the 5-block core is reused. Depth is 17, 22, 27, 32, 42 at L = 1, 2, 3, 4, 6. L = 1 matches MiniT2I's depth. L = 5 appears only as an experiment 3 target.

`spectral_norm_est` is the mean of the per-pass core norms. Use `sn_loop1` … `sn_loop6`. Pass r of an L = 6 forward is the same Jacobian as a run that stopped at L = r, so those columns are the per-depth spectral norms. `spectral_norm_est5` is the 5-iteration estimate. `spectral_rel_change` is how much the 20-iteration estimate was still moving.

`gamma_max` and `gamma_final` are hidden-state gain `||h(x+δ) − h(x)|| / ||δ||`. On these runs the last layer is the argmax, so the two columns match. `vel_mse` includes an input-blind piece, `trivial_mse = mean(δ²) / (1−t)²`. Compare models with `x0_mse`. `vel_cos_sim` near 1 means the attack scaled the velocity rather than rotating it.

## Experiment 1

Question: does the looped core amplify a PGD attack on the velocity as L grows? Both models, L in {1, 2, 3, 4, 6}, t in {0.2, 0.5, 0.8}, ε in {2, 4, 8}/255, 20 PGD steps, 20 power iterations. 54 cells, each with 200 rows.

Use `exp1/full/summary.csv` for the whole table. It was written while `one-config` was a sibling run, so its 54 groups already include the 400 rows that are not in `exp1/full/metrics.jsonl`. Counts in that summary are 200.

`exp1/full/metrics.jsonl` has the other 52 cells (10,400 rows). The two missing cells are only in `exp1/one-config/metrics.jsonl` (400 rows):

- `b16`, L = 6, t = 0.5, ε = 4
- `minit2i-b16`, t = 0.5, ε = 4

Concatenate the two jsonl files for a complete per-image table. Do not add the two summary files.

`exp1/one-config/config.json` is the wrong job. It says `b16` only, loops `1,2,4`, `spectral_iters: 0`. That was a depth run that shared this directory with the spectral run. The spectral run finished later and replaced `metrics.jsonl`, `summary.csv`, and `gamma.npz`. The depth run's metric rows are gone. What survived from it, because the filenames differ, is:

- `tensors/deltas/b16_L1_eps4/`, `b16_L2_eps4/`, `b16_L4_eps4/` (200 `.pt` files each)
- `tensors/gamma_parts/b16_L{1,2,4}_t0.5_eps4__*.npz`

There is no metrics row for those L = 1, 2, 4 deltas. The numbers for those cells are in `exp1/full`, which recomputed them.

`exp1/one-config/summary.csv` is only the spectral slice: two groups, 200 rows each. `exp1/one-config/tensors/deltas/` also has `b16_L6_eps4/` and `minit2i-b16_Lna_eps4/`, which belong to that spectral slice.

No experiment 1 folder contains a PNG. The script never calls `save_grid`. A saved attack is a half-precision `3×512×512` tensor at `tensors/deltas/<model>_L<depth>_eps4/<sample_id>.pt`, and only when `t = 0.5` and ε = 4. Other times and ε values have metrics and γ only. `full/` did not rewrite the L = 6 or MiniT2I ε = 4 tensors, because those rows were already logged, so those two bundles exist only under `one-config/`.

`tensors/gamma_parts/<tag>__<first_id>.npz` holds one batch: `sample_ids`, `gamma` `[B, depth]`, `spectral` `[B, n_loops]`, `trace` (the PGD loss trace). `tensors/gamma.npz` stacks parts into `{tag}/sample_ids`, `{tag}/gamma`, `{tag}/spectral`. `full/tensors/gamma.npz` was built by scanning every sibling run, so it can repeat tags that are also in `one-config/tensors/gamma.npz`. Load one npz, or dedupe by tag. Do not add them.

## Experiment 2

Question: does an expectation-over-time PGD attack, followed by SDEdit, disrupt Looped-DiT more than MiniT2I? Both models, L = 4 only, t0 = 0.5, 50 Euler steps, CFG 6, 20 PGD steps, EoT times `{0.3, 0.5, 0.7}`. The attack and the edit use the same noise (`attack_knows_noise: true` in both configs).

| Folder | ε | Rows | Cells |
|---|---|---:|---|
| `exp2/eps4` | 4/255 | 400 | 2 models × 200 |
| `exp2/eps2-8` | 2 and 8 | 800 | 2 models × 2 ε × 200 |

Read both folders. They were separate writers so they would not share one `metrics.jsonl`. `eps` distinguishes them. Each folder's `summary.csv` covers only that folder.

`qualitative/*.png` is the first 20 `qual_ids`, not all 200. `PANELS.txt` is `clean | adv | clean_edit | adv_edit`. ε = 4 has 40 grids (2 models). ε = 2 and 8 have 80. LPIPS is AlexNet. CLIP is `openai/clip-vit-base-patch16`. `lpips` and `psnr` compare the clean edit to the attacked edit. `input_psnr` compares the clean photo to the perturbed photo. `rec_lpips` compares the clean edit to the photo.

The first experiment 2 run, where the attack and the edit used different noise, is not in this tree. It remains on the Modal volume at `results/exp2-sdedit-disruption/20261130_060123`. Do not cite it as the method result.

## Experiment 3

Question: does an attack built at one loop count transfer to other loop counts? Model `b16` only, sources L in {1, 2, 3, 4}, targets L in {1, 2, 3, 4, 5, 6}, ε = 4, t = 0.5, 20 PGD steps, t0 = 0.5, CFG 6. 24 pairs per image. The diagonal is the white-box pair.

Velocity and `x0_mse` are measured at `x_t + δ`. The SDEdit image metrics start from `clip(x_1 + δ)` re-noised at t0 = 0.5, so the integrator's first state is `x_t + 0.5 δ`. Those two columns are different perturbations. There are no PNG grids and no `tensors/` for experiment 3.

### 25 SDEdit steps

`steps-25/partial/config.json` says `limit: 80` and `n_samples: 80`. The job was cancelled. The file has 32 images, 768 rows, 24 pairs, and no `summary.csv`.

`steps-25/full/metrics.jsonl` has the other 168 images, 4,032 rows. No sample id is in both files. The union is 200.

`steps-25/full/summary.csv` and `pivot_{vel_mse,x0_mse,lpips}.csv` were computed from both files. Every group has count 200. Use the summary or the pivot for the 200-image 25-step result. Use both jsonl files for per-image analysis. `full/config.json` records `sde_steps: 25` and `resumed_keys: 768`.

### 50 SDEdit steps

`steps-50/` is a separate run, not a resume of the 25-step run. `config.json` has `sde_steps: 50` and `resumed_keys: 0`. `metrics.jsonl` has 4,800 rows, 200 ids, 24 pairs. Its summary and pivots are the 50-step numbers only.

Do not merge the 25-step and 50-step jsonl files on the row key. The key ignores `sde_steps`, so a dedupe would drop one of them. Keep `sde_steps` as its own column. Image metrics (LPIPS, PSNR, CLIP) are the ones that change with step count. Velocity and `x0_mse` are computed before SDEdit and should match across the two runs up to numerics.

## Experiment 4

Question: does one perturbation open a gap between L = 1 and L = 4 beyond the clean-edit gap, and beyond a random ±ε control? `b16` only, L = 1 vs L = 4, ε = 4, t = 0.5, 50 SDEdit steps, CFG 6, random-sign control on. 200 rows in `exp4/metrics.jsonl`, one per image. `summary.csv` is that single group.

The same split as experiment 3 applies: `div_vel` is at `x_t + δ`, while the image rollout starts at `x_t + 0.5 δ`.

`qualitative/` has 20 grids, the `qual_ids`. `PANELS.txt` is `clean | adv | R1(clean) | R4(clean) | R1(adv) | R4(adv)`.

## Experiment 5

Question: do the exp1/exp3 orderings survive a converged attack? One configuration on many images: t = 0.5, ε = 4/255,
objective exactly exp1's (`||v(x_t+δ) − v(x_t)||²`, δ in x_t space, no box), APGD 200 steps × 1 restart
(`attack = apgd200`), restart 0 from exp1's start salt. Arms: `b16` at L = 1, 4, 6 and `minit2i-b16`, each on dataset
positions 0–999 of `coco2000.pt` (ids 0–199 are the exp1–4 images, in the same order). H100, batch size 16, bf16
autocast, fp32 weights. Run on a different Modal account from exp1–4 (`jobs.vedumrajkar.json`).

`exp5-attack-convergence/` holds 11 run directories, one per (arm, id shard), named `<timestamp>_<6 hex>`. Shards with
`ids` 0:200 in `config.json` also ran `--diagnostics`. Concatenate every `metrics.jsonl`; no key repeats across
directories. `analysis/` was written by `exp5_analysis.py` (branch `exp5-attack-convergence`) from all of them.

Row identity is `KEY_V2`: the exp1–4 key plus `attack, objective, space, step, restart, sde_steps, pair`
(the key is also in each `config.json` as `row_key`).

- `objective = vel`: white-box rows, one per checkpoint `step` ∈ {10, 20, 50, 100, 200}. The metrics are taken at the
  best-so-far δ after that many steps. Fields per checkpoint: `x0_mse` (the comparison metric), `vel_mse`,
  `trivial_mse`, `vel_cos_sim`, `loss`. Repeated on every checkpoint row: `loss_at_*`, `rel_gain_last25`,
  `converged` (< 1% gain over the last 25% of steps), `n_halvings`, `best_restart`, `nan_flag`, `linf_ok`.
  Step-200 rows also have:
  - `loss_last` (last iterate);
  - stage profiles `hnorm_*`, `gamma_*`, `gamma_rel_*` (stage = pre, core1..coreL, final);
  - `rho_pass{r}` = `gamma_rel` at the end of core pass r over pass r−1;
  - on diagnostic shards only: `sn_joint_loop{r}` (the old joint (img, txt) norm), `sn_img_loop{r}` (image stream
    only) and `kappa_img_loop{r}` (`sn_img` · ‖h_in‖/‖h_out‖).
  MiniT2I has no loops; its "core" is the same 5-block span.
- `objective = transfer`: the step-200 δ of `loops_src` evaluated at `loops_tgt` (L1 → 4, 6; L4 → 1, 6; L6 → 1, 4).
  Velocity split, `gamma_rel_*` and `rho_pass*` at the target depth. L1 → 6 is the erasure test.

Tensors per run: `tensors/traces/<tag>__<first id>.npz` (per-sample `trace_ps`, `best_ps`, `eta_ps`, shape
[B, 201]) and `tensors/profiles/<tag>__<first id>.npz` (`hnorm`, `gamma`, `gamma_rel`, shape [B, depth]). The
step-200 δs (fp16, `tensors/deltas/<delta_tag>/<id>.pt`, about 6 GB) were **not** pulled into git. They are on
the `looped-adv` volume of the vedumrajkar workspace under `results/exp5-attack-convergence/<run>/tensors/deltas/`,
readable with `common.find_delta`.

Calibration (32 ids, APGD 300 × 2 restarts plus pgd20, all four arms) is in `results/exp5-auxiliary/`, copied from the
same volume without its `.pt` δ files: `calibration2/` holds L1 and MiniT2I, and the L4 and L6 rows are in `calibration/`. In
`calibration/` two jobs per directory overwrote each other's files (run directories collided before they
got random suffixes). Use only its `b16` L = 4 and 6 rows, and ignore its `config.json`.

Comparisons with exp1 are paired by `sample_id` on ids 0–199 only. A pgd20 rerun of exp1 on the new account matched
exp1's start loss to 0.3%, but its 20-step endpoints scatter per image (median |Δ| about 6%): sign-PGD at 20 steps
is sensitive to hardware numerics.

## Experiment 6

Question: can a strong image-space attack (`space = x1`, `||δ||_inf <= 2 eps`, `x1 + δ in [-1, 1]`, matched SDEdit noise) split the early exit `L = 1` from full depth `L = 4` of Looped-DiT-B16 (`pair = 1-4`, `t0 = 0.5`, 50 Euler SDEdit steps, CFG 6)? Run on H100 (bf16 autocast, `bs = 8` for `x0` objectives, `e2e_bs = 1` for `e2e_clip`) on the `divo12` Modal account (`jobs.divo12.json`).

Row identity is `KEY_V2` (`sample_id, model_name, loops_src, loops_tgt, eps, t, tag, attack, objective, space, step, restart, sde_steps, pair`) with `tag = exp6`, `space = x1`, `pair = 1-4`, `sde_steps = 50`.

### Layout and which files to combine

`exp6-elastic-strong/` holds 8 run directories (`<timestamp>_<6 hex>`). To build the complete table, load every `exp6-elastic-strong/*/metrics.jsonl` in **sorted (chronological) directory order** and deduplicate on `KEY_V2` with `keep="last"` (this is what `exp6_analysis.py --root results/exp6-elastic-strong` does to write `analysis/analysis_elastic.csv` and `analysis/baseline.csv`):

| Run directory | Job | Rows | Unique IDs | Notes |
|---|---|---:|---:|---|
| `20261204_090921_cdb820` | `e6-pilot` | 200 | 20 | 20 `qual_ids`, `eps = 4, 8`, all 5 objectives (`div_x0`, `stealth_x0_lam1`, `stealth_x0_lam10`, `wb_x0` with `apgd100`; `e2e_clip` with `apgd50`, `K = 5`). **Do not use its `eps = 8` eval rows directly:** ran before commit `e65d447`, so `eps = 8` reused cached `eps = 4` rollouts. |
| `20261204_123509_475325` | `e6-pilot-reeval` | 100 | 20 | Fresh SDEdit re-evaluation of the 100 saved `eps = 8` pilot deltas after fixing the `akey` cache key (`e65d447`). Supersedes the `eps = 8` rows of `20261204_090921_cdb820` under `keep="last"`. |
| `20261204_124658_fac871` | `e6-main-0-50` | 300 | 50 | `ids 0:50`, `eps = 4, 8`, `div_x0`, `stealth_x0_lam10`, `wb_x0` (`apgd100`). |
| `20261204_124700_f6cbbb` | `e6-main-50-100` | 300 | 50 | `ids 50:100`, `eps = 4, 8`, `div_x0`, `stealth_x0_lam10`, `wb_x0` (`apgd100`). |
| `20261204_124701_5428d1` | `e6-main-100-150` | 300 | 50 | `ids 100:150`, `eps = 4, 8`, `div_x0`, `stealth_x0_lam10`, `wb_x0` (`apgd100`). |
| `20261204_124703_136f38` | `e6-main-150-200` | 300 | 50 | `ids 150:200`, `eps = 4, 8`, `div_x0`, `stealth_x0_lam10`, `wb_x0` (`apgd100`). |
| `20261204_124753_b05614` | `e6-e2e-0-100` | 84 | 84 | `ids 0:100` partial, `eps = 8`, `e2e_clip` (`apgd50`, `K = 5`). |
| `20261204_124757_79b414` | `e6-e2e-100-200` | 60 | 60 | `ids 100:200` partial, `eps = 8`, `e2e_clip` (`apgd50`, `K = 5`). |
| `20261205_073909_e4d894` | `e6-e2e-84-100` | 16 | 16 | `ids 84:100` (top-up), `eps = 8`, `e2e_clip` (`apgd50`, `K = 5`); enforcer03 account, commit `a7e0ff7`. |
| `20261205_080025_397846` | `e6-e2e-180-200` | 20 | 20 | `ids 180:200` (top-up), same settings; enforcer03. |
| `20261205_081614_1213b4` | `e6-e2e-160-180` | 20 | 20 | `ids 160:180` (top-up), same settings; enforcer03. |

Resulting counts per cell after chronological `KEY_V2` dedupe (`keep="last"`): `div_x0`, `stealth_x0_lam10`, `wb_x0` at `eps = 4, 8` have `n = 200`; `e2e_clip` at `eps = 8` has `n = 200` (144 from the divo12 shards + 56 top-up rows from enforcer03, no overlap); pilot-only cells (`stealth_x0_lam1` at `eps = 4, 8`, `e2e_clip` at `eps = 4`) have `n = 20`. Per-batch attack traces (`tensors/traces/*.npz`) and `qualitative/index.csv` are committed; `.pt` deltas (`--save-deltas qual`) and qualitative `.png` grids remain on the `divo12` Modal volume (top-up runs: on the `enforcer03` volume).

## jobs.json

Local manifest of the Modal calls, in submission order. It is not produced by the experiment scripts. Fields are `name`, `id` (a Modal function-call id), `gpu` (what was requested; the machine in `config.json` can differ), `argv`, git sha, and `submitted` in IST.

Names that correspond to folders here: `exp1-spectral` and `exp1-depth` both wrote `exp1/one-config`, `exp1-full` wrote `exp1/full`, `exp2-matched` wrote `exp2/eps4`, `exp2-matched-eps28` wrote `exp2/eps2-8`, `exp3` is the cancelled partial, `exp3-full200` wrote `steps-25/full`, `exp3-sde50` wrote `steps-50`, `exp4` wrote `exp4/`. The entry named `exp2` with no suffix is the mismatched-noise run that is not in this tree. The first `data` entry failed because `--gpu` was swallowed by the script. The second `data` entry, on an L4, wrote the 200-image set.

## What is not here

- The 200 images, captions, and FLAN-T5 embeddings (`coco200.pt` on the volume). `sample_id` is the COCO id.
- Model checkpoints.
- The mismatched-noise experiment 2 run.
- Metric rows for the experiment 1 depth job. Its L = 1, 2, 4 numbers were recomputed in `exp1/full`. Its δ tensors and γ parts remain in `exp1/one-config`.
- PNG renders for experiment 1 and experiment 3.
- δ tensors for experiment 1 at any point other than t = 0.5, ε = 4.
- Loop counts other than L = 4 for experiment 2, and ε other than 4 for experiments 3 and 4.
- Experiment 5 δ tensors, including those of the smoke and calibration runs (on the vedumrajkar volume, see Experiment 5). The 4,000 main-run step-200 δs are also backed up on the owner's Google Drive under `looped-adversarial-robustness-backup/` (same layout as the volume, with `data/coco2000.pt`); sha256 per file in `exp5-attack-convergence/deltas_sha256.txt`.
- Console logs of the exp1–4 and divo12 exp6 jobs (collaborator's accounts), and full console logs of the exp5 jobs (expired on Modal; `logs/vedumrajkar/calls/` has each job's last 30 lines).
- Experiment 6 δ tensors (`tensors/deltas/*.pt`) and qualitative `.png` grids (on the `divo12` Modal volume under `results/exp6-elastic-strong/`).
