# Experiments: record of everything run, with the numbers

Looped-DiT-B16 (`sensenova/Looped-DiT-B16`, weight-tied core) against MiniT2I-B16 (stacked), under adversarial
perturbations. This file is the consolidated record: what each experiment was, the exact numbers it produced on
Modal, and what follows from them. Framing for the paper comes later; this is the evidence base.

Every number below was recomputed on 2026-12-04 from the per-image rows in `results/` (not copied from earlier
writeups). Where an earlier writeup or report said something different, §9 lists the correction.

**Contents:** §0 setup · §1 summary · §2–§7 experiments 1–6 · §8 cross-checks · §9 corrections and known issues ·
§10 hypothesis scoreboard · §11 compute · §12 open items.

---

## 0. Common setup

| | |
|---|---|
| Models | `b16` = Looped-DiT-B16: 6 pre blocks, a 5-block core reused L times, 6 post blocks; trained at L = 4 with deep supervision and XSA. Depth (block applications) is 17, 22, 27, 32, 42 at L = 1, 2, 3, 4, 6. `minit2i-b16` = MiniT2I-B16, stacked, 17 blocks, run through the same code path with L = 1 and no XSA. L = 1 has the same depth as MiniT2I. |
| Flow | x_t = t·x1 + (1−t)·2n, t ∈ [0, 1], x1 the image in [−1, 1]. Velocity v = (x̂1 − x_t)/(1−t). |
| Data | COCO val2017 at 512², FLAN-T5-Large caption embeddings. exp1–4: `coco200.pt` (200 pairs, seed 42). exp5–6: `coco2000.pt`, whose first 200 positions are exactly `coco200.pt`, so ids 0–199 pair with exp1–4. |
| Budget ε | Stored as a fraction of the [0, 1] scale: 2, 4, 8 mean 2/255, 4/255, 8/255. The L∞ radius in model units ([−1, 1]) is 2ε. |
| Main metric | `x0_mse` = mean((x̂1(x_t+δ) − x̂1(x_t))²): the change in the network's predicted clean image. `vel_mse` also contains `trivial_mse` = mean(δ²)/(1−t)², which a network that ignores its input still pays, so models are compared on `x0_mse`. |
| Edit metrics | SDEdit from t0 = 0.5, 50 Euler steps, CFG 6, same noise for clean and attacked edits. LPIPS (AlexNet), PSNR (peak-to-peak 2), CLIP image cosine (`openai/clip-vit-base-patch16`). |
| Statistics | Paired by `sample_id`. "sem" is the standard error of the paired difference; z = mean/sem; "frac" is the fraction of images where the first term is larger. |

Branches and data:

| Exp | Code branch | Results (on `main`) | Modal account |
|---|---|---|---|
| 1 | `exp1-velocity-amp` | `results/exp1/` | collaborator (`results/jobs.json`) |
| 2 | `exp2-sdedit-disruption` | `results/exp2/` | collaborator |
| 3 | `exp3-cross-loop-transfer` | `results/exp3/` | collaborator |
| 4 | `exp4-elastic-divergence` | `results/exp4/` | collaborator |
| 5 | `exp5-attack-convergence` | `results/exp5-attack-convergence/` | vedumrajkar (`results/jobs.vedumrajkar.json`) |
| 6 | `exp6-elastic-strong` | `results/exp6-elastic-strong/` | divo12 (`results/jobs.divo12.json`); e2e top-up on enforcer03 (`results/jobs.enforcer03.json`) |

exp5's benchmark, smoke and calibration runs are in `results/exp5-auxiliary/` (rows and traces; δ tensors stay on the
volume). Job logs are in `results/logs/` (see its README): full console logs for the enforcer03 jobs, and the exit
code, GPU, wall time and last 30 output lines of every vedumrajkar job. No logs exist in the repo for the
collaborator's accounts (exp1–4, and exp6 apart from the top-up).

How to combine the raw files of each run is in `results/AGENTS.md`. The per-experiment readings of exp1–4 by the
collaborator are in `results/analysis/exp{1..4}.md`; their numbers were all re-derived here and agree.

---

## 1. Summary

| Exp | Question | Attack | n | Status | One-line result |
|---|---|---|---|---|---|
| 1 | Does velocity error grow with L? Where does the gain sit? | sign-PGD 20 steps | 200 × 54 cells | **Magnitudes superseded by exp5.** Spectral and γ readouts still valid. | Under a weak attack: `x0_mse` roughly flat in L, looped ≈ stacked at t = 0.5. Core Jacobian norm ≫ 1 on every pass but falls with passes. |
| 2 | Does the attack disrupt SDEdit? | EoT sign-PGD 20 | 200 × 6 | Weak attack, so lower bound | Looped L4 edit moves more than MiniT2I in LPIPS (+0.02) and CLIP; tie in PSNR. |
| 3 | Do attacks transfer across L? | sign-PGD 20 | 200 × 24 pairs | Weak attack; shape confirmed by exp5 | White-box diagonal is the strongest cell; partial transfer in both directions. |
| 4 | Can one δ split L = 1 from L = 4? | sign-PGD 20 on v¹ − v⁴ | 200 | Superseded by exp6 | +0.040 LPIPS over the clean gap of 0.216; random control does nothing. |
| 5 | Do the orderings survive a converged attack? | APGD 200 | 1000 × 4 arms | **Main result** | Looped is 51–74% more vulnerable than stacked; L4/L6 are +13–15% over L1 and tie each other; per-pass gain is ≈1.02. |
| 6 | Can a strong image-space attack split the exits, stealthily? | APGD 100 (x̂ objectives), APGD 50 (e2e) | 200 | done; stealth only at two λ | Split reaches +0.128 LPIPS at ε = 8, only +0.023 beyond a plain white-box attack; stealth fails. |

---

## 2. Experiment 1: velocity fragility and where the gain sits

**Question.** Does a white-box attack on the velocity get stronger as the loop count L grows, and does the core
amplify (σ > 1, γ rising per pass) or contract?

**Design.** Loss ‖v(x_t+δ) − v(x_t)‖², δ in x_t space, sign-PGD 20 steps, α = 2ε/10 in model units, uniform random
start. Both models; L ∈ {1, 2, 3, 4, 6}; t ∈ {0.2, 0.5, 0.8}; ε ∈ {2, 4, 8}; 54 cells × 200 images = 10,800 rows,
no duplicate keys. Per-pass core spectral norm by 20-step power iteration (JVP/VJP, joint image+text stream).
Hidden-state gain γ(ℓ) = ‖h^ℓ(x_t+δ) − h^ℓ(x_t)‖ / ‖δ‖. A100, bs 4, commit `4313ebc`, 2026-11-30.

**Data.** `exp1/full/metrics.jsonl` plus `exp1/one-config/metrics.jsonl` (the latter holds the two cells
b16 L6 and MiniT2I at t = 0.5, ε = 4).

### Results

Mean `x0_mse`, 200 images per cell:

| | t=0.2 ε2 | ε4 | ε8 | t=0.5 ε2 | ε4 | ε8 | t=0.8 ε2 | ε4 | ε8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 0.01166 | 0.03413 | 0.11424 | 0.00116 | 0.00317 | 0.00689 | 0.00028 | 0.00078 | 0.00179 |
| L2 | 0.01210 | 0.03253 | 0.10510 | 0.00132 | 0.00342 | 0.00717 | 0.00027 | 0.00055 | 0.00188 |
| L3 | 0.01144 | 0.03027 | 0.10209 | 0.00144 | 0.00330 | 0.00708 | 0.00027 | 0.00061 | 0.00135 |
| L4 | 0.01111 | 0.02946 | 0.09646 | 0.00143 | 0.00359 | 0.00744 | 0.00025 | 0.00063 | 0.00161 |
| L6 | 0.01064 | 0.02872 | 0.09775 | 0.00148 | 0.00346 | 0.00912 | 0.00026 | 0.00053 | 0.00143 |
| MiniT2I | 0.01324 | 0.03530 | 0.10092 | 0.00135 | 0.00356 | 0.00811 | 0.00060 | 0.00132 | 0.00237 |

Paired contrasts at ε = 4 (mean, sem, z, frac):

| t | L4 − L1 | L6 − L1 | L1 − Mini | L4 − Mini | L6 − Mini |
|---|---|---|---|---|---|
| 0.2 | −0.00467, 0.00058, z −8.0, 0.27 | −0.00541, 0.00068, z −8.0, 0.29 | −0.00117, 0.00059, z −2.0, 0.43 | −0.00584, 0.00069, z −8.4, 0.26 | −0.00657, 0.00074, z −8.9, 0.24 |
| 0.5 | +0.00042, 0.00017, z +2.5, 0.68 | +0.00029, 0.00017, z +1.7, 0.63 | −0.00039, 0.00021, z −1.9, 0.35 | +0.00002, 0.00020, z +0.1, 0.53 | −0.00010, 0.00018, z −0.5, 0.55 |
| 0.8 | −0.00014, 0.00014, z −1.0, 0.66 | −0.00024, 0.00011, z −2.2, 0.71 | −0.00055, 0.00020, z −2.7, 0.33 | −0.00069, 0.00020, z −3.4, 0.48 | −0.00079, 0.00017, z −4.6, 0.55 |

Other cells worth quoting: at t = 0.2, ε = 8, L1 − Mini = +0.01333 (sem 0.00190, z +7.0, frac 0.70); at t = 0.5,
ε = 2, L6 − L1 = +0.00032 (z +6.5, frac 0.77); at t = 0.5, ε = 8, L6 − L1 = +0.00222 (z +2.4, frac 0.71).
At t = 0.8 the mean is dominated by a few images (L1, ε = 4: mean 0.00078, median 0.00008).

Median core spectral norm per pass, from the L = 6 forward (joint image+text stream; identical across ε because it is
taken at the clean state; pass r of an L = 6 forward equals a run stopped at L = r):

| pass | t=0.2 | t=0.5 | t=0.8 |
|---|---:|---:|---:|
| 1 | 251 | 283 | 326 |
| 2 | 76 | 75 | 69 |
| 3 | 65 | 56 | 41 |
| 4 | 56 | 43 | 30 |
| 5 | 49 | 37 | 25 |
| 6 | 44 | 33 | 22 |
| MiniT2I, same 5-block span | 115 | 69 | 45 |

Median γ at the end of each stage, t = 0.5, ε = 4 (from `results/analysis/exp1.md`, tensors in
`exp1/full/tensors/gamma.npz`):

| | pre | core 1 | core 2 | core 3 | core 4 | core 5 | core 6 | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L1 | 67 | 108 | | | | | | 785 |
| L4 | 62 | 92 | 125 | 151 | 177 | | | 820 |
| L6 | 62 | 90 | 118 | 140 | 160 | 175 | 190 | 858 |
| MiniT2I | 31 | 104 | | | | | | 570 |

L6 pass-to-pass γ ratios: 1.40, 1.28, 1.18, 1.12, 1.10, 1.08; the six post blocks then multiply by 4.4.
Per-image `vel_cos_sim` stays in [0.896, 1.000] across all cells: the attack rescales the velocity rather than
rotating it. Doubling ε multiplies `x0_mse` by 1.8–3.4 across cells, not 4 (sub-quadratic response).

### Conclusions

- The core Jacobian norm is above 1 on every pass, at every t, on every image (H2's contractive core does not
  occur), but it falls about 6–15× from pass 1 to pass 6.
- The realised per-pass gain of the attack (γ ratio 1.1–1.4) is far below σ (33–283): the attack is not aligned with
  the top singular direction.
- Under this attack, `x0_mse` at t = 0.5 is roughly flat in L and looped ≈ stacked. **Both magnitude statements are
  superseded by exp5**: this attack reached only 9% (looped) and 15% (MiniT2I) of the converged damage on the same
  images (§6). The relative depth effect at t = 0.5, ε = 4 (L4 − L1 = +13%) does survive in exp5; the looped-vs-
  stacked tie does not.
- t = 0.2 (extra loops *reduce* error) and t = 0.8 (mostly input-blind) have not been re-run with a converged
  attack; their direction is unconfirmed.

---

## 3. Experiment 2: SDEdit disruption under an EoT attack

**Question.** Does a perturbation of the image disrupt the SDEdit output, and is the looped model more disrupted?

**Design.** δ on the clean image x1; loss ⅓ Σ_{t ∈ {0.3, 0.5, 0.7}} ‖v(t(x1+δ) + (1−t)2n) − v(x_t)‖², same noise n as
the edit (`attack_knows_noise: true`); sign-PGD 20 steps. Looped at L = 4 only, and MiniT2I. ε ∈ {2, 4, 8}. Edit:
t0 = 0.5, 50 Euler steps, CFG 6. Metrics compare the clean edit with the attacked edit. 6 cells × 200 images.

**Data.** `exp2/eps4` and `exp2/eps2-8` (read both).

### Results

| | L4 ε2 | L4 ε4 | L4 ε8 | Mini ε2 | Mini ε4 | Mini ε8 |
|---|---:|---:|---:|---:|---:|---:|
| LPIPS (clean edit vs adv edit) | 0.0680 | 0.0889 | 0.1173 | 0.0474 | 0.0672 | 0.0979 |
| PSNR | 35.09 | 33.37 | 31.69 | 34.73 | 33.05 | 31.01 |
| CLIP | 0.9783 | 0.9734 | 0.9647 | 0.9866 | 0.9810 | 0.9735 |
| input PSNR | 42.87 | 36.68 | 30.54 | 42.79 | 36.66 | 30.59 |
| clean edit vs photo, LPIPS | 0.3249 | 0.3249 | 0.3249 | 0.3967 | 0.3967 | 0.3967 |

Looped L4 − MiniT2I, paired:

| ε | LPIPS | CLIP | PSNR |
|---|---|---|---|
| 2 | +0.0206 (sem 0.0041), looped worse on 0.72 | −0.0083 (0.0018), looped worse on 0.70 | +0.36 (0.31), 0.51 |
| 4 | +0.0216 (0.0054), 0.68 | −0.0076 (0.0019), 0.74 | +0.32 (0.33), 0.47 |
| 8 | +0.0194 (0.0067), 0.61 | −0.0088 (0.0021), 0.67 | +0.68 (0.32), 0.56 |

### Conclusions

- Both edits change with ε, sublinearly: LPIPS × 1.72 (looped) and × 2.06 (MiniT2I) for a 4× budget.
- The looped edit moves more in LPIPS and CLIP by a margin that does not grow with ε; PSNR does not separate them.
- Under this weak attack the edit change is small next to how far the clean edit already is from the photo.
  exp6's white-box `wb_x0` arm measures the same quantity for the looped model at L = 4 under a much stronger
  attack: LPIPS 0.273 at ε = 4 and 0.704 at ε = 8, versus 0.089 and 0.117 here (different objective, same edit
  settings; §8). So exp2's magnitudes are strong underestimates.
- No converged rerun of the looped-vs-stacked edit comparison exists yet (exp6 has no MiniT2I arm).
- An earlier exp2 run with mismatched noise exists only on the collaborator's volume and is not used.

---

## 4. Experiment 3: transfer across loop counts

**Question.** Does an attack built at source depth Ls still work at target depth Lt?

**Design.** b16 only, loss as in exp1 at t = 0.5, ε = 4, sign-PGD 20. Ls ∈ {1, 2, 3, 4}, Lt ∈ {1, …, 6}: 24 pairs × 200
images. `x0_mse` at x_t + δ; SDEdit of clip(x1 + δ) from t0 = 0.5, so the edit sees x_t + 0.5δ. Runs at 50 steps
(`exp3/steps-50`, used below) and 25 steps (`steps-25/partial` + `steps-25/full`).

### Results (50 steps)

Mean `x0_mse` (rows Ls, columns Lt):

| Ls \ Lt | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | **0.00301** | 0.00251 | 0.00237 | 0.00231 | 0.00228 | 0.00227 |
| 2 | 0.00260 | **0.00338** | 0.00304 | 0.00289 | 0.00286 | 0.00285 |
| 3 | 0.00234 | 0.00297 | **0.00351** | 0.00330 | 0.00321 | 0.00319 |
| 4 | 0.00214 | 0.00263 | 0.00312 | **0.00343** | 0.00331 | 0.00325 |

Mean LPIPS:

| Ls \ Lt | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | **0.114** | 0.107 | 0.098 | 0.098 | 0.095 | 0.093 |
| 2 | 0.098 | **0.129** | 0.119 | 0.115 | 0.110 | 0.108 |
| 3 | 0.092 | 0.120 | **0.132** | 0.127 | 0.124 | 0.118 |
| 4 | 0.085 | 0.107 | 0.119 | 0.126 | 0.121 | 0.118 |

CLIP spans 0.959–0.976 across the whole table.

Per-image retention (transfer value / that image's white-box value at the source depth):

| transfer | median x0 ratio | frac x0 weaker | median LPIPS ratio | frac LPIPS weaker |
|---|---:|---:|---:|---:|
| L1 → L4 | 0.78 | 0.95 | 0.83 | 0.69 |
| L1 → L6 | 0.76 | 0.95 | 0.82 | 0.69 |
| L2 → L6 | 0.86 | 0.93 | 0.83 | 0.70 |
| L3 → L6 | 0.90 | 0.93 | 0.88 | 0.71 |
| L4 → L6 | 0.95 | 0.86 | 0.94 | 0.62 |
| L2 → L1 | 0.77 | 0.99 | 0.77 | 0.81 |
| L3 → L1 | 0.64 | 0.99 | 0.66 | 0.88 |
| L4 → L1 | 0.59 | 0.99 | 0.63 | 0.87 |

Diagonal contrasts: L4 − L1 `x0_mse` +0.00042 (sem 0.00016, frac 0.72), LPIPS +0.0113 (sem 0.0046, frac 0.61);
L4 − L3 `x0_mse` −0.00008 (sem 0.00014). 25 vs 50 steps, paired over 4,800 rows: mean LPIPS difference −0.0011,
correlation 0.975; `x0_mse` correlation 0.980.

### Conclusions

- The white-box cell is the strongest in every row; transfer is partial in both directions and degrades gently
  past the trained depth (Lt = 5, 6), with no blow-up.
- Under this weak attack, transfer from L1 to deeper targets keeps 76–78% of `x0_mse`; exp5's converged attack keeps
  86–87% (§6), so the converged attack transfers *better*, not worse.
- The SDEdit step count (25 vs 50) does not change the result.

---

## 5. Experiment 4: early exit vs full depth (weak attack)

**Question.** Can one perturbation make the L = 1 and L = 4 edits disagree beyond their clean disagreement and beyond
a random ±ε control?

**Design.** b16; loss ‖v¹(x_t+δ) − v⁴(x_t+δ)‖² at t = 0.5, ε = 4, δ in x_t space, sign-PGD 20. Edit as exp2 from
clip(x1 + δ) (the edit sees 0.5δ). Conditions: clean, random ±2ε signs, adversarial. 200 images.

### Results

| L1 vs L4 | clean | random ±ε | adversarial |
|---|---:|---:|---:|
| LPIPS | 0.2155 | 0.2155 | 0.2553 |
| PSNR | 27.04 | 27.03 | 25.84 |
| CLIP | 0.9264 | 0.9263 | 0.914 |
| mean (v¹ − v⁴)² | 0.00294 | | 0.0180 |

Adversarial − clean LPIPS +0.0398 (sem 0.0029), larger on 91.5% of images; random − clean +0.00002. PSNR −1.196
(sem 0.046). Velocity disagreement rises on 200/200 images, median ratio 5.47.

### Conclusions

- The attack opens a gap the random control does not, but it is small (+0.040) next to the clean gap (0.216).
- Superseded by exp6, which puts δ on the image so the edit sees the full δ, uses APGD and x̂ objectives, and adds
  ε = 8 and baselines.

---

## 6. Experiment 5: converged attack on 1000 images (main result)

**Question.** Do the exp1/exp3 conclusions survive an attack that has converged?

**Design.** One configuration: t = 0.5, ε = 4, exp1's objective and δ space exactly (‖v(x_t+δ) − v(x_t)‖², δ in x_t,
no box), exp1's start salt. APGD (Croce & Hein schedule, initial step 2× the radius, momentum 0.75, step halving with
restart from best, best-so-far δ returned), 200 steps, 1 restart; metrics at the best-so-far δ after
10, 20, 50, 100, 200 steps. Arms b16 L = 1, 4, 6 and MiniT2I on positions 0–999 of `coco2000.pt`. Forward-only
readouts on the step-200 δ: transfer to the other depths, stage-wise relative gain, pass ratios ρ_r, and on ids
0–199 the per-pass spectral norms of the joint stream, the image stream only (σ_img), and the scale-free
κ = σ_img · ‖h_in‖ / ‖h_out‖. H100 (two L6 shards ran on H200), bs 16, bf16 autocast, fp32 weights.
26,000 rows (20,000 white-box, 6,000 transfer), no duplicate keys, no NaN, all within the L∞ bound.

**Choice of T.** Calibration on 32 ids with APGD 300 × 2 restarts (`results/exp5-auxiliary/calibration2/`
for L1 and MiniT2I, `results/exp5-auxiliary/calibration/` for L4 and L6): mean `x0_mse` reached at each step as a fraction of
step 300:

| step | L1 | L4 | L6 | Mini |
|---:|---:|---:|---:|---:|
| 20 | 0.705 | 0.502 | 0.460 | 0.621 |
| 50 | 0.875 | 0.737 | 0.739 | 0.899 |
| 100 | 0.922 | 0.848 | 0.867 | 0.959 |
| 200 | 0.980 | 0.941 | 0.947 | 0.991 |

Fraction converged at step 300 (< 1% gain over the last 25%): L1 0.94, L4 0.72, L6 0.66, Mini 0.94. On these 32 ids
the L4 − L1 and L6 − L1 contrasts became significant from step 100 (z +2.6 each) and grew to step 300 (z +3.7, +3.5).
T = 200 on 1000 images was chosen for budget.

### Results

Mean `x0_mse` at the best-so-far δ (n = 1000 per arm):

| step | L1 | L4 | L6 | MiniT2I |
|---:|---:|---:|---:|---:|
| 10 | 0.01196 | 0.01158 | 0.01249 | 0.00969 |
| 20 | 0.02262 | 0.02064 | 0.02112 | 0.01486 |
| 50 | 0.03127 | 0.03243 | 0.03237 | 0.02009 |
| 100 | 0.03343 | 0.03670 | 0.03687 | 0.02211 |
| 200 | **0.03426** | **0.03888** | **0.03933** | **0.02265** |

Step 200, other fields:

| | L1 | L4 | L6 | MiniT2I |
|---|---:|---:|---:|---:|
| `x0_mse` median | 0.03960 | 0.04275 | 0.04153 | 0.02312 |
| `vel_mse` mean | 0.13067 | 0.14784 | 0.14867 | 0.08342 |
| `trivial_mse` mean | 0.00393 | 0.00387 | 0.00385 | 0.00393 |
| `vel_cos_sim` mean | 0.985 | 0.983 | 0.983 | 0.990 |
| fraction converged | 0.934 | 0.697 | 0.637 | 0.943 |
| mean step halvings | 7.19 | 7.26 | 7.33 | 6.72 |

Paired contrasts on `x0_mse` (mean, sem, z, frac first > second, relative to the second arm's mean):

| contrast | step 20 | step 100 | step 200 |
|---|---|---|---|
| L4 − L1 | −0.00198, 0.00054, z −3.7, 0.45 | +0.00327, 0.00064, z +5.1, 0.71 | **+0.00463, 0.00066, z +7.1, 0.76, +13.5%** |
| L6 − L1 | −0.00150, 0.00056, z −2.7, 0.46 | +0.00344, 0.00066, z +5.2, 0.66 | **+0.00507, 0.00066, z +7.6, 0.72, +14.8%** |
| L6 − L4 | +0.00048, 0.00050, z +1.0, 0.50 | +0.00017, 0.00057, z +0.3, 0.48 | **+0.00044, 0.00059, z +0.8, 0.53, +1.1%** |
| L1 − Mini | +0.00775, 0.00050, z +15.6, 0.67 | +0.01132, 0.00059, z +19.2, 0.75 | **+0.01161, 0.00060, z +19.4, 0.76, +51.3%** |
| L4 − Mini | +0.00578, 0.00046, z +12.4, 0.65 | +0.01459, 0.00061, z +23.9, 0.79 | **+0.01624, 0.00062, z +26.2, 0.81, +71.7%** |
| L6 − Mini | +0.00625, 0.00046, z +13.6, 0.68 | +0.01475, 0.00058, z +25.6, 0.82 | **+0.01668, 0.00058, z +28.5, 0.84, +73.6%** |

All steps are in `results/exp5-attack-convergence/analysis/analysis_convergence.csv` (L6 − L4 is computed here,
not in that file).

Transfer of the step-200 δ (n = 1000 each):

| src → tgt | mean `x0_mse` | median per-image retention | ratio of means | frac weaker than white-box at tgt |
|---|---:|---:|---:|---:|
| L1 → L4 | 0.0317 | 0.874 | 0.816 | 0.817 |
| L1 → L6 | 0.0311 | 0.864 | 0.792 | 0.807 |
| L4 → L1 | 0.0281 | 0.839 | 0.819 | 0.818 |
| L4 → L6 | 0.0369 | 0.967 | 0.938 | 0.780 |
| L6 → L1 | 0.0272 | 0.833 | 0.793 | 0.799 |
| L6 → L4 | 0.0365 | 0.957 | 0.939 | 0.821 |

Median pass ratio ρ_r = γ_rel(end of core pass r) / γ_rel(end of the previous stage), white-box at step 200 (ρ_1 is
core pass 1 over the pre blocks):

| | ρ1 | ρ2 | ρ3 | ρ4 | ρ5 | ρ6 |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 0.988 | | | | | |
| L4 | 0.984 | 1.046 | 1.032 | 1.026 | | |
| L6 | 0.983 | 1.049 | 1.034 | 1.026 | 1.022 | 1.019 |
| MiniT2I (same 5-block span) | 1.850 | | | | | |
| L1 δ run at L6 (erasure test) | 0.988 | 1.043 | 1.017 | 1.010 | 1.008 | 1.007 |

Median per-pass spectral norms on ids 0–199 (taken at the clean state, so equal across arms of the same model):

| pass | σ_joint | σ_img | κ_img |
|---:|---:|---:|---:|
| 1 | 283.2 | 37.4 | 35.2 |
| 2 | 75.3 | 36.0 | 34.6 |
| 3 | 56.1 | 30.9 | 29.9 |
| 4 | 43.2 | 25.6 | 24.7 |
| 5 | 37.1 | 21.3 | 20.7 |
| 6 | 32.5 | 19.2 | 18.7 |
| MiniT2I span | 69.0 | 60.2 | 47.8 |

**Comparison with exp1 on the same 200 images** (t = 0.5, ε = 4; exp1 sign-PGD 20 vs exp5 APGD 200):

| arm | exp1 `x0_mse` | exp5 `x0_mse` | exp1 / exp5 (ratio of means) | median per-image ratio |
|---|---:|---:|---:|---:|
| L1 | 0.00317 | 0.03448 | 0.092 | 0.075 |
| L4 | 0.00359 | 0.03905 | 0.092 | 0.082 |
| L6 | 0.00346 | 0.03989 | 0.087 | 0.079 |
| MiniT2I | 0.00356 | 0.02352 | 0.151 | 0.125 |

| contrast on ids 0–199 | exp1 | exp5 |
|---|---|---|
| L4 − L1 | +0.00042, z +2.5 (+13%) | +0.00457, z +3.2 (+13.2%) |
| L6 − L1 | +0.00029, z +1.7 (+9%) | +0.00541, z +3.8 (+15.7%) |
| L1 − Mini | −0.00039, z −1.9 (−11%) | +0.01096, z +7.9 (+46.6%) |
| L4 − Mini | +0.00002, z +0.1 (+1%) | +0.01553, z +10.8 (+66.0%) |
| L6 − Mini | −0.00010, z −0.5 (−3%) | +0.01637, z +12.3 (+69.6%) |

Reproduction check: a pgd20 rerun of exp1 on the new account (calibration, 32 ids × 4 arms) matched exp1's start
loss to at most 0.51% (mean 0.08%), but the 20-step endpoint differs per image by a median of 6.7%: sign-PGD at
20 steps is sensitive to hardware numerics.

### Conclusions

1. **The looped model is much more vulnerable than the stacked one at every depth**: +51% at L1, +72% at L4, +74% at
   L6, z 19–28, worse on 76–84% of images. Most of the gap is already present at L1, which has MiniT2I's depth, so
   it is mainly a property of the looped model's weights/training, not of the number of loops. Looped and stacked
   differ in training recipe, deep supervision and XSA, so this is not attributable to weight-tying alone.
2. **Loops add a moderate, saturating increase**: L4 and L6 are 13.5% and 14.8% above L1 (z ≈ 7); L6 vs L4 is a tie
   (+1.1%, z 0.8). Running past the trained depth adds nothing.
3. **Per-pass dynamics are near-neutral**: after a slight dip in pass 1 (×0.98), each pass multiplies the relative
   perturbation by ×1.02–1.05. An L1 attack run through five more passes is neither erased nor amplified
   (ρ 1.007–1.043). H2 (contraction) is not supported; H1 holds only as this weak, saturating effect.
4. **Spectral norms do not predict realised vulnerability.** The joint-stream σ ≈ 283 of exp1 is mostly the text
   stream; σ_img ≈ 37 and κ ≈ 35 fall to ≈ 19 by pass 6, all far above the realised ≈ 1.02 per pass. MiniT2I has
   the larger σ_img (60) and is the less vulnerable model.
5. **Attacks transfer across depths**: 96–97% median retention between L4 and L6, 83–87% between L1 and deeper.
   Choosing the exit at random would lower attack strength by at most about 15%.
6. **exp1's weak attack** reached 9% (looped) and 15% (MiniT2I) of the converged damage. It recovered the depth
   effect (+13% L4 vs L1) but missed the looped-vs-stacked gap entirely (tie vs +66–70%).
7. **Attack strength changes orderings mid-trajectory**: at APGD step 20, L1 is above L4 and L6 (z −3.7, −2.7); the
   orderings settle from step 100 on. Comparisons of robustness across depth need converged attacks.

**Caveats.** One operating point (t = 0.5, ε = 4). L4 and L6 are only 64–70% converged at step 200 and calibration
showed their lead over L1 still growing to step 300, so the depth gaps are lower bounds. Not normalised by each
model's clean prediction error. Velocity-level only (edit-level effect not measured for these δs; the δs are saved
on the vedumrajkar volume).

---

## 7. Experiment 6: strong elastic attack on the image (early exit vs full depth)

**Question.** Can a strong image-space perturbation split the early exit L = 1 from the full depth L = 4, and can it
do so stealthily (break the early exit while leaving full depth intact)?

**Design.** δ on x1 with ‖δ‖∞ ≤ 2ε and x1 + δ ∈ [−1, 1]; x_t(δ) = t(x1 + δ) + (1−t)2n with the same noise as the edit,
so the attack sees exactly what the edit sees (exp4 saw 0.5δ). x̂ objectives averaged over t ∈ {0.3, 0.5, 0.7};
both exits from one forward:

| objective | loss | attack |
|---|---|---|
| `div_x0` | ‖x̂¹(δ) − x̂⁴(δ)‖² | APGD 100 |
| `stealth_x0_lam<k>` | ‖x̂¹(δ) − x̂¹(0)‖² − k‖x̂⁴(δ) − x̂⁴(0)‖² | APGD 100 |
| `wb_x0` (baseline) | ‖x̂⁴(δ) − x̂⁴(0)‖²: plain white-box attack on L = 4 | APGD 100 |
| `e2e_clip` | 1 − cos(CLIP(R¹), CLIP(R⁴)) through 5-step differentiable CFG SDEdit rollouts | APGD 50 |

Evaluation: 50-step CFG-6 SDEdit from t0 = 0.5 for both exits under clean, adversarial and random ±2ε inputs.
`delta_ab` = LPIPS(R¹(adv), R⁴(adv)) − LPIPS(R¹(clean), R⁴(clean)); "self" = each exit's adv edit vs its own clean
edit. H100, bf16 autocast, bs 8 (x̂ objectives), 1 image at a time (e2e); commit `e65d447` (pilot attacks: `cbb3b81`); run by the
collaborator on the divo12 account, 2026-12-04. The last 56 `e2e_clip` ε = 8 images were run on the enforcer03 account on
2026-12-05 with the same code and command (commit `a7e0ff7`, clean tree; its exp6 code is identical to `e65d447`).

**Data.** 11 run directories in `results/exp6-elastic-strong/`, combined by `exp6_analysis.py` (chronological
`KEY_V2` dedupe, keep last) into `analysis/analysis_elastic.csv` and `analysis/baseline.csv`; regenerating them
gives no diff. 1,700 rows, all finite, all within the L∞ bound and the pixel box. Cells: `div_x0`,
`stealth_x0_lam10`, `wb_x0` at ε 4 and 8 on ids 0–199 (n = 200); `e2e_clip` at ε 8 on ids 0–199 (n = 200, see
below); pilot-only cells on the 20 qualitative ids: `stealth_x0_lam1` at ε 4 and 8, `e2e_clip` at ε 4.

**`e2e_clip` at ε = 8 was completed in two stages.** The collaborator's two shards (`e6-e2e-0-100`, `e6-e2e-100-200`,
150-minute limit each) stopped on their time guard after 144 images (dataset positions 0–83 and 100–159; attack 84.5
and 117.9 s/image). The missing 56 (positions 84–99 and 160–199) were run on 2026-12-05 as three H100 shards
(`--ids 84:100`, `160:180`, `180:200`; attack 100–104 s/image; run dirs `20261205_*`). The two stages agree: delta_ab
0.0514 (sem 0.0041) on the first 144 and 0.0498 (0.0090) on the 56. The 56 are easier images for the x̂ attacks
(`div_x0` ε = 8 delta_ab 0.108 vs 0.136 on the 144, z 1.8; `wb_x0` 0.099 vs 0.108), so the n = 200 cell is the right
comparison; all ε = 8 cells now share the same 200 ids.
The pilot's original ε = 8 evaluations were made with a bug (§9) and are superseded by a re-evaluation of the same
saved δs.

### Results

Clean L1-vs-L4 disagreement (no attack, ids 0–199): LPIPS 0.2157, CLIP 0.9262, PSNR 27.04.

| objective | ε | n | delta_ab mean (sem) | adv − random LPIPS | frac delta_ab > 0.1 | CLIP(R¹, R⁴) adv | L1 self LPIPS | L4 self LPIPS | frac converged |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| div_x0 | 4 | 200 | +0.0497 (0.0050) | +0.0494 | 0.125 | 0.914 | 0.136 | 0.139 | 0.200 |
| div_x0 | 8 | 200 | **+0.1280 (0.0076)** | +0.1267 | 0.485 | 0.893 | 0.285 | 0.302 | 0.005 |
| wb_x0 | 4 | 200 | +0.0525 (0.0059) | +0.0522 | 0.165 | 0.914 | 0.194 | 0.273 | 0.510 |
| wb_x0 | 8 | 200 | +0.1052 (0.0063) | +0.1039 | 0.500 | 0.903 | 0.605 | 0.704 | 0.770 |
| stealth λ=10 | 4 | 200 | −0.0000 (0.0006) | −0.0003 | 0.000 | 0.926 | 0.008 | 0.009 | 0.005 |
| stealth λ=10 | 8 | 200 | +0.0004 (0.0007) | −0.0009 | 0.000 | 0.925 | 0.014 | 0.014 | 0.000 |
| stealth λ=1 | 4 | 20 | +0.0716 (0.0195) | +0.0693 | 0.350 | 0.901 | 0.248 | 0.125 | 0.250 |
| stealth λ=1 | 8 | 20 | +0.1445 (0.0269) | +0.1409 | 0.650 | 0.888 | 0.442 | 0.236 | 0.000 |
| e2e_clip | 4 | 20 | +0.0310 (0.0069) | +0.0287 | 0.000 | 0.722 | 0.119 | 0.111 | 0.000 |
| e2e_clip | 8 | 200 | +0.0510 (0.0039) | +0.0497 | 0.135 | 0.569 | 0.197 | 0.194 | 0.000 |

Pre-registered stealth criterion (L1 self LPIPS > 0.2 and L4 self LPIPS < 0.05) is met on 0–1.0% of images in
every cell (div_x0 ε 4: 0.5%; e2e_clip ε 8: 1.0%; all others 0%). For e2e_clip at ε = 8: CLIP(R¹, R⁴) adv − random = −0.357 (sem 0.011), CLIP < 0.85 on 95.5% of images.

Against the white-box baseline (paired, same ε, same ids; `analysis/baseline.csv`):

| objective | ε | n | LPIPS(R¹,R⁴) − wb (sem) | frac above wb | L1 self − wb | L4 self − wb |
|---|---:|---:|---|---:|---:|---:|
| div_x0 | 4 | 200 | −0.0028 (0.0058) | 0.50 | −0.058 | −0.134 |
| div_x0 | 8 | 200 | +0.0228 (0.0087) | 0.54 | −0.320 | −0.402 |
| stealth λ=10 | 4 | 200 | −0.0525 (0.0058) | 0.19 | −0.186 | −0.264 |
| stealth λ=10 | 8 | 200 | −0.1048 (0.0063) | 0.12 | −0.591 | −0.690 |
| stealth λ=1 | 4 | 20 | −0.0264 (0.0354) | 0.45 | +0.036 | −0.223 |
| stealth λ=1 | 8 | 20 | +0.0519 (0.0226) | 0.70 | −0.222 | −0.502 |
| e2e_clip | 4 | 20 | −0.0670 (0.0327) | 0.30 | −0.093 | −0.237 |
| e2e_clip | 8 | 200 | −0.0542 (0.0061) | 0.25 | −0.408 | −0.510 |

### Conclusions

1. **The two exits can be pushed apart, but barely beyond generic damage.** `div_x0` raises the L1-vs-L4 LPIPS by
   +0.128 at ε = 8 (+0.050 at ε = 4), but a plain white-box attack on L = 4 raises it by +0.105 (+0.052). The
   divergence objective adds only +0.023 (z 2.6, ahead on 54% of images) at ε = 8 and nothing at ε = 4. What it
   does buy is efficiency: the same split with less than half the self-damage (0.29 vs 0.65).
2. **A random perturbation of the same size never moves the split** (adv − random ≈ delta_ab in every cell), so the
   split comes from the attack.
3. **Stealth was not achieved.** λ = 10 suppresses the attack entirely (self-damage 0.01, no split). λ = 1 is
   asymmetric as intended (L1 damaged about twice as much as L4: 0.44 vs 0.24 at ε = 8) but L4 still changes
   visibly; the stealth criterion is met on 0% of images. λ between 1 and 10 is untested, and λ = 1 has only 20 images.
4. **The exits are strongly coupled**: a white-box attack on L4 damages the L1 edit by 71% (ε = 4) and 86% (ε = 8) of
   its L4 damage, consistent with exp5's transfer.
5. **The end-to-end CLIP attack is evaluated with the CLIP model it optimised against**, so its large CLIP drop
   (0.57) is partly the attack fooling the metric. On LPIPS, which it does not optimise, it is weaker than `div_x0`
   (+0.051 at ε = 8, against +0.128 for `div_x0` on the same 200 ids).
6. **Edit-level damage under a strong attack is large**: the white-box L4 edit moves by LPIPS 0.273 (ε = 4) and
   0.704 (ε = 8), against exp2's 0.089 and 0.117 under the weak EoT attack.

**Caveats.** One pair (1-4), one t0 (0.5), two ε values. APGD 100 is far from converged on the x̂ objectives
(0.5–77% of images converged, depending on the cell), so all effects are lower bounds. No MiniT2I arm. The
e2e attack used 5 Euler steps inside the loss versus 50 in the evaluation.

---

## 8. Cross-experiment consistency checks

| check | values | verdict |
|---|---|---|
| Clean L1-vs-L4 edit gap, exp4 vs exp6 (same 200 ids, same edit) | LPIPS 0.2155 vs 0.2157; PSNR 27.04 vs 27.04; CLIP 0.9264 vs 0.9262 | consistent (independent runs, different accounts) |
| exp1 ids 0–199 as a subset of exp5 | exp5 contrasts on those 200 ids agree in sign and size with the 1000-id result (L4 − L1 +13.2% vs +13.5%) | consistent |
| pgd20 reproduction of exp1 on new hardware/account | start loss within 0.51%; 20-step endpoint median per-image difference 6.7% | reproducible in mean, noisy per image |
| exp3 vs exp5 transfer L1 → L6 | 0.76 (weak) vs 0.86 (converged) median retention | same direction; stronger attack transfers more |
| exp2 vs exp6 white-box edit damage at L4 | LPIPS 0.089 / 0.117 vs 0.273 / 0.704 (ε 4 / 8) | different objectives; exp2 is a large underestimate |
| exp6 pilot vs main on overlapping ε = 4 rows (60) | LPIPS(R¹,R⁴) correlation 0.99, max abs difference 0.048 | consistent (batch composition only) |

---

## 9. Corrections and known issues

- **Correction to an earlier verbal summary.** It was said that "exp1's 20-step attack reversed the depth
  ordering". That is wrong. The reversal (L1 above L4/L6, z −3.7/−2.7) is at **APGD step 20 inside exp5**. exp1's
  sign-PGD 20 already had L4 above L1 by +13% (z +2.5), the same relative effect as exp5. What exp1 got wrong is the
  absolute magnitude (9–15% of converged) and the looped-vs-stacked comparison (tie vs +66–70%).
- **Correction:** exp1's attack reached 9% (looped) / 15% (MiniT2I) of the converged damage by ratio of means
  (7.5–12.5% by median per-image ratio), not "6–12%".
- **Bug found and fixed in exp6 (`e65d447`, by the collaborator).** The cache of adversarial edits did not include ε,
  so in the pilot the ε = 8 rows reused ε = 4 edits (attack losses were correct). Re-evaluating the saved δs moved
  pilot ε = 8 LPIPS(R¹,R⁴) from 0.266 to 0.305 and L1 self-damage from 0.148 to 0.350. Every main and e2e run
  used the fixed code; the analysis uses only corrected rows.
- **Provenance gap.** The exp6 re-evaluation run (`20261204_123509_475325`) was produced by `exp6_reeval_eps8.py`
  (job `e6-pilot-reeval` in `jobs.divo12.json`), which is not committed. Its `config.json` records the commit and the pilot run it re-evaluated.
- **exp5 calibration directory `results/exp5-auxiliary/calibration/`** has two jobs per directory that
  overwrote each other's files (run directories collided before they got random suffixes). Only its L4 and L6 rows
  are used.
- **exp1 `one-config/config.json`** describes a different job than the metrics beside it (see `results/AGENTS.md`).
- **exp2 mismatched-noise run** exists only on the collaborator's volume and is not used.

---

## 10. Hypothesis scoreboard

| Hypothesis / question | Evidence | Status |
|---|---|---|
| H1: the loop amplifies perturbations (more loops, more fragile) | exp5: +13.5% / +14.8% at L4 / L6 vs L1, saturating; ρ ≈ 1.02–1.05 per pass | Weakly supported; not compounding |
| H2: deep supervision makes the loop contractive / self-correcting | σ > 1 on every pass (exp1, exp5); no ρ < 1 after pass 1; L1 δ not erased by 5 more passes | Not supported |
| σ_max of the core predicts vulnerability | σ_img 37 → 19, κ 35 → 19 vs realised ≈ 1.02; MiniT2I has the higher σ_img and is less vulnerable | Not supported |
| Looped is more vulnerable than stacked | exp5: +51–74%, z 19–28 (exp1's tie was a weak-attack artefact) | Supported; confounded by training differences |
| Attacks transfer across depths / early exit is not a defence | exp5: 83–97% retention; exp6: white-box L4 attack damages L1 at 71–86% | Supported |
| Early exit is a separate attack surface (exits can be split) | exp6: split only +0.023 beyond white-box at ε = 8; stealth fails | Not supported at tested λ, ε |
| Weak attacks mislead robustness comparisons | exp1 vs exp5 looped-vs-stacked; exp5 mid-trajectory orderings | Supported |

---

## 11. Compute

| | GPU | where | spend |
|---|---|---|---|
| exp1–4 | A100 40/80 GB, bs 4 | collaborator's account, 2026-11-30 | not recorded in the repo |
| exp5 incl. data prep, benchmark, smoke, calibration | H100 (2 shards on H200), bs 16 | vedumrajkar, 2026-12-04 | $26.03 billed by Modal for the `looped-adv` app on Dec 3–4 (`modal billing report`); `infra/submit.py status` estimates $21.99 because it leaves out image builds, failed or cancelled jobs and container start-up |
| exp6 | H100 | divo12, 2026-12-04 | not recorded in the repo (12 jobs in `jobs.divo12.json`) |
| exp6 e2e top-up (56 images) + warmup | H100 (warmup T4) | enforcer03, 2026-12-05 | $7.60 metered by Modal for deployed apps on the account (covered by free credit); `submit.py status` estimates $6.68 (`jobs.enforcer03.json`). Dataset copied byte-for-byte from the vedumrajkar volume (sha256 `e91db1a4…`) |

Peak VRAM: exp5 20–36 GB at bs 16; exp6 ≈ 49 GB for x̂ objectives at bs 8, ≈ 6 GB for e2e at 1 image.

---

## 12. Open items (not yet run)

- Converged runs at other operating points (t = 0.2, ε = 8), since exp1 suggests t changes the picture.
- Edit-level (SDEdit) evaluation of the saved exp5 δs, to link `x0_mse` to edit damage; MiniT2I arm for edits.
- Normalising vulnerability by each model's clean prediction error.
- Replication on a second looped checkpoint (B/32).
- exp6: stealth λ ∈ (1, 10); other pairs (2-4, 3-4); an independent scorer for `e2e_clip`; longer x̂ attacks.
- Commit the exp6 re-evaluation script `exp6_reeval_eps8.py`.

---

## 13. Data availability (checked 2026-12-05 against `origin/main`)

**Per-image rows: complete for every experiment.** Each experiment uses the same 200 COCO images (exp5 adds ids
200–999), and its `sample_id`s equal the first 200 ids of `coco2000.pt`. No row has a non-finite metric.

| Exp | Rows | Cells × images | Per-image fields |
|---|---:|---|---|
| 1 | 10,800 (`full` + `one-config` jsonl) | 54 × 200 | `x0_mse`, `vel_mse`, `trivial_mse`, `vel_cos_sim`, γ, spectral norms, loss, norms |
| 2 | 1,200 | 6 × 200 | LPIPS, PSNR, CLIP, `input_psnr`, `rec_lpips`, loss |
| 3 | 4,800 (25-step) + 4,800 (50-step) | 24 pairs × 200 each | `x0_mse`, `vel_mse`, LPIPS, PSNR, CLIP |
| 4 | 200 | 1 × 200 | LPIPS / PSNR / CLIP for adv, clean and random; `div_vel` adv and clean |
| 5 | 26,000 | 4 arms × 1000 × 5 checkpoints + 6,000 transfer | see §6 |
| 6 | 1,700 raw | main cells 200, pilot-only cells 20 | see §7 |

Post hoc analyses (statistics, paired tests, cross-experiment pairing by `sample_id`, bootstraps) need nothing beyond
the repo. exp1 also has per-layer γ, per-pass spectral norms and the PGD trace for every cell and image
(`tensors/gamma_parts/`).

**Saved perturbations (δ), needed for new measurements on the same attacks:**

| Exp | δ saved | Where |
|---|---|---|
| 1 | t = 0.5, ε = 4 only: L1, L2, L3, L4, L6, MiniT2I × 200 (1,800 fp16 files; all finite, all within 2ε) | repo, `results/exp1/*/tensors/deltas/` |
| 2, 3, 4 | none (the scripts did not save δ); exp2 and exp4 have PNG grids for the 20 `qual_ids` | re-running the attack is the only way |
| 5 | step-200 δ for every arm and image: L1, L4, L6, MiniT2I × 1000 (4,000 fp16 files, ≈6 GB) | vedumrajkar volume; backup on Google Drive (below) |
| 6 | 20 `qual_ids` only (`--save-deltas qual`), plus PNG grids | divo12 volume only (collaborator) |

**Backups outside Modal.** Google Drive folder `looped-adversarial-robustness-backup/` (owner's account):
`data/coco2000.pt` (sha256 `e91db1a44a7ce6e1f2c158d3d67bb6f6b7e570b88c1f0303c830dcaa0c349218`) and
`exp5-attack-convergence/<run>/tensors/deltas/`, the same layout as the volume. Per-file sha256 values are in
`results/exp5-attack-convergence/deltas_sha256.txt`.

**Only the collaborator can supply:** `exp6_reeval_eps8.py` (§9); the exp6 qualitative δ and PNGs on divo12; job logs
or return records for `jobs.json` (exp1–4) and `jobs.divo12.json` (exp6).
