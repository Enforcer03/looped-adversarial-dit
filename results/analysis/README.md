# Analysis

Reading of the finished 200-image audit. The question in `docs/METHOD.md` is whether Looped-DiT's reused core amplifies a small attack (H1) or contracts it (H2). Each file below is one experiment. Numbers are means over the 200 COCO ids unless a row says median, and paired differences are on the same image.

| File | Question | What was joined |
|---|---|---|
| [exp1.md](exp1.md) | Does the velocity error grow with loop count, and where does the hidden-state gain sit? | `exp1/full/metrics.jsonl` plus the two cells that exist only in `exp1/one-config/metrics.jsonl`. 54 cells, 10,800 rows, no duplicate keys. |
| [exp2.md](exp2.md) | Does an expectation-over-time attack change the SDEdit, and does that change grow with ε? | `exp2/eps4` and `exp2/eps2-8`. Matched noise. 6 cells. |
| [exp3.md](exp3.md) | Does an attack built at one depth transfer, and do 25 vs 50 SDEdit steps change that? | 25-step = `steps-25/partial` (32 ids) plus `steps-25/full` (168 ids), overlap 0. 50-step = `steps-50` (200 ids). |
| [exp4.md](exp4.md) | Can one perturbation push the L=1 and L=4 edits apart, beyond the clean gap and beyond a random ±ε control? | `exp4/metrics.jsonl`, 200 rows. |

Shared facts, so the other files do not repeat them:

- Images are the 200-pair `coco200` set, seed 42, 512². Models are `b16` (Looped-DiT-B16, trained at L=4) and `minit2i-b16`. MiniT2I has no loop count.
- `eps` in the files is the fraction of the `[0, 1]` pixel scale. 2, 4 and 8 mean `2/255`, `4/255`, `8/255`. The box in model units (`[-1, 1]`) is `2 * eps`. PSNR uses peak-to-peak 2.
- Compare networks with `x0_mse`. `vel_mse` contains `trivial_mse = mean(δ²) / (1−t)²`, which a network that ignores its input still pays.
- `spectral_norm_est` is the mean of the per-pass core norms. The per-pass numbers are `sn_loop1` … `sn_loop6`.
- Experiment 3 and experiment 4 measure velocity at `x_t + δ` and then run SDEdit from `clip(x_1 + δ)` re-noised at t = 0.5, so the integrator's first state is `x_t + 0.5 δ`. LPIPS, PSNR and CLIP are that smaller perturbation.
- The mismatched-noise experiment 2 run is not in this tree and is not used here.

`exp1/full/summary.csv` already contains the two one-config cells. `exp3/steps-25/full/summary.csv` already contains the 32 partial images. The writeups recompute from the per-image rows so a later reader can see medians, paired win rates, and the standard error of a paired difference (written "sem").
