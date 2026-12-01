# Experiment 3. Transfer across loop counts, at 25 and at 50 steps

Looped-DiT only. PGD builds δ at a source depth Ls in {1, 2, 3, 4}, at t=0.5, ε=4/255, 20 steps. That same δ is scored at target depths Lt in {1, …, 6}. The diagonal is the white-box pair. Lt = 5 and 6 are past the trained depth. 24 pairs, 200 images.

Velocity and `x0_mse` are measured at `x_t + δ`. The image metrics are SDEdit of `clip(x_1 + δ)` from t=0.5, CFG 6, so the integrator starts at `x_t + 0.5 δ`. Tables below use the 50-step run. The 25-step run is the same attack evaluated with a coarser integrator; the last section is that comparison.

The white-box cell is the strongest cell in its row, on `x0_mse` for 86 to 99 percent of images. Extra loops after the source depth make the attack weaker, not stronger. Going shallower than the source also loses the attack. Twenty-five steps and fifty steps agree. The step count is not where the result sits.

## White-box depth

Mean over 200 images, diagonal only.

| Ls = Lt | x0_mse | vel_mse | LPIPS | PSNR | CLIP |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.00301 | 0.0121 | 0.114 | 30.60 | 0.965 |
| 2 | 0.00338 | 0.0130 | 0.129 | 30.08 | 0.963 |
| 3 | 0.00351 | 0.0133 | 0.132 | 30.11 | 0.959 |
| 4 | 0.00343 | 0.0130 | 0.126 | 30.41 | 0.959 |

Paired along the diagonal:

| | mean gap | sem | fraction the deeper one is larger |
|---|---:|---:|---:|
| x0, L2 − L1 | +0.00037 | 0.00018 | 0.62 |
| x0, L3 − L2 | +0.00014 | 0.00012 | 0.60 |
| x0, L4 − L3 | −0.00008 | 0.00014 | 0.49 |
| x0, L4 − L1 | +0.00042 | 0.00016 | 0.72 |
| LPIPS, L4 − L1 | +0.0113 | 0.0046 | 0.61 |

White-box error rises from L=1 to L=3 and stops. L=4 against L=3 is a tie on both `x0_mse` and, within the noise, LPIPS (L4 − L3 is −0.006, sem 0.004, deeper-larger on 45 percent). L=4 against L=1 is a real increase, about 14 percent on `x0_mse` and 0.011 LPIPS. That is the same order as the experiment 1 finding at this one (t, ε): loop count is not an amplifier of the white-box output, past the first extra loop or two.

## Transfer

Mean `x0_mse`. Rows are the source depth, columns the target. The diagonal is the largest entry in every row.

| Ls \\ Lt | 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00301 | 0.00251 | 0.00237 | 0.00231 | 0.00228 | 0.00227 |
| 2 | 0.00260 | 0.00338 | 0.00304 | 0.00289 | 0.00286 | 0.00285 |
| 3 | 0.00234 | 0.00297 | 0.00351 | 0.00330 | 0.00321 | 0.00319 |
| 4 | 0.00214 | 0.00263 | 0.00312 | 0.00343 | 0.00331 | 0.00325 |

Mean LPIPS, same layout.

| Ls \\ Lt | 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.114 | 0.107 | 0.098 | 0.098 | 0.095 | 0.093 |
| 2 | 0.098 | 0.129 | 0.119 | 0.115 | 0.110 | 0.108 |
| 3 | 0.092 | 0.120 | 0.132 | 0.127 | 0.124 | 0.118 |
| 4 | 0.085 | 0.107 | 0.119 | 0.126 | 0.121 | 0.118 |

Mean PSNR. Higher means the two edits are closer, so the diagonal is the lowest entry in the row: the white-box pair is the most changed.

| Ls \\ Lt | 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.60 | 31.41 | 32.09 | 32.35 | 32.51 | 32.66 |
| 2 | 31.41 | 30.08 | 30.76 | 31.26 | 31.55 | 31.69 |
| 3 | 31.96 | 30.59 | 30.11 | 30.56 | 30.83 | 31.00 |
| 4 | 32.30 | 31.12 | 30.55 | 30.41 | 30.63 | 30.80 |

CLIP stays in a band from 0.959 to 0.976. The biggest semantic gap in the table is 0.017. Transfer ratios for CLIP are 1.00 to 1.02, so depth is not rearranging semantics at this budget. The metric that moves is LPIPS and `x0_mse`.

Paired ratio of the target to that image's own white-box value. "Weaker" means smaller `x0_mse` or smaller LPIPS than the diagonal.

| transfer | median x0 ratio | fraction x0 weaker | median LPIPS ratio | fraction LPIPS weaker |
|---|---:|---:|---:|---:|
| L1 → L6 | 0.76 | 0.95 | 0.82 | 0.69 |
| L2 → L6 | 0.86 | 0.93 | 0.83 | 0.70 |
| L3 → L6 | 0.90 | 0.93 | 0.88 | 0.71 |
| L4 → L6 | 0.95 | 0.86 | 0.94 | 0.62 |
| L4 → L1 | 0.59 | 0.99 | 0.63 | 0.87 |
| L3 → L1 | 0.64 | 0.99 | 0.66 | 0.88 |
| L2 → L1 | 0.77 | 0.99 | 0.77 | 0.81 |

Two directions, both losing:

- Deeper than the source. An attack built at L=1 keeps 76 percent of its `x0` error at L=6, and it is weaker on 95 percent of images. An attack built at the trained depth keeps 95 percent at L=6. The fade is real and it gets smaller as the source approaches the training depth. Past-training targets (5 and 6) sit on that same gentle slope. They do not blow up.
- Shallower than the source. An attack built at L=4 retains 59 percent of its `x0` error at L=1, and it is weaker on 99 percent of images. A deep attack does not fully land on the early exit.

H2's picture was a matrix that decays to the right. The `x0` matrix does decay to the right, modestly, and it also decays to the left. H1's picture was a strong attack everywhere, getting worse with depth. The diagonal is only mildly increasing up to L=3, and every off-diagonal step reduces the error. The output behaves like a depth-specific attack with partial transfer, not like an instability that compounds.

`vel_mse` has the same shape as `x0_mse` (diagonal 0.0121, 0.0130, 0.0133, 0.0130; L1's row falls to 0.0097 by L=6). At t=0.5 and ε=4, about 30 percent of `vel_mse` is the input-blind term from experiment 1, so the `x0` table is the one to quote.

## 25 steps against 50

The 25-step result is 32 images in `steps-25/partial/metrics.jsonl` plus 168 in `steps-25/full/metrics.jsonl`. No id is in both. The 50-step folder is a separate run of all 200, not a resume. `sde_steps` is not part of the row identity, so the two jsonl files have to be kept apart on purpose.

Paired on all 4,800 rows (200 images × 24 pairs):

| metric | mean, 25 − 50 | maximum absolute gap | correlation |
|---|---:|---:|---:|
| vel_mse | +0.00003 | 0.043 | 0.976 |
| x0_mse | +0.00001 | 0.012 | 0.980 |
| LPIPS | −0.0011 | 0.221 | 0.975 |
| PSNR | +0.080 | 8.3 | 0.987 |
| CLIP | +0.0002 | 0.094 | 0.947 |

The mean shift in LPIPS is a thousandth. On the cells that matter, the paired 50 minus 25 LPIPS difference has a standard error of 0.0006 to 0.0015 and a mean inside that error: +0.0005 on the L=1 diagonal, −0.0001 on the L=4 diagonal, +0.0012 for L1→L6. A single image can move by 0.2 LPIPS between the two integrators. The average, and the transfer shape, do not.

Velocity was recomputed by each job, and it still correlates at 0.98 with a mean shift of 3×10⁻⁵ against values near 0.01. The step count is not confounding the attack. Quoting either run's `x0` matrix is fine. Quote the 50-step LPIPS matrix when the claim is about the method's 50-step edit, and expect the 25-step means to match it to about 0.001.

## What this does not say

The image metrics see half the δ that the velocity metrics see, because the edit re-noises `x_1 + δ` at t=0.5. A small LPIPS next to a larger `x0_mse` is partly that split, which is shared by every cell, so it does not create the diagonal peak or the fade. It does mean the LPIPS column is a lower-perturbation view of the same δ.

There is no ε sweep here. Experiment 2 is the ε sweep, at L=4 only, with a different loss (expectation over time, δ on the clean image). The δ in this experiment is the single-time velocity attack at the source depth.
