# Experiment 1. Velocity fragility and where the gain sits

White-box PGD, re-solved at every cell: both models, L in {1, 2, 3, 4, 6}, t in {0.2, 0.5, 0.8}, ε in {2, 4, 8}/255, 20 steps, 20 power iterations. 54 cells, 200 images each. L=1 is 17 block applications, the same count as MiniT2I. L=4 is the trained depth (32). L=6 is past training (42). The two cells that live only in `exp1/one-config/metrics.jsonl` are included: `b16` at L=6, t=0.5, ε=4, and MiniT2I at t=0.5, ε=4.

The core Jacobian expands on every pass. That expansion does not accumulate into the predicted image. At the operating point the method cares about (t=0.5, ε=4), `x0_mse` is 0.0032 to 0.0036 for L=1, L=6 and MiniT2I alike. Most of the hidden-state gain appears in the six unshared post blocks, which the stacked model has too.

## Output error is flat in L

`x0_mse`, mean over 200 images. This is the network's change in `x̂_1`, with the input-blind piece removed.

| | t=0.2, ε=2 | ε=4 | ε=8 | t=0.5, ε=2 | ε=4 | ε=8 | t=0.8, ε=2 | ε=4 | ε=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| b16 L=1 | 0.0117 | 0.0341 | 0.1142 | 0.00116 | 0.00317 | 0.00689 | 0.00028 | 0.00078 | 0.00179 |
| b16 L=2 | 0.0121 | 0.0325 | 0.1051 | 0.00132 | 0.00342 | 0.00717 | 0.00027 | 0.00055 | 0.00188 |
| b16 L=3 | 0.0114 | 0.0303 | 0.1021 | 0.00144 | 0.00330 | 0.00708 | 0.00027 | 0.00061 | 0.00135 |
| b16 L=4 | 0.0111 | 0.0295 | 0.0965 | 0.00143 | 0.00359 | 0.00744 | 0.00025 | 0.00063 | 0.00161 |
| b16 L=6 | 0.0106 | 0.0287 | 0.0977 | 0.00148 | 0.00346 | 0.00912 | 0.00026 | 0.00053 | 0.00143 |
| MiniT2I | 0.0132 | 0.0353 | 0.1009 | 0.00135 | 0.00356 | 0.00811 | 0.00060 | 0.00132 | 0.00237 |

Paired on the same 200 ids, at ε=4:

| t | L6 − L1 | sem | fraction L6 > L1 | L6 − MiniT2I | sem | fraction L6 > MiniT2I |
|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | −0.00541 | 0.00068 | 0.28 | −0.00657 | 0.00074 | 0.23 |
| 0.5 | +0.00029 | 0.00017 | 0.62 | −0.00010 | 0.00018 | 0.55 |
| 0.8 | −0.00024 | 0.00011 | 0.71 | −0.00079 | 0.00017 | 0.55 |

At t=0.2, extra loops lower the white-box `x0` error. L=6 beats L=1 on that direction for 64 to 72 percent of images across the three budgets, and L=6 is below MiniT2I. The one cell that goes the other way against the stacked model is L=1 at t=0.2, ε=8: L=1 minus MiniT2I is +0.0133 (sem 0.0019), and L=1 is worse on 69 percent of images. L=6 at that same cell is back level with MiniT2I (−0.0032, sem 0.0023).

At t=0.5 the L=6 minus L=1 gap is positive and small: about 10 percent of a 0.003 error at ε=4, and it is 0.00029 against a standard error of 0.00017. L=6 against MiniT2I at ε=4 is a tie (−0.00010, sem 0.00018). At ε=8 the L=6 minus L=1 gap is larger in absolute terms (+0.0022, sem 0.0009) and L=6 is above L=1 on 70 percent of images, still the same order as MiniT2I.

At t=0.8 the mean is the wrong summary. For L=1, ε=4 the mean `x0_mse` is 0.00078 and the median is 0.00008. A few images dominate the mean. The median paired gap L6 − L1 is about +0.00004 while the mean gap is negative. The typical image barely moves, at every loop count. MiniT2I's mean is higher because of that same tail.

Doubling ε does not quadruple `x0_mse`, which is what a linear response would do. At L=6, t=0.5 the means are 0.00148, 0.00346, 0.00912, ratios 2.35 and 2.63 per doubling. At t=0.2 the ratios are 2.7 and 3.4. The map compresses larger attacks. The same compression shows up in γ, below.

## Velocity cosine stays near 1, and late-t vel_mse is mostly trivial

`vel_cos_sim` is between 0.984 and 0.999 in every cell (the low end is ε=8). The attack rescales the velocity. It does not rotate it.

Median of `trivial_mse / vel_mse`:

| | ε=2 | ε=4 | ε=8 |
|---|---:|---:|---:|
| t=0.2 | 0.02 | 0.03 | 0.04 |
| t=0.5 | 0.16–0.23 | 0.28–0.35 | 0.49–0.56 |
| t=0.8 | 0.78–0.91 | 0.91–0.96 | 0.96–0.97 |

The range in a cell is across L and MiniT2I; they agree. At t=0.8, `vel_mse` is almost entirely the `δ / (1−t)` term that any function of the input would pay. A comparison of models on `vel_mse` at t=0.8 is a comparison of how large a δ PGD found, which is the budget.

## The core Jacobian is expansive, and it repeats across runs

Median `sn_loop` for an L=6 forward. Pass r of that forward is the same number as a run that stopped at L=r: the maximum relative difference on the matched images is 0. The three ε values store the same spectral numbers (maximum absolute difference 0), because the Jacobian is taken at the clean state. One L=6 curve per t is the whole table. Bracketed ranges are the 10th and 90th percentile.

| pass | t=0.2 | t=0.5 | t=0.8 |
|---|---:|---:|---:|
| 1 | 251 [158, 351] | 283 [210, 371] | 326 [242, 486] |
| 2 | 76 [58, 109] | 75 [56, 113] | 69 [51, 108] |
| 3 | 66 [46, 96] | 56 [38, 84] | 41 [33, 57] |
| 4 | 56 [40, 85] | 43 [32, 66] | 30 [24, 46] |
| 5 | 49 [36, 75] | 37 [27, 56] | 25 [20, 36] |
| 6 | 44 [31, 65] | 33 [24, 50] | 22 [17, 32] |
| MiniT2I, the same 5-block span, one pass | 115 [69, 194] | 69 [47, 105] | 45 [33, 76] |

Nothing is below 1. The 10th percentile of the last pass at the cleanest time is 17. H2's spectral prediction (a contractive core) does not occur.

The norm falls across passes, by about 6× from pass 1 to pass 6 at t=0.2 and about 15× at t=0.8. Pass 1 itself is larger at later t. MiniT2I's single span sits between Looped-DiT's pass 1 and pass 2, and it falls with t. These are different weights: Looped-DiT's core uses XSA and was trained with deep supervision.

Power iteration settled. At L=1, t=0.2 the 5-iteration estimate is 251.6 against a 20-iteration estimate of 255.0, and the relative change on the last iteration is 0.0002. The brief's warning that 5 iterations can land 11 percent low came from the tiny test model. On B16 the 20-iteration estimate is about 1 percent above the 5-iteration one.

`spectral_norm_est` averages the passes, so it hides the drop. At L=6, t=0.5 that average mixes a pass at 283 with a pass at 33.

## γ rises through the core, then jumps in the post blocks

γ(ℓ) = ||h^ℓ(x_t+δ) − h^ℓ(x_t)||₂ / ||δ||₂, one value per block application. On all 200 images of every t=0.5, ε=4 profile, the maximum is the last layer, so `gamma_max` in the jsonl is `gamma_final`.

Median γ at the end of each stage, t=0.5, ε=4. "Core r" is the last of the five blocks in pass r. "Final" is the last post block. The post stack is six blocks in every row.

| | pre | core 1 | core 2 | core 3 | core 4 | core 5 | core 6 | final |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| L=1 | 67 | 108 | | | | | | 785 |
| L=4 | 62 | 92 | 125 | 151 | 177 | | | 820 |
| L=6 | 62 | 90 | 118 | 140 | 160 | 175 | 190 | 858 |
| MiniT2I | 31 | 104 | | | | | | 570 |

Inside the L=6 core, the pass-to-pass median ratios are 1.40, 1.28, 1.18, 1.12, 1.10, 1.08. The gain rises on 99 to 100 percent of images at every pass, and the rise gets smaller. The six post blocks then multiply that gain by 4.44 (190 to 858). At L=1 the post ratio is 7.3, and at L=4 it is 5.0. MiniT2I's last six blocks multiply by 5.7. The absolute jump from the end of the core span to the output is about 670 for every Looped-DiT depth and 450 for MiniT2I. The loop adds a slow climb. The unshared tail adds the level.

This is a much smaller realized gain than the Jacobian suggests. A spectral norm of 283 would multiply a worst-case hidden error by 283 in one pass. The pixel-space δ that PGD found is multiplied by about 1.4 on the first pass and about 1.1 on the later ones. The top singular direction is not the direction this attack produces. σ_max says the core can amplify. γ says this attack's error is only mildly amplified per pass.

γ also falls as the attack gets larger, which is the same compression as the sub-quadratic `x0_mse`. Median final γ for L=6:

| | ε=2 | ε=4 | ε=8 |
|---|---:|---:|---:|
| t=0.2 | 1970 | 1558 | 1321 |
| t=0.5 | 1214 | 858 | 562 |
| t=0.8 | 530 | 352 | 223 |

Later t, smaller gain. The pre-block gain at t=0.8, ε=8 is 32, against 124 at t=0.2, ε=2.

The stage values above are for the δ optimized at that depth, so the L=1 and L=6 curves are different attacks. The spectral numbers match across depths because they are taken at the clean state. γ does not, and should not.

## Reading against the two hypotheses

| Signal the method listed | What the 200 images do |
|---|---|
| σ_max of the core above 1, and growing with passes | Above 1 everywhere. The smallest 10th percentile is 17. It falls across passes, from ~280 to ~30 at t=0.5. |
| γ climbs at every core pass | It does, on essentially every image, by a shrinking factor (1.4 then 1.08). The large jump is the post blocks. |
| vel / x0 error grows with L | At t=0.2 it shrinks with L. At t=0.5 it is flat to about 10 percent. At t=0.8 the typical image is near zero at every L. |
| Looped worse than stacked at equal ε | At t=0.5, ε=4, L=6 and MiniT2I tie. L=6 is lower than MiniT2I at t=0.2. |

H1 holds for the Jacobian and, weakly, for γ inside the core. It does not hold for the quantity the attack was written to move. H2 holds for none of the spectral measurements. The output looking flat is what H2 hoped for, and it happens while every core pass is strongly expansive. The mechanism is that this δ is far from the top singular vector, the per-pass realized gain shrinks toward 1, and the head is compressive in ε.

## How to recompute

Concatenate `exp1/full/metrics.jsonl` and `exp1/one-config/metrics.jsonl`. Identity is `(sample_id, model_name, loops_src, t, eps)`. That gives 10,800 rows, 54 groups, 200 each, no duplicate keys. `exp1/full/summary.csv` already averaged all 54; `exp1/one-config/summary.csv` is only the two spectral cells. `exp1/one-config/config.json` describes a different job than the metrics beside it.

Layer curves are `exp1/full/tensors/gamma.npz`. All 54 tags are there at 200 ids, including the two cells whose metric rows are in `one-config`, because the merge scanned both runs. Do not add `one-config/tensors/gamma.npz` on top. A tag's array is `{tag}/gamma` with shape `[200, depth]`. Depth is 17, 22, 27, 32, 42 at L=1, 2, 3, 4, 6. Index 5 is the end of the 6-block pre; index `5 + 5r` is the end of core pass r; the last index is the end of the 6-block post.
