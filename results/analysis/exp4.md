# Experiment 4. Early exit against full depth

Looped-DiT only, one cell: push L=1 and L=4 apart. PGD maximizes ||v^(1) − v^(4)||² at t=0.5, ε=4/255, 20 steps, both exits from one forward. The reported image gap is LPIPS, PSNR and CLIP between the L=1 edit and the L=4 edit, each a 50-step CFG-6 SDEdit from t=0.5. Three conditions on the same 200 images: the clean photograph, the adversarial δ, and a random ±ε control of the same L∞ budget. `exp4/metrics.jsonl` is 200 rows, one per image.

The attack does open the gap, on 91.5 percent of images, and the random control does not. The velocity disagreement grows by a median factor of 5.5. The image gap grows by 0.040 LPIPS, on top of a clean gap that is already 0.216. Early-exit disagreement is a real attack surface at this budget. It is a small one next to the disagreement the two depths have with no attack at all.

## The three conditions

Mean, median in parentheses.

| | clean, D(x) | random ±ε | adversarial δ |
|---|---:|---:|---:|
| LPIPS between L=1 and L=4 | 0.216 (0.210) | 0.216 (0.211) | 0.255 (0.255) |
| PSNR between L=1 and L=4 | 27.04 (27.00) | 27.03 (27.01) | 25.84 (25.85) |
| CLIP between L=1 and L=4 | 0.926 (0.937) | 0.926 (0.936) | 0.914 (0.928) |
| mean (v¹ − v⁴)² | 0.00294 (0.00257) | | 0.0180 (0.0143) |

The random row matching the clean row is the check that "any perturbation of this size" is not the cause. Paired, random minus clean LPIPS is +0.00002 (sem 0.00039). The median absolute difference is 0.0018, and 87 percent of images stay inside 0.005. PSNR and CLIP match the same way (27.031 vs 27.038, 0.9263 vs 0.9264).

## The attack against those baselines

| paired difference | mean | sem | median | fraction the attack is more different |
|---|---:|---:|---:|---:|
| LPIPS, attack − clean | +0.0398 | 0.0030 | +0.0318 | 0.915 |
| LPIPS, attack − random | +0.0398 | 0.0030 | +0.0312 | 0.915 |
| PSNR, attack − clean | −1.196 | 0.046 | −1.127 | 0.980 |
| CLIP, attack − clean | −0.0127 | 0.0020 | −0.0077 | 0.700 |
| velocity MSE, attack − clean | +0.0151 | 0.0010 | +0.0115 | 1.000 |

LPIPS rises on 183 of 200 images, and on 180 of 200 it is above both the clean gap and the random gap. The jump exceeds 0.01 on 82 percent, 0.02 on 70 percent, and 0.05 on 28 percent. The median jump is 16 percent of that image's own clean gap (mean 23 percent, pulled by images whose clean gap is small). PSNR falls by 1.2 dB, and the attacked pair is the lower-PSNR pair on 98 percent of images. CLIP moves less: a mean drop of 0.013 and a median drop of 0.008, with the attacked pair less similar on 70 percent of images. The 10th percentile of attacked CLIP is 0.849 against 0.873 clean, so the lower tail does move, and the center barely does.

Velocity disagreement increases on all 200 images. The ratio of attacked to clean has median 5.47, mean 7.60, 10th percentile 4.03 and 90th percentile 9.74. The objective that was optimized is the one that moved.

## Why the image gap is the smaller of the two results

The loss sees both exits at `x_t + δ`. The edits are SDEdit of `clip(x_1 + δ)`, re-noised at t=0.5, so their first state is `x_t + 0.5 δ`. The 5.5× velocity ratio and the 0.040 LPIPS jump are two perturbations, the second at half the amplitude, and the second also has to survive 50 Euler steps and CFG. The image number is the one the method defines as the disagreement score D(x). It is not a failed copy of the velocity number.

Read against the method's bar ("a large jump means early-exit inference is a new attack surface"):

- The jump is distinguishable from the random control by a wide margin. That part of the claim holds.
- The jump is about a sixth of the gap the two exits already have on clean images. Someone comparing an L=1 edit to an L=4 edit is looking at 0.216 LPIPS before any adversary. The attack adds 0.040.
- This is ε=4 only, and only the pair (1, 4). Experiment 3 says an attack built at one depth is only partially felt at the other, which is the same geometry: L=1 and L=4 are different maps, so a loss that pushes them apart can succeed in velocity while the decoded images, each integrated on their own, stay in the neighborhood of their clean edits.

The 20 qualitative grids are `exp4/qualitative/`, panel order `clean | adv | R1(clean) | R4(clean) | R1(adv) | R4(adv)`. They are the designated preview ids, not the full 200.
