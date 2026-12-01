# Experiment 2. SDEdit under an expectation-over-time attack

Both models, Looped-DiT at its trained depth L=4 only, SDEdit from t=0.5 with 50 Euler steps and CFG 6. The perturbation is 20-step PGD on the clean image, with the loss averaged over t in {0.3, 0.5, 0.7}, and the attack uses the same noise as the edit. ε is 2, 4 and 8 over 255. Six cells, 200 images each, from `exp2/eps4` and `exp2/eps2-8`.

Raising ε does change the edit, on both models, and the change is sublinear in the budget. Looped-DiT's edit moves a bit more in LPIPS and CLIP than MiniT2I's, by a gap that does not grow with ε. On PSNR the two models are tied, and at ε=8 the looped edit actually moves less in pixels. Neither model's attack comes close to the distance the clean edit already sits from the photograph.

## What each budget does

Mean, with the median in parentheses. LPIPS and CLIP compare the clean edit to the attacked edit. PSNR does too, so lower PSNR is a bigger change. `input_psnr` compares the photograph to the perturbed photograph. `rec_lpips` compares the clean edit to the photograph and does not depend on ε.

| | Looped L=4, ε=2 | ε=4 | ε=8 | MiniT2I, ε=2 | ε=4 | ε=8 |
|---|---:|---:|---:|---:|---:|---:|
| LPIPS | 0.068 (0.052) | 0.089 (0.070) | 0.117 (0.096) | 0.047 (0.033) | 0.067 (0.050) | 0.098 (0.074) |
| PSNR | 35.09 (34.21) | 33.37 (32.66) | 31.69 (31.00) | 34.73 (34.66) | 33.05 (33.17) | 31.01 (31.05) |
| CLIP | 0.978 (0.987) | 0.973 (0.981) | 0.965 (0.975) | 0.987 (0.993) | 0.981 (0.990) | 0.973 (0.984) |
| input PSNR | 42.87 | 36.68 | 30.54 | 42.79 | 36.66 | 30.59 |
| clean-edit LPIPS | 0.325 | 0.325 | 0.325 | 0.397 | 0.397 | 0.397 |

The input PSNR drops by 6.2 dB and then 6.1 dB. A doubling of ε is 6.02 dB if the perturbation energy scales with ε², so the delivered δ does scale with the budget. A fully saturated ±ε field on `[0, 1]` would land at 42.1, 36.1 and 30.1 dB. The measured inputs are about 0.6 dB cleaner than that, because not every pixel sits on the bound. The two models receive the same size of input: mean absolute input-PSNR difference is 0.40, 0.31 and 0.27 dB.

The edit does not scale the same way. From ε=2 to ε=8, a factor of four in the budget:

- Looped LPIPS goes 0.068 → 0.117, ratio 1.72. Each doubling multiplies LPIPS by about 1.31. The paired ε=8 minus ε=2 difference is +0.049 (sem 0.004), and LPIPS rises on 89 percent of images.
- MiniT2I LPIPS goes 0.047 → 0.098, ratio 2.06, and the paired rise is +0.050 (sem 0.005), also on 89 percent of images.
- PSNR falls about 1.7 dB per doubling (3.4 dB across the factor of four), not 12 dB.
- CLIP falls by 0.014 on both models. The paired ε=8 minus ε=2 drop is −0.014 (sem 0.002) for Looped-DiT, and CLIP gets worse on 83 percent of its images.

The distributions are skewed. At ε=8 the looped LPIPS median is 0.096 and the 90th percentile is 0.232. A minority of images move a lot, and the mean sits above the median at every budget.

## Looped against MiniT2I, paired

Positive LPIPS and negative CLIP mean the looped edit changed more.

| ε | LPIPS, looped − MiniT2I | sem | fraction looped worse | CLIP difference | sem | fraction looped worse | PSNR difference | fraction looped worse |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | +0.0206 | 0.0041 | 0.72 | −0.0083 | 0.0018 | 0.70 | +0.36 | 0.49 |
| 4 | +0.0216 | 0.0054 | 0.68 | −0.0076 | 0.0019 | 0.74 | +0.32 | 0.53 |
| 8 | +0.0194 | 0.0067 | 0.61 | −0.0088 | 0.0021 | 0.67 | +0.68 | 0.45 |

The LPIPS gap is real at every budget (about 4 to 5 standard errors at ε=2 and ε=4, about 3 at ε=8) and it does not widen as ε grows. The same is true of CLIP, where the gap stays near −0.008. PSNR never picks a winner at ε=2 or ε=4. At ε=8 the looped edit has the higher PSNR, by 0.68 dB (sem 0.32), so the pixel change is smaller while the perceptual change is larger. Quoting one of the three metrics as "the" model gap would mis-state the other two.

## The clean edit already moved more than the attack does

`rec_lpips` is 0.325 for Looped-DiT and 0.397 for MiniT2I. Looped-DiT's clean SDEdit stays closer to the photograph. The attack LPIPS on top of that edit has median ratio to `rec_lpips` of 0.17, 0.24 and 0.30 for Looped-DiT at ε=2, 4 and 8, and 0.09, 0.13 and 0.18 for MiniT2I. The attacked edit is farther from the clean edit than the clean edit is from the photo on 0 of 200 MiniT2I images at every budget, and on 0, 0 and 4 of 200 Looped-DiT images.

So the ε sweep does what the attacker section asked: the edit difference grows from 2 to 4 to 8, on LPIPS and PSNR, for both models. The growth is slower than the input budget. The looped model is the more faithful reconstructor and the slightly more movable one in LPIPS and CLIP, by a margin that saturates immediately.

Grids for the first 20 qualitative ids are in each folder's `qualitative/`, with panel order `clean | adv | clean_edit | adv_edit` in `PANELS.txt`. They are a sample of the 200, not a second result.

The earlier experiment 2 run, in which the attack and the edit drew different noise, is not in this tree and is not part of this reading.
