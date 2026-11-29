# METHOD.md: The math, in plain words

## 0. Notation
| Symbol | Meaning |
|---|---|
| $x_1 \in [-1,1]^{3\times512\times512}$ | clean image ("data") |
| $n \sim \mathcal N(0, I)$ | Gaussian noise, fixed by seed 42 |
| $c$ | caption → FLAN-T5 hidden states (256×1024) + padding mask |
| $t \in [0,1]$ | time. **$t=0$ is pure noise, $t=1$ is the clean image** |
| $L$ | number of loops (Looped-DiT only, trained at $L=4$) |
| $\delta$ | adversarial perturbation |

## 1. The models
**Noisy input.** Mix the image with noise:
$$x_t = t\,x_1 + (1-t)\,2n$$
The factor 2 is the models' trained noise scale.

**What the network outputs.** Both models guess the clean image, $\hat x_1 = D_\theta(x_t, c)$. The velocity is the direction from $x_t$ toward that guess:
$$v_\theta(x_t,t,c) = \frac{\hat x_1 - x_t}{1-t}.$$
Sampling just follows $v$ from $t=0$ to $t=1$. Neither network reads $t$ directly. It only appears in this formula and in $x_t$.

**Stacked (MiniT2I-B16).** 17 different blocks, applied once each. Its code is exactly Looped-DiT with $L=1$ and no XSA (only the weights differ), so both run through one implementation:
$$h^{\ell+1} = B_\ell(h^\ell),\quad \ell=0,\dots,16.$$

**Looped (Looped-DiT-B16).** The same 17 unique blocks are split into pre ($P$: 6 blocks), core ($F$: 5 blocks) and post ($Q$: 6 blocks). The core is reused $L$ times:
$$D^{(L)} = \text{head}\circ Q \circ \underbrace{F\circ\cdots\circ F}_{L\text{ times}} \circ P.$$
- Effective depth is $12 + 5L$ blocks, so 32 at $L=4$. The parameter count is the same as the stacked model, but the compute is about 2×.
- Deep supervision trained every exit $L=1..4$ to be a usable prediction.
- **XSA** (only in the core blocks) removes from each token's attention output $o$ the part that points along its own value vector $v$: $o \leftarrow o - (o\cdot\hat v)\,\hat v$.

## 2. The question: amplify or contract?
Push a clean hidden state $h$ and a perturbed one $h+e$ through one loop. To first order:
$$e_{r+1} \approx J_F(h_r)\, e_r, \qquad J_F = \frac{\partial F}{\partial h}.$$
- **H1 (amplification):** if $\|J_F\|_2 > 1$, the error grows roughly like $\|J_F\|^r$. More loops means more fragile.
- **H2 (contraction / self-correction):** if $\|J_F\|_2 < 1$, each loop shrinks the error. Deep supervision pushes toward this because every loop must "fix" the previous guess.

**Measuring $\|J_F\|_2$ (the spectral norm).** Use power iteration on $J^\top J$ without ever building $J$:
$$u \leftarrow \frac{J^\top J u}{\|J^\top J u\|}\ \ (20\text{ times}),\qquad \sigma_{\max} \approx \|J u\|.$$
Power iteration approaches $\sigma_{\max}$ from below, so stopping early understates it. On the tiny test model, 5 iterations came out up to ~11% low, which would tilt a reading toward H2. So 20 is the default, and the estimate after 5 iterations plus the relative change over the last iteration are logged as well. The start vector $u_0$ is drawn per sample from (seed, sample id), so it does not depend on batching.
$Ju$ comes from `torch.func.jvp` and $J^\top(\cdot)$ from `vjp`. This is computed at the input of every loop $r$.

## 3. The attacker
- **Budget:** $\|\delta\|_\infty \le \varepsilon$ with $\varepsilon \in \{2,4,8\}/255$ on the usual [0,1] pixel scale. That is $2\varepsilon$ in the models' [-1,1] space.
- **PGD (20 steps):** climb the loss, then clip back into the box:
$$\delta \leftarrow \Pi_{\|\delta\|_\infty\le 2\varepsilon}\big(\delta + \alpha\,\text{sign}\,\nabla_\delta \mathcal L\big),\qquad \alpha = 2\varepsilon/10.$$
- **Random start (required):** every loss below measures a *change* from the clean output, so it is minimal at $\delta=0$ with an exactly zero gradient. PGD started at $0$ would never move. $\delta_0 \sim \mathcal U[-2\varepsilon, 2\varepsilon]$, seeded per sample.

## 4. Experiments

### Exp 1: How fragile is the velocity, and where does the error grow?
$$\max_\delta\ \mathcal L_1 = \big\|v(x_t+\delta) - v(x_t)\big\|_2^2,\quad t\in\{0.2,0.5,0.8\}$$
- Logged: `vel_mse` (mean of $\mathcal L_1$ per pixel) and `vel_cos_sim` (cosine between the clean and attacked velocities).
- Since $v(x_t+\delta)-v(x_t) = \big(\Delta\hat x_1 - \delta\big)/(1-t)$, part of `vel_mse` exists even for a network that ignores its input. So two more columns are logged: `x0_mse` $=\text{mean}(\Delta\hat x_1^2)$ (what the network actually changed) and `trivial_mse` $=\text{mean}(\delta^2)/(1-t)^2$ (the input-blind part). Compare models with `x0_mse`.
- **Layer-wise amplification:**
$$\gamma(\ell) = \frac{\|h^\ell(x_t+\delta) - h^\ell(x_t)\|_2}{\|\delta\|_2}$$
for every effective layer $\ell$, counting each loop separately.
- Reading $\gamma$: under H1, $\gamma$ climbs at every pass through the core. Under H2, it dips at each core pass.
- Also logged: $\gamma_{\max}$, $\gamma_{\text{final}}$, and $\sigma_{\max}$ per loop.

### Exp 2: Does it break actual image editing (SDEdit)?
1. Partially noise the image: $x_{0.5} = 0.5\,x_1 + 0.5\cdot 2n$.
2. Run 50 Euler steps from $t=0.5$ to $t=1$ with $\Delta = 0.01$:
$$x \leftarrow x + \Delta\,\tilde v,\qquad \tilde x_1 = \hat x_1^{\varnothing} + s\,(\hat x_1^{c} - \hat x_1^{\varnothing}),\ s=6$$
Here $\tilde v$ is computed from the CFG-combined guess $\tilde x_1$, and $\varnothing$ is the empty prompt.
3. Compare the edit $R(x_1)$ with the edit $R(x_1+\delta)$. Both use the same noise $n$.

$\delta$ is crafted on the clean image, averaged over times (EoT):
$$\mathcal L_2 = \tfrac13\textstyle\sum_{t\in\{.3,.5,.7\}} \|v(t(x_1+\delta)+(1-t)2n) - v(x_t)\|^2$$

Metrics:
- **LPIPS:** perceptual distance, higher means more different.
- **PSNR** $=10\log_{10}(2^2/\text{MSE})$: lower means more different.
- **CLIP-sim:** cosine of CLIP image embeddings, lower means a semantic change.

### Exp 3: Does an attack made at one depth work at another?
Craft $\delta_{L_s}$ at $L_s\in\{1,2,3,4\}$ and test at $L_t \in \{1,\dots,6\}$:
$$T[L_s, L_t] = \|v^{(L_t)}(x_t+\delta_{L_s}) - v^{(L_t)}(x_t)\|^2\quad(+\ \text{SDEdit LPIPS})$$
- The diagonal is the white-box attack. Off-diagonal entries measure transfer.
- Under H2, attacks crafted at shallow $L_s$ fade at deep $L_t$ (the matrix decays to the right).
- $L_t = 5, 6$ are beyond training depth (extrapolation).

### Exp 4: Can we make early exit and full depth disagree?
$$\max_\delta\ \|v^{(1)}(x_t+\delta) - v^{(4)}(x_t+\delta)\|^2$$
- Disagreement score: $D(x) = \text{LPIPS}\big(R^{(1)}(x),\,R^{(4)}(x)\big)$, and likewise with CLIP.
- Report $D(x_1)$ (natural gap) against $D(x_1+\delta)$ (attacked gap).
- A large jump means early-exit "elastic" inference is a new attack surface.

## 5. What would support which hypothesis
| Signal | H1: amplifies | H2: contracts |
|---|---|---|
| $\sigma_{\max}$ of core | $>1$ | $<1$ |
| $\gamma(\ell)$ across loops | rises each pass | falls each pass |
| vel_mse / LPIPS vs $L$ | grows with $L$ | flat or shrinks with $L$ |
| Looped vs stacked at equal $\varepsilon$ | Looped worse | Looped better |
| Transfer $T[L_s,L_t]$ | strong everywhere | decays for $L_t > L_s$ |

