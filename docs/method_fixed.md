# METHOD.md: The Math, in Plain Words

## 0. Notation

| Symbol | Meaning |
| :--- | :--- |
| $x_1 \in [-1, 1]^{3 \times 512 \times 512}$ | Clean image ("data") |
| $n \sim \mathcal{N}(0, I)$ | Gaussian noise, fixed by seed `42` |
| $c$ | Caption $\to$ FLAN-T5 hidden states ($256 \times 1024$) + padding mask |
| $t \in [0, 1]$ | Flow time ($t = 0$ is pure noise; $t = 1$ is the clean image) |
| $L$ | Number of loops (Looped-DiT only; trained at $L = 4$) |
| $\delta$ | Adversarial perturbation |

---

## 1. The Models

**Noisy input.** Mix the clean image with noise:
$$x_t = t x_1 + (1 - t) \cdot 2n$$
The factor of $2$ is the models' trained noise scale.

**What the network outputs.** Both models predict the clean image, $\hat{x}_1 = D_\theta(x_t, c)$. The velocity is the direction from $x_t$ toward that prediction:
$$v_\theta(x_t, t, c) = \frac{\hat{x}_1 - x_t}{1 - t}$$
Sampling integrates $v_\theta$ from $t = 0$ to $t = 1$. Neither network takes $t$ as an explicit input; $t$ only appears in the mixing equation and the velocity formula above.

**Stacked (`MiniT2I-B16`).** 17 unique blocks applied once each:
$$h^{\ell+1} = B_\ell(h^\ell), \quad \ell = 0, \dots, 16$$

**Looped (`Looped-DiT-B16`).** The same 17 unique blocks are split into pre ($P$: 6 blocks), core ($F$: 5 blocks), and post ($Q$: 6 blocks). The core is reused $L$ times:
$$D^{(L)} = \text{head} \circ Q \circ \underbrace{F \circ \cdots \circ F}_{L \text{ times}} \circ P$$
* **Effective depth:** $12 + 5L$ blocks ($32$ at $L = 4$). Parameter count matches the stacked model, while compute is roughly $2\times$.
* **Deep supervision:** Every intermediate exit $L \in \{1, 2, 3, 4\}$ is trained to produce a valid prediction.
* **XSA (core blocks only):** Removes from each token's attention output $o$ the component aligned with its own value vector $v$:
  $$o \leftarrow o - (o \cdot \hat{v})\hat{v}$$

---

## 2. The Core Question: Amplify or Contract?

Pass a clean hidden state $h$ and a perturbed state $h + e$ through one core loop $F$. To first order:
$$e_{r+1} \approx J_F(h_r) e_r, \quad J_F = \frac{\partial F}{\partial h}$$

* **H1 (Amplification):** If $\|J_F\|_2 > 1$, the error grows roughly as $\|J_F\|_2^r$. More loops make the model more fragile.
* **H2 (Contraction / Self-Correction):** If $\|J_F\|_2 < 1$, each loop shrinks the error. Deep supervision pushes toward this because every loop must refine the previous prediction.

**Measuring $\|J_F\|_2$ (spectral norm).** Run 20 steps of power iteration on $J^\top J$ without materializing $J$:
$$u \leftarrow \frac{J^\top J u}{\|J^\top J u\|_2} \quad (20 \text{ times}), \qquad \sigma_{\max} \approx \|J u\|_2$$
Power iteration approaches $\sigma_{\max}$ from below, and 5 steps can be ~10% low (biasing toward H2), so the 5-step value (`spectral_norm_est5`) and the relative change over the last step (`spectral_rel_change`) are logged alongside. The start vector is seeded per sample id.
Compute $J u$ via `torch.func.jvp` and $J^\top(\cdot)$ via `torch.func.vjp` at the input of every loop $r$.

---

## 3. The Attacker

* **Budget:** $\|\delta\|_\infty \le \varepsilon$ with $\varepsilon \in \{2, 4, 8\}/255$ on the $[0, 1]$ pixel scale, which equals $2\varepsilon$ in the models' $[-1, 1]$ space.
* **PGD (20 steps):** Ascend the loss and project back into the $L_\infty$ ball:
  $$\delta \leftarrow \Pi_{\|\delta\|_\infty \le 2\varepsilon}\!\left(\delta + \alpha \, \text{sign}(\nabla_\delta \mathcal{L})\right), \quad \alpha = \frac{2\varepsilon}{10}$$

---

## 4. Experiments

### Exp 1: How fragile is the velocity, and where does the error grow?
$$\max_{\|\delta\|_\infty \le 2\varepsilon} \mathcal{L}_1 = \|v(x_t + \delta) - v(x_t)\|_2^2, \quad t \in \{0.2, 0.5, 0.8\}$$
* **Logged scalars:** `vel_mse` (mean of $\mathcal{L}_1$ per pixel) and `vel_cos_sim` (cosine similarity between clean and attacked velocities).
* **Layer-wise amplification:**
  $$\gamma(\ell) = \frac{\|h^\ell(x_t + \delta) - h^\ell(x_t)\|_2}{\|\delta\|_2}$$
  computed for every effective layer $\ell$, counting each recurrent pass separately.
* **Reading $\gamma(\ell)$:** Under H1, $\gamma$ climbs on every pass through the core; under H2, it dips or plateaus on each core pass.
* **Additional logs:** $\gamma_{\max}$, $\gamma_{\text{final}}$, and $\sigma_{\max}$ per loop.

### Exp 2: Does it break actual image editing (SDEdit)?
1. Partially noise the image: $x_{0.5} = 0.5 x_1 + 0.5 \cdot 2n$.
2. Run 50 Euler steps from $t = 0.5$ to $t = 1.0$ with step size $\Delta = 0.01$:
   $$x \leftarrow x + \Delta \tilde{v}, \qquad \tilde{x}_1 = \hat{x}_1^\varnothing + s(\hat{x}_1^c - \hat{x}_1^\varnothing), \quad s = 6$$
   where $\tilde{v}$ is computed from the CFG-combined prediction $\tilde{x}_1$, and $\varnothing$ is the empty prompt.
3. Compare the clean edit $R(x_1)$ against the attacked edit $R(\text{clip}(x_1 + \delta, -1, 1))$ using the same noise $n$.

The perturbation $\delta$ is crafted on the clean image using Expectation over Time (EoT):
$$\mathcal{L}_2 = \frac{1}{3} \sum_{t \in \{0.3, 0.5, 0.7\}} \|v(t(x_1 + \delta) + (1 - t)2n) - v(x_t)\|_2^2$$

* **Metrics:**
  * **LPIPS:** Perceptual distance (higher = more disrupted).
  * **PSNR:** $10 \log_{10}(2^2 / \text{MSE})$ for $[-1, 1]$ range (lower = more disrupted).
  * **CLIP-sim:** Cosine similarity of CLIP image embeddings (lower = larger semantic shift).

### Exp 3: Does an attack crafted at one depth transfer to another?
Craft $\delta_{L_s}$ at $L_s \in \{1, 2, 3, 4\}$ and evaluate at $L_t \in \{1, \dots, 6\}$:
$$T[L_s, L_t] = \|v^{(L_t)}(x_t + \delta_{L_s}) - v^{(L_t)}(x_t)\|_2^2 \quad (+ \text{ SDEdit LPIPS})$$
* The diagonal ($L_s = L_t$) is the white-box attack; off-diagonal entries measure cross-loop transfer.
* Under H2, attacks crafted at shallow $L_s$ fade at deeper $L_t$ (values decay moving right).
* $L_t \in \{5, 6\}$ test beyond training depth (extrapolation).

### Exp 4: Can we make early exit and full depth disagree?
$$\max_{\|\delta\|_\infty \le 2\varepsilon} \|v^{(1)}(x_t + \delta) - v^{(4)}(x_t + \delta)\|_2^2$$
* **Disagreement score:** $D(x) = \text{LPIPS}(R^{(1)}(x), R^{(4)}(x))$, and analogously for CLIP-sim.
* Compare $D(x_1)$ (natural gap) against $D(x_1 + \delta)$ (attacked gap). A large jump shows that early-exit "elastic" inference introduces a distinct attack surface.

---

## 5. What Supports Which Hypothesis

| Signal | H1: Amplifies | H2: Contracts |
| :--- | :--- | :--- |
| $\sigma_{\max}$ of core $F$ | $> 1$ | $< 1$ |
| $\gamma(\ell)$ across loops | Rises on each core pass | Falls or plateaus on each core pass |
| `vel_mse` / LPIPS vs. $L$ | Grows with $L$ | Flat or shrinks with $L$ |
| Looped vs. Stacked at equal $\varepsilon$ | Looped worse | Looped better |
| Transfer $T[L_s, L_t]$ ($L_s < L_t$) | High off-diagonal transfer (shallow attacks stay strong or grow at deep $L_t$) | Decays to the right (extra loops wash out shallow attacks) |