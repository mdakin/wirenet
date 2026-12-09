# Neural AMR: Manifold-Localized Adaptive Mesh Refinement in Neural Networks

> **Status:** Verified across 10 unit-tested mathematical/serialization invariants (`tests/test_wirenet.py`), strict `mypy` / `ruff` checks, 3-seed synthetic falsification probes (`experiments/01_multiscale_probe.py`), and 3-seed de-confounded physical PDE & contact-dynamics benchmarks (`experiments/02_physical_stiffness.py`).

---

## 1. Motivation & Approximation-Theoretic Foundation

Many physical fields, PDE solutions, value functions, and hybrid dynamical systems belong to **inhomogeneous Besov spaces** ($B^s_{p,q}$ with $p < 2$): they are smooth ($C^\infty$ bulk regularity $s$) across 85–95% of the domain, punctuated by thin codimension-$k$ singular submanifolds (shock fronts, unilateral contact guards, phase boundaries) where regularity drops to $s' \ll s$. Standard neural networks apply **uniform depth, uniform width, and uniform spectral bandwidth everywhere**, forcing an unfavorable trade-off across existing paradigms:

1. **Classical Spatial AMR & Grid/Octree INRs** (*Berger & Oliger 1984*, *ACORN*, *Instant-NGP*):
   Subdivide space recursively where error is high, **but partition ambient coordinates via $2^D$ trees**. This excels in 2D/3D ($2^2 = 4, 2^3 = 8$) and collapses by $D = 10+$ ($2^{12} = 4,096$ cells at depth 1; $16.7\text{M}$ at depth 2).
2. **Dynamic Network Growth** (*Net2Net*, *GradMax*, *Firefly*):
   Start small and add neurons/layers when gradient bottlenecks appear, **but grow uniformly**—every easy input pays the newly added FLOPs permanently.
3. **Flat Conditional Compute** (*Top-$k$ MoE*, *Mixture-of-Depths*):
   Pre-allocate fixed expert capacity upfront and enforce **Switch load-balancing losses that encourage uniform routing**—whereas in physical AMR, 85–95% of smooth states *should* exit cheaply at depth 0 while 2–15% stiff states zoom 1–2 levels deeper.
4. **Global Spectral Injection** (*SIREN*, *Global Fourier Features*):
   Injecting high-frequency sinusoids globally overcomes MLP spectral bias on shocks, **but inflates variance and overfits distractor noise** (`3×–4×` higher test MSE) across the smooth bulk.

**Neural AMR (`NeuralAMRNet`)** replaces $2^D$ coordinate octrees with a **$C^2$-smooth level-set neural error indicator** $g_d(x, h_{d-1}) > 0$: starting from a compact, low-frequency residual trunk ($d = 0$), it autonomously spawns nested, multi-scale refinement cores ($d = 1, 2, \dots$) directly on high-error submanifolds in $\mathbb{R}^D$, and uses the same self-supervised gate to drive **unbiased Multiple Importance Sampling (MIS) active collocation**.

![Neural AMR High-Level Concept](outputs/wirenet_concept.png)

---

## 2. Mathematical Formulation (Four Core Mechanisms)

At refinement depth $L$, `NeuralAMRNet` (`src/wirenet/amr.py`) evaluates:
$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} G_d(x) \cdot \Delta f_d\big(x, h_{d-1}(x)\big), \qquad G_d(x) = \prod_{k=1}^{d} g_k\big(x, h_{k-1}(x)\big)$$

### A. Exact Weighted Within-Batch Gradient Conflict + Multi-Output Kurtosis (`src/wirenet/conflict.py`)
For any linear layer $z_i = W a_i + b$ evaluated on $B$ samples under normalized sample weights $\tilde{w}_i \ge 0$ ($\sum_{i=1}^B \tilde{w}_i = 1$, default $1/B$), PyTorch backpropagates $u_i = \partial \mathcal{L} / \partial z_i = \tilde{w}_i (\partial \ell_i / \partial z_i)$. Thus $(\nabla_W \mathcal{L}, \nabla_b \mathcal{L}) = \sum_{i=1}^B \tilde{w}_i g_i = \bar{g}_{\tilde{w}}$ is the $\tilde{w}$-weighted mean of unweighted per-sample gradients $g_i = \tilde{w}_i^{-1}(u_i a_i^\top, u_i)$, and the exact weighted second moment is reconstructed in a single pass ($O(B(D_{\text{in}} + D_{\text{out}}))$) via:
$$\mathbb{E}_{\tilde{w}}\!\left[\|g_i\|_2^2\right] = \sum_{i:\,\tilde{w}_i > 0} \frac{\|u_i\|_2^2}{\tilde{w}_i}\left(\|a_i\|_2^2 + \mathbb{I}[\text{bias}]\right) \ge \|\bar{g}_{\tilde{w}}\|_2^2 \quad \text{(Jensen's inequality)}$$
The active frontier monitors two dimensionless invariants:
1. **Weighted Directional Conflict Ratio:**
   $$\rho_{\text{conflict}} = 1 - \frac{\|\bar{g}_{\tilde{w}}\|_2^2}{\mathbb{E}_{\tilde{w}}\!\left[\|g_i\|_2^2\right] + \varepsilon} \in [0, 1]$$
   Guaranteed `0.0` when sample gradients agree (regardless of weight skew), approaching `1.0` when opposing pulls cancel out.
2. **Dimension-Invariant Multi-Output Residual Kurtosis:**
   Averaging squared residuals across $K = \text{out\_dim} > 1$ channels first would turn Gaussian noise into $\frac{\sigma^2}{K}\chi_K^2$, collapsing kurtosis to $1 + 2/K$. Instead, [`compute_error_kurtosis`](src/wirenet/conflict.py) computes the MSE-weighted channel-wise fourth-to-second moment ratio:
   $$\kappa_{\tilde{w}} = \sum_{k=1}^{K} \alpha_k \frac{\mathbb{E}_{\tilde{w}}[r_{i,k}^4]}{\big(\mathbb{E}_{\tilde{w}}[r_{i,k}^2]\big)^2}, \qquad \alpha_k = \frac{\mathbb{E}_{\tilde{w}}[r_{i,k}^2]}{\sum_{j=1}^K \mathbb{E}_{\tilde{w}}[r_{i,j}^2]}$$
   For homoscedastic Gaussian noise in **any** output dimension $K \ge 1$ (and under arbitrary channel scales or correlations), $\mathbb{E}[\kappa_{\tilde{w}}] \equiv \mathbf{3.0}$, whereas localized pockets occupying domain fraction $p$ yield $\kappa_{\tilde{w}} \sim 1/p \gg 3.0$.
   **Subdivision Trigger:** Spawn $d \to d+1$ iff $\rho_{\text{conflict}} \ge 0.78$ **and** $\kappa_{\tilde{w}} \ge 4.2$.

### B. Decoupled Supervision, $C^2$-Smooth Quintic Gates & Tikhonov Collar Compensation (`src/wirenet/gates.py`, `src/wirenet/amr.py`)
1. **Self-Supervised A-Posteriori Error Indicator:** Parent predictions and features are decoupled via stop-gradient ($\text{sg}(\hat{y}_{d-1}), \text{sg}(h_{d-1})$). Each `LocalizedZoomGate` predicts via `pos_weight = 2.0` binary cross-entropy whether parent mean-squared error exceeds a $K_{\text{eff}}$-calibrated threshold $\tau_{\text{eff}} = 1 + (\tau_{\text{refine}} - 1)/\sqrt{K_{\text{eff}}}$ ($\tau_{\text{refine}} = 1.65$) times the active-region EMA parent MSE. Because $\mathbb{P}(\chi_{K_{\text{eff}}}^2 / K_{\text{eff}} > \tau_{\text{eff}}) < 1/3$ across all $K_{\text{eff}} \ge 1$, the Bayes-optimal logit on pure Gaussian noise is strictly negative ($z_d^* < 0$).
2. **$C^2$-Smooth Quintic Hermite Gate Collar:** Raw logits $z_d$ map to $t = \text{clamp}(2.5\sigma(z_d) - 1.25, 0, 1)$ and pass through the quintic Hermite smoothstep:
   $$g_d(z_d) = \psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3 \in [0, 1]$$
   - **Exact `0.0` Early Exit ($z_d \le 0$):** Skips $\Delta f_d$ and all deeper gates/cores $d+1 \dots L$.
   - **Exact `1.0` Interior ($z_d \ge \ln 9 \approx 2.20$)** and **Continuous $\nabla_x \hat{y}, \nabla_x^2 \hat{y}$ Everywhere:** $\psi'_{C^2}(0) = \psi''_{C^2}(0) = \psi'_{C^2}(1) = \psi''_{C^2}(1) = 0$, eliminating Dirac delta kinks in 2nd-order spatial derivatives (e.g., viscous $\nu u_{xx}$ in PINNs).
3. **Tikhonov-Damped Collar Objective:** Over the boundary-anchoring training collar ($z_d > -1.2$), $\Delta f_d$ minimizes:
   $$\ell_{\text{core}, d}(x) = \mathbb{I}[g_d > 0]\big(g_d^{\text{det}} \Delta f_d - r_{d-1}\big)^2 + \lambda_{\text{collar}}\big(1 - g_d^{\text{det}}\big)^2 \|\Delta f_d\|_2^2 \qquad (\lambda_{\text{collar}} = 0.10)$$
   Its closed-form pointwise optimum $\Delta f_d^*(x) = \frac{g_d}{g_d^2 + \lambda_{\text{collar}}(1-g_d)^2} r_{d-1}(x)$ simultaneously eliminates the $(1 - g_d)$ collar attenuation bias on active shocks/contacts ($g_d \Delta f_d^* \approx r_{d-1}$ for $g_d \ge 0.5$) while vanishing smoothly to $\mathbf{0}$ as $g_d \to 0^+$ (avoiding $1/g_d$ inverse-gate weight blowups).

### C. Subspace-Inherited 3-Way Multi-Scale Basis (`src/wirenet/amr.py`)
Each `RefinementCore` at depth $d \ge 1$ projects denoised parent features plus frequency-conditioned raw coordinates $z = W_h\,\text{sg}(h_{d-1}) + W_x x$ (`steep_std` $\propto (\omega_d \sqrt{D})^{-1}$, $\omega_d = \text{freq\_base}^d$ with $\text{freq\_base} = 2.2$) into three complementary bases:
$$h_d^{(0)} = \left[\sin(\omega_d z_{\text{wave}}) \;\oplus\; \frac{\text{SiLU}(\omega_d z_{\text{kink}})}{\sqrt{\omega_d}} \;\oplus\; \text{SiLU}(z_{\text{ctx}})\right] \qquad \left(\tfrac{1}{4}, \tfrac{1}{4}, \tfrac{1}{2} \text{ width split}\right)$$
combining periodic wavelets for oscillatory pockets, unbounded steepened hinges for non-periodic unilateral contact kinks & shock cliffs, and smooth parent context. Zero-initializing the readout head guarantees an **exact `0.0` function jump** (`< 1e-7`) upon subdivision.

---

## 3. Falsification Benchmarks & 3-Seed Results (`experiments/01_multiscale_probe.py`)

Evaluated across 3 seeds (`[0, 1, 2]`) against uniform **`ResNetMLP`** scaling curves, **`MultiScaleFourierMLP`** (matched frequencies `{1.0, 2.2, 4.84}` applied *globally everywhere*), **Sparse Pre-Norm Residual `FlatMoE`**, **Classical Spatial Partitioning** (`CART / KD-Tree`), and single-factor ablations.

### Benchmark 1A: 2D Multi-Scale Adaptive Mesh Regression
Smooth global wave on $[-1, 1]^2$ + localized Level-1 high-frequency bump around `(0.35, 0.30)` + nested Level-2 sharp pocket around `(0.42, 0.36)` (`4,000` train / `2,000` test).

| Model | Params | Active FLOPs (Max) | Test MSE (3 Seeds) | Autonomous Mesh / Notes |
| :--- | ---: | ---: | :--- | :--- |
| `ResNetMLP (Small)` | 1,881 | `3,320` (`3,320`) | `0.00155 ± 0.00038` | Spectral bias stalls on pocket |
| `FlatMoE (6×26, top-2)` | 5,484 | `3,040` (`9,120`) | `0.00121 ± 0.00017` | Switch load-balancing prevents focal zoom |
| `ResNetMLP (Med)` | 5,689 | `10,584` (`10,584`) | `0.00114 ± 0.00012` | Uniform dense baseline |
| `ResNetMLP (Large)` | 11,545 | `21,944` (`21,944`) | `0.00123 ± 0.00025` | 6.6× FLOPs, still spectrally limited |
| `NeuralAMR (Ablation: Cost-Penalized)` | 9,623 | `5,687` (`17,561`) | `0.00115 ± 0.00001` | End-to-end cost gate closes before phase lock (`d2: 0.0%`) |
| `MultiScaleFourierMLP (Global)` | 5,689 | `10,584` (`10,584`) | `0.00072 ± 0.00008` | Global high-freq everywhere (`1.9×` more FLOPs) |
| `NeuralAMR (Ablation: Uniform g=1)` | 9,215 | `16,840` (`16,840`) | `0.00031 ± 0.00003` | No early exit (`100%` open everywhere) |
| **`NeuralAMR (Self-Refining d≤2)`** | **11,229** | **`5,537`** (`20,520`) | **`0.00048 ± 0.00004`** | **`Lvls: 2.0` (`d1: 5.2%, d2: 0.7%`) — `3.7×` FLOP compression** |

![Benchmark 1A 2D Multi-Scale AMR Diagnostics](outputs/exp01_task1a_multiscale_amr.png)

---

### Benchmark 1B: 12D Curved Oblique Shock / Contact Manifold + 4D Distractor Noise
8 physical state dimensions + **4 high-variance Gaussian distractor noise dimensions** ($\sigma = 1.2$), with nested boundary-layer (`~18%`) and stiff shock-core (`~4.5%`) structure along a curved oblique hypersurface $\phi(x) = 0$ (`6,000` train / `2,000` test).

| Model | Params | Active FLOPs (Max) | Test MSE (3 Seeds) | Autonomous Mesh / Notes |
| :--- | ---: | ---: | :--- | :--- |
| `Spatial Partition Tree (CART/KD)` | 1,022 | `15` (`256`) | `0.19374 ± 0.00000` | Axis-aligned spatial splits fail in 12D |
| `FlatMoE (6×32, top-2)` | 9,876 | `5,904` (`17,712`) | `0.04010 ± 0.00243` | Uniform routing fails on curved core |
| `MultiScaleFourierMLP (Global)` | 8,801 | `16,632` (`16,632`) | `0.02141 ± 0.00152` | **Global high-freq overfits 4D noise (`2.4×` worse!)** |
| `ResNetMLP (Small)` | 2,881 | `5,232` (`5,232`) | `0.00962 ± 0.00041` | Smooth fit; misses sharp shock core |
| `ResNetMLP (Med)` | 8,801 | `16,632` (`16,632`) | `0.01102 ± 0.00053` | Extra uniform width overfits noise dims |
| `ResNetMLP (Large)` | 17,921 | `34,432` (`34,432`) | `0.01234 ± 0.00198` | Further global noise overfitting |
| `NeuralAMR (Ablation: Uniform g=1)` | 14,403 | `26,864` (`26,864`) | `0.00879 ± 0.00141` | `2.8×` more FLOPs than localized AMR |
| **`NeuralAMR (Self-Refining d≤2)`** | **17,037** | **`9,694`** (`31,744`) | **`0.00874 ± 0.00132`** | **Best overall (`d1: 14.5%, d2: 2.5%`) — `3.3×` FLOP compression** |

---

### Benchmark 1C (Null / Falsification Control): 8D Globally Smooth + Homoscedastic Noise
Globally smooth 8D target corrupted everywhere by uniform Gaussian noise ($\sigma = 0.20$), evaluated against clean ground-truth $f_{\text{smooth}}(x)$.

| Model | Params | Active FLOPs | Clean Test MSE (3 Seeds) | Splits Triggered |
| :--- | ---: | ---: | :--- | :---: |
| `ResNetMLP (Small)` | 2,785 | `5,040` | `0.00381 ± 0.00067` | — |
| `ResNetMLP (Large)` | 13,665 | `26,096` | `0.00562 ± 0.00025` | — *(overfits noise)* |
| `MultiScaleFourierMLP (Global)` | 8,625 | `16,280` | `0.01266 ± 0.00477` | — *(severe noise overfitting)* |
| **`NeuralAMR (Self-Refining d≤2)`** | **2,785** | **`5,040`** | **`0.00394 ± 0.00012`** | **`0.0 / 2` across all 3 seeds!** |

![Benchmark 1B 12D Shock Manifold & 1C Null Control](outputs/exp01_highd_and_null_control.png)

---

## 4. Experiment 02: De-Confounded Physical Stiffness & Unbiased MIS Active Collocation (`experiments/02_physical_stiffness.py`)

To evaluate `NeuralAMRNet` on **non-periodic physical discontinuities and unilateral kinks** with zero capacity or normalization confounds across Static vs. Active regimes, we benchmarked two differential-equation systems across 3 seeds (`[0, 1, 2]`):

1. **Benchmark 2A — Periodic-Encoded Parametric Viscous Burgers' Shockwave PDE $u(\sin\pi x, \cos\pi x, t;\, \log\nu, \alpha_1, \alpha_2)$:**
   Solves $u_t + \partial_x(\frac{1}{2}u^2) = \nu u_{xx}$ via 2nd-order TVD MUSCL-Godunov finite volumes + exact FFT viscous diffusion ($\nu \in [0.0018, 0.045]$, periodic $x \in [-1, 1]$ encoded via $[\sin\pi x, \cos\pi x]$ so $x = \pm 1$ wraps smoothly without artificial boundary kinks). Budget: **`12,000` spacetime evaluations** across `240` training PDEs; tested on **`60` unseen test PDE trajectories** (`4.6%` shock volume $|u_x| > 5$) plus **real wall-clock latency** on a `32,768`-point $(x, t)$ grid.
2. **Benchmark 2B — 12D Planar Rigid-Body Frictional Contact World Model $(s_t, a_t, \text{terrain}) \to \Delta s$:**
   Simulates a 3-DoF rigid rod (`[x, y, θ, vx, vy, ω]`) under 3D thruster forces over sloped Coulomb-friction terrain (`12D -> 6D`, `40` stiff Hunt-Crossley substeps, `14.5%` ground impacts). Budget: **`7,000` simulator calls** (with strictly leakage-free Phase-1 target normalization for active models); evaluated on `2,000` unseen transitions **and** `64` held-out **20-step closed-loop multi-bounce rollouts**.

### The Finite-Sample AMR Paradox & Exact Veach–Guibas MIS Active Collocation
- **Offline Finite-Sample Sparsity:** On a fixed static dataset of `7,000` uniform 12D transitions, zooming into a `14.5%` contact pocket leaves only $N_1 \approx 1,015$ contact points in $\mathbb{R}^{12}$, limiting static child-core generalization (`Static 7K` `Contact MSE = 0.1065`).
- **Unbiased Multiple Importance Sampling (MIS) Active Querying:** `NeuralAMR (Active Gate)` spends Phase 1 uniformly (`N_unif = 7,000` in 2A; `4,000` in 2B) to fit `CoarseTrunk` + `gate_1` (which discovers **`98.6%` of true contact states** at a `2.2%` false-positive rate with **zero labels**), then allocates the remaining `N_act` budget (`5,000` in 2A; `3,000` in 2B) where `d_query(x) >= 1`. Because Phase-1 uniform samples *already* contribute $p_{\text{base}} N_{\text{unif}}$ points inside $\Omega_1 = \{d_{\text{query}}(x) \ge 1\}$, we weight **all** $N_{\text{tot}} = N_{\text{unif}} + N_{\text{act}}$ buffer points by the exact balance-heuristic Radon–Nikodym density ratio ($\alpha = N_{\text{unif}} / N_{\text{tot}}$):
  $$w_{\text{MIS}}^*(x) = \frac{p(x)}{q_{\text{mix}}(x)} = \left[\alpha + (1 - \alpha)\frac{\mathbb{I}[x \in \Omega_1]}{p_{\text{base}}}\right]^{-1}$$
  preserving an exact unbiased marginal objective for `CoarseTrunk` on free-flight/smooth states while giving `RefinementCore` `3.5×–7.5×` denser pocket coverage under the **exact same architecture, weight decay, and two-phase schedule**. We also evaluate **`ResNetMLP (Large) + ActiveAMR Data`** on the exact same buffer and two-phase schedule to separate *active data acquisition* from *conditional multi-scale inference*.

### Benchmark 2A Results: Periodic Parametric Viscous Burgers' Shockwave PDE (3 Seeds, Unseen PDEs)

| Model | Budget | Params | Active FLOPs | 32K-Grid Latency | Unseen-PDE All MSE | **Shock-Front MSE** | Smooth MSE | Mesh Zoom |
| :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `ResNetMLP (Small)` | 12K Unif | 3,173 | `5,772` | `24.0 ms` | `0.00111 ± 0.00036` | `0.01826` | `0.00027` | — |
| `FlatMoE (6×32, top-2)` | 12K Unif | 8,688 | `5,064` | `39.4 ms` | `0.00142 ± 0.00027` | `0.02290` | `0.00037` | — |
| `ResNetMLP (Med)` | 12K Unif | 9,293 | `17,572` | `43.2 ms` | `0.00074 ± 0.00013` | `0.01214` | `0.00019` | — |
| `ResNetMLP (Large)` | 12K Unif | 18,613 | `35,772` | `99.4 ms` | `0.00078 ± 0.00014` | `0.01350` | `0.00016` | — |
| `MultiScaleFourierMLP (Global)` | 12K Unif | 9,293 | `17,572` | `47.1 ms` | `0.00057 ± 0.00009` | `0.00945` | `0.00014` | — |
| `NeuralAMR (Ablation: Uniform g=1)` | 12K Unif | 11,967 | `22,124` | `100.5 ms` | `0.00095 ± 0.00025` | `0.01467` | `0.00028` | `100% / 100%` |
| `NeuralAMR (Static 12K Dataset)` | 12K Unif | 14,317 | `9,378` | `46.1 ms` | `0.00095 ± 0.00025` | `0.01413` | `0.00031` | `d1:13.2%, d2:1.5%` |
| **`NeuralAMR (Active Gate, Same 12K)`** | **7K+5K Gate** | **14,317** | **`9,139`** | **`46.6 ms`** | **`0.00059 ± 0.00011`** | **`0.00706`** | `0.00027` | **`d1:11.0%, d2:1.3%`** |
| `ResNetMLP (Large) + ActiveAMR Data` | 7K+5K Gate | 18,613 | `35,772` | `100.2 ms` | **`0.00029 ± 0.00007`** | **`0.00380`** | **`0.00012`** | *(3.9× FLOPs, 2.15× slower)* |

*(Active Burgers collocation enriched true shock fronts $|u_x| > 5$ from `4.6%` $\to$ **`34.5%` — `7.5×` enrichment** with zero shock labels.)*

![Benchmark 2A Parametric Burgers Shockwave PDE](outputs/exp02a_burgers_shock_pde.png)

### Benchmark 2B Results: 12D Rigid-Body Frictional Contact Dynamics + 20-Step Rollouts (3 Seeds)

| Model | Budget | Params | Active FLOPs | 1-Step All MSE | **Stiff Contact MSE** | Free-Flight MSE | **20-Step Rollout L2** | Mesh Zoom |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- |
| `ResNetMLP (Small)` | 7K Unif | 3,954 | `7,280` | `0.01779 ± 0.00101` | `0.1101` | `0.00214` | `0.8810 ± 0.1246` | — |
| `FlatMoE (6×34, top-2)` | 7K Unif | 11,946 | `7,216` | `0.02644 ± 0.00142` | `0.1606` | `0.00368` | `1.3543 ± 0.0631` | — |
| `MultiScaleFourierMLP (Global)` | 7K Unif | 10,614 | `20,160` | `0.01285 ± 0.00141` | `0.0820` | `0.00113` | `0.9893 ± 0.0265` | — |
| `ResNetMLP (Med)` | 7K Unif | 10,614 | `20,160` | `0.01263 ± 0.00127` | `0.0808` | `0.00106` | `1.0173 ± 0.0554` | — |
| `ResNetMLP (Large)` | 7K Unif | 20,474 | `39,440` | `0.01100 ± 0.00094` | `0.0708` | `0.00087` | `1.2245 ± 0.2395` *(drifts)* | — |
| `NeuralAMR (Ablation: Uniform g=1)` | 7K Unif | 14,646 | `27,320` | `0.01704 ± 0.00239` | `0.1057` | `0.00201` | `0.9016 ± 0.0414` | `100% / 100%` |
| `NeuralAMR (Static 7K Dataset)` | 7K Unif | 10,587 | `11,338` | `0.01750 ± 0.00258` | `0.1065` | `0.00240` | `0.9494 ± 0.0519` | `d1:16.2%` |
| **`NeuralAMR (Active Gate, Same 7K)`** | **4K+3K Gate** | **17,324** | **`12,096`** | **`0.00784 ± 0.00080`** | **`0.0435`** | `0.00180` | **`0.8270 ± 0.0427`** | **`d1:15.6%, d2:4.2%`** |
| `ResNetMLP (Large) + ActiveAMR Data` | 4K+3K Gate | 20,474 | `39,440` | **`0.00516 ± 0.00016`** | **`0.0321`** | **`0.00060`** | **`0.7340 ± 0.0924`** | *(3.26× more FLOPs)* |

*(Static `gate_1` discovered **`98.6%` of true contact states** vs. `2.2%` of free-flight; active querying achieved **`83.5%` true contact enrichment** vs. `14.5%` uniform with zero contact labels.)*

![Benchmark 2B 12D Rigid-Body Frictional Contact & Closed-Loop Rollouts](outputs/exp02b_rigid_contact_dynamics.png)

---

## 5. Experiment 03: Active Uncertainty Baselines & Solver-Free 2nd-Order `PINN-AMR` (`experiments/03_active_and_pinn.py`)

To test whether `NeuralAMRNet` withstands the strongest active-learning and physics-informed ML baselines in the literature, we ran two additional 3-seed suites:

### Benchmark 3A: Active Uncertainty (`MC-Dropout` & `5× Deep Ensemble`) vs. `Active NeuralAMR` (12D Contact, `4K + 3K` Budget)
Compares `NeuralAMR`'s single-model self-supervised gate against `10`-pass [`MCDropoutResNetMLP`](src/wirenet/baselines.py) and `5`-member [`DeepEnsembleResNet`](src/wirenet/baselines.py) epistemic-variance querying under identical `4,000` uniform + `3,000` active simulator budgets, exact MIS balance-heuristic weights, and synchronized two-phase schedules:

| Model | Contact Enrich | Train+Acq Time | Inference FLOPs | 1-Step All MSE | **Stiff Contact MSE** | Free-Flight MSE | **20-Step Rollout L2** |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `ResNetMLP (Large, Uniform 7K)` | `14.5%` | `11.5 s` | `39,440` | `0.01100 ± 0.00094` | `0.0708` | `0.00087` | `1.2245 ± 0.2395` |
| `MCDropout (10-pass Active Var)` | `97.7%` | `10.7 s` | `20,160` *(1-pass)* | `0.01190 ± 0.00103` | `0.0739` | `0.00140` | `0.7899 ± 0.0324` |
| `ResNetMLP (Large) + MCDropout Data` | `97.7%` | `20.9 s` | `39,440` | `0.00586 ± 0.00014` | `0.0364` | `0.00067` | `0.7822 ± 0.0742` |
| `DeepEnsemble (5× Med, Active Var)` | `98.3%` | `38.0 s` | `100,800` | `0.00562 ± 0.00019` | `0.0362` | **`0.00045`** | **`0.6985 ± 0.0195`** |
| `ResNetMLP (Large) + Ensemble Data` | `98.3%` | `47.5 s` | `39,440` | `0.00585 ± 0.00032` | `0.0361` | `0.00073` | `0.7627 ± 0.0710` |
| **`NeuralAMR (Active Gate, Single)`** | **`83.5%`** | **`27.8 s`** | **`12,096`** | `0.00784 ± 0.00080` | **`0.0435`** | `0.00180` | `0.8270 ± 0.0427` |
| **`ResNetMLP (Large) + ActiveAMR Data`** | **`83.5%`** | **`37.2 s`** | `39,440` | **`0.00516 ± 0.00016`** | **`0.0321`** *(best!)* | `0.00060` | `0.7340 ± 0.0924` |

![Benchmark 3A Active Uncertainty vs Active NeuralAMR](outputs/exp03a_active_uncertainty_comparison.png)

**Key Finding — Why Level-Set Error Gating Beats Greedy Top-Variance Acquisition:**
Greedy epistemic-variance selection (`MCDropout` `97.7%`, `5× Deep Ensemble` `98.3%`) packs nearly 100% of queries into extreme high-penetration states where force magnitudes are largest, starving the grazing **`gap ≈ 0` contact-onset guard surface**. By contrast, `NeuralAMR`'s level-set error gate $g_1(x) > 0$ samples across **both** interior impacts (`83.5%`) and the contact-onset transition collar (`16.5%`), enabling `ResNetMLP (Large) + ActiveAMR Data` to beat `ResNetMLP (Large) + Ensemble Data` (`0.0321` vs. `0.0361` Contact MSE) and **even beat the `5× Deep Ensemble` itself on 1-step All MSE (`0.00516` vs. `0.00562`) and Contact MSE (`0.0321` vs. `0.0362`)**—while `NeuralAMR (Active Gate)` dominates low-compute inference at **`8.3×` fewer FLOPs than `5× Deep Ensemble`**.

### Benchmark 3B: Solver-Free 2nd-Order Parametric `PINN-AMR` vs. `PINN-RAR` & `PINN-RAD` (20 Unseen PDEs, `0` Solver Labels)
Trains purely from the 2nd-order viscous Burgers PDE residual $\mathcal{R}[\hat{u}] = \hat{u}_t + \hat{u}\hat{u}_x - 0.0035\,\hat{u}_{xx} = 0$ over 4D parametric space $(x, t, \alpha_1, \alpha_2)$ (`4,000` collocation points = `2,200` uniform + `1,800` adaptive; hard IC & periodic BC ansatz across all models; **zero finite-volume solver labels during training**):

| Model | Inference FLOPs | 20K Candidate Scan | Relative $L_2$ Error | Unseen-PDE All MSE | **Shock-Front MSE** | Smooth MSE | Mesh Zoom |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `FourierMLP PINN (Uniform 4K)` | `23,976` | — | `0.1272 ± 0.0536` | `0.00681` | `0.12508` | `0.00240` | — |
| `ResNetMLP PINN (Uniform 4K)` | `23,976` | — | `0.1097 ± 0.0117` | `0.00435` | `0.06630` | **`0.00204`** | — |
| `PINN-RAR (DeepXDE Greedy, 2.2K+1.8K)` | `23,976` | `353.5 ms` *(autograd)* | `0.1155 ± 0.0049` | `0.00478` | `0.06089` | `0.00268` | — |
| `PINN-RAD (Adaptive Dist, 2.2K+1.8K)` | `23,976` | `389.9 ms` *(autograd)* | `0.1133 ± 0.0133` | `0.00466` | **`0.05707`** | `0.00270` | — |
| **`PINN-AMR (C² Quintic Gate, 2.2K+1.8K)`** | **`9,529`** | **`39.5 ms`** *(0 autograd!)* | **`0.1131 ± 0.0045`** | **`0.00458`** | **`0.05748`** | `0.00261` | **`d1: 13.8%`** |

![Benchmark 3B Solver-Free Parametric PINN-AMR](outputs/exp03b_solver_free_pinn_amr.png)

---

## 6. Experiment 04: Real Hardware *ContactNets* Cube-Tossing & MuJoCo `Hopper-v5` MPPI Control (`experiments/04_real_robotics_contact.py`)

To move beyond in-repo analytical simulators and test whether `NeuralAMRNet` holds up under **real physical motion-capture sensor noise** and **standard third-party robotics benchmarks with closed-loop control**, we evaluated 3 seeds across two external robotics suites:

### Benchmark 4A: Real Hardware *ContactNets* 3D Cube-Tossing Vicon Dataset (UPenn DAIR Lab, CoRL 2020)
Evaluates on the public UPenn DAIR Lab [**`DAIRLab/contact-nets`**](https://github.com/DAIRLab/contact-nets) real hardware dataset (Pfrommer et al., CoRL 2020): **`570` physical tosses (`59,383` real 148 Hz Vicon camera transitions)** of a `10.4 cm`, `0.37 kg` acrylic/wooden cube onto a rigid surface (`360` train tosses = `37,485` unlabelled frames; `90` val tosses; `120` held-out test tosses = `12,346` frames, `6.1%` stiff 3D corner/edge/face impacts $\|\Delta v\|_2 > 3.0$ and `93.9%` noisy ballistic flight / frictional rest). Each model predicts 6D velocity impulses $(\Delta v \in \mathbb{R}^3, \Delta\omega \in \mathbb{R}^3)$ from 16D $\mathrm{SE}(3)$-invariant state features $[z, R(q) \in \mathbb{R}^9, v \in \mathbb{R}^3, \omega \in \mathbb{R}^3]$ under a **`9,000`-frame (`24%`) active label budget** (`5,000` uniform + `4,000` active pool queries) and rolls out **`45`-step (`0.30 s`) closed-loop $\mathrm{SE}(3)$ quaternion trajectories** across all 120 unseen real tosses:

| Model | Impact Enrich | Active FLOPs | All 1-Step MSE | **Real 3D Impact MSE** | **Noisy Flight/Rest MSE** | **45-Step Pos L2 (cm)** | **45-Step $\mathrm{SO}(3)$ Err** | Mesh Zoom |
| :--- | :---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `ResNetMLP (Small, Uniform 9K)` | `6.0%` | `9,600` | `1.0705 ± 0.0454` | `11.8253` | `0.36700` | `1.33 ± 0.06 cm` | `24.0°` | — |
| `FlatMoE (6×36, top-2, Uniform 9K)` | `6.0%` | `8,544` | `1.1056 ± 0.0258` | `11.4931` | `0.42615` | `1.47 ± 0.06 cm` | `27.4°` | — |
| `ResNetMLP (Med, Uniform 9K)` | `6.0%` | `25,704` | `1.1313 ± 0.0439` | `11.9607` | `0.42295` | `1.45 ± 0.06 cm` | `27.1°` | — |
| `MultiScaleFourierMLP (Uniform 9K)` | `6.0%` | `25,704` | `1.2539 ± 0.0363` | `12.3856` | `0.52571` *(overfits noise!)* | `1.33 ± 0.01 cm` | `25.7°` | — |
| `ResNetMLP (Large, Uniform 9K)` | `6.0%` | `49,552` | `1.0951 ± 0.0172` | `11.7803` | `0.39618` | `1.36 ± 0.07 cm` | `26.5°` | — |
| `NeuralAMR (Static Uniform 9K)` | `6.0%` | `14,636` | `1.1551 ± 0.0238` | `12.3678` | `0.42168` | `1.30 ± 0.01 cm` | `24.5°` | `d1:12.8%, d2:2.0%` |
| **`NeuralAMR (Active Gate, 5K+4K)`** | **`29.4%`** | **`14,479`** | **`0.9805 ± 0.0294`** *(best 1×!)* | **`10.8824`** *(best 1×!)* | **`0.33275`** *(best 1×!)* | **`1.21 ± 0.03 cm`** | **`24.0°`** *(best 1×!)* | **`d1:11.7%, d2:2.2%`** |
| `ResNetMLP (Large) + ActiveAMR Data` | `29.4%` | `49,552` | `1.0701 ± 0.0189` | `11.0616` | `0.41653` *(overfits noise)* | `1.20 ± 0.03 cm` | `25.3°` | *(3.42× more FLOPs)* |
| *Oracle:* `DeepEnsemble (5× Med, Active)` | `33.1%` | `128,520` | `0.8034 ± 0.0080` | `9.0359` | `0.26489` | `0.98 ± 0.02 cm` | `21.4°` | *(8.88× more FLOPs)* |
| *Ceiling:* `ResNetMLP (Large, Full 37.5K)` | `6.0%` | `49,552` | `0.9108 ± 0.0099` | `9.8937` | `0.32317` | `1.06 ± 0.06 cm` | `22.7°` | *(4.16× more labels)* |

![Benchmark 4A Real Hardware ContactNets 3D Cube Tossing](outputs/exp04a_contactnets_real_hardware.png)

**Crucial Real-Hardware Discovery — Real Vicon Noise Reverses the Clean-Sim Dense Advantage:**
In noiseless simulation (`2B`, `3A`, `4B`), `ResNetMLP (Large) + ActiveAMR Data` reaches lower 1-step MSE than `NeuralAMR (Active Gate)` at `3.3–4.3×` higher FLOPs. On **real physical Vicon camera hardware**, `NeuralAMR (Active Gate)` (`0.9805` All MSE, `10.88` Impact MSE, `0.3328` Smooth MSE, `24.0°` $\mathrm{SO}(3)$ error @ `14,479` FLOPs) **beats `ResNetMLP (Large) + ActiveAMR Data` (`1.0701` All MSE, `11.06` Impact MSE, `0.4165` Smooth MSE, `25.3°` $\mathrm{SO}(3)$ error @ `49,552` FLOPs) across all 3 seeds!** Because finite-difference Vicon camera velocities inject high-frequency measurement jitter everywhere, wide global networks (`ResNetMLP Med/Large`) and especially `MultiScaleFourierMLP` (`0.5257` Smooth MSE — **`58%` worse** than `NeuralAMR`) memorize sensor noise across the `93.9%` smooth flight/rest bulk. By contrast, `NeuralAMR`'s compact `CoarseTrunk` acts as a natural low-frequency denoiser over free flight (`g_1 = 0` on `88.3%` of frames) while unlocking high-frequency Fourier cores strictly on the `6.1%` physical 3D impacts (`4.9×` unsupervised impact enrichment with `0` contact labels).

### Benchmark 4B: MuJoCo `Hopper-v5` Active World-Model Learning & Closed-Loop MPPI Control
Trains 14D $\to$ 11D world models on `gymnasium[mujoco]` **`Hopper-v5`** under a strict **`10,000`-step MuJoCo simulator budget** (`6,000` uniform + `4,000` active queries from a `24,000`-candidate pool; `0` MuJoCo `data.ncon` contact flags exposed during training), evaluates 1-step accuracy on `2,500` unseen transitions (`18.6%` true foot/ground contact `ncon > 0`, `81.4%` aerial phase), and deploys each learned world model inside a **closed-loop MPPI controller** (`384 × 12 = 4,608` rollouts per control tick) inside the live MuJoCo `Hopper-v5` simulator:

| Model | Contact Enrich | Active FLOPs | All 1-Step MSE | **Foot-Contact MSE** | Aerial MSE | **Closed-Loop MPPI Return** | **Real MPPI Control Hz** | Mesh Zoom |
| :--- | :---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `ResNetMLP (Small, Uniform 10K)` | `18.8%` | `20,832` | `0.0123 ± 0.0002` | `0.0347` | `0.00716` | `148.4 ± 3.7` | `86.6 Hz` | — |
| `ResNetMLP (Med, Uniform 10K)` | `18.8%` | `60,648` | `0.0089 ± 0.0005` | `0.0236` | `0.00548` | `132.6 ± 14.6` | `56.0 Hz` | — |
| `MultiScaleFourierMLP (Uniform 10K)` | `18.8%` | `60,648` | `0.0096 ± 0.0005` | `0.0257` | `0.00594` | `135.1 ± 10.5` | `50.6 Hz` | — |
| `ResNetMLP (Large, Uniform 10K)` | `18.8%` | `137,472` | `0.0074 ± 0.0002` | `0.0195` | `0.00465` | `140.2 ± 2.0` | `38.7 Hz` | — |
| `DeepEnsemble (5× Med, Active 6K+4K)` | `75.1%` | `225,360` | `0.0061 ± 0.0001` | `0.0158` | `0.00392` | `142.0 ± 3.1` | `15.6 Hz` | — |
| `NeuralAMR (Static Uniform 10K)` | `18.8%` | `32,918` | `0.0154 ± 0.0003` | `0.0402` | `0.00974` | `134.2 ± 27.6` | `23.2 Hz` | `d1:19.4%, d2:4.7%` |
| **`NeuralAMR (Active Gate, 6K+4K)`** | **`72.8%`** | **`32,019`** | `0.0110 ± 0.0002` | **`0.0272`** *(-32% vs Static)* | `0.00726` | **`145.6 ± 4.2`** | **`23.6 Hz`** *(1.51× Ensemble)* | **`d1:17.6%, d2:4.0%`** |
| **`ResNetMLP (Large) + ActiveAMR Data`** | **`72.8%`** | `137,472` | **`0.0059 ± 0.0001`** *(best!)* | **`0.0151`** *(beats 5× PETS!)* | **`0.00378`** *(best!)* | **`144.7 ± 4.4`** | **`37.5 Hz`** *(2.40× Ensemble)* | — |

![Benchmark 4B MuJoCo Hopper-v5 Active World-Model & MPPI Control](outputs/exp04b_mujoco_hopper_mppi.png)

---

## 7. Honest Takeaways & Scientific Clarity From the Cross-Ablations

1. **De-Confounded Static vs. Active Gain (Identical Hyperparameters):** Holding architecture, widths, and weight decay strictly identical, MIS-weighted Active Gate collocation cuts `NeuralAMR`'s Shock MSE by **`50%`** (`2A`), Stiff Contact MSE by **`59%`** (`2B`), Real Vicon 3D Impact MSE by **`12%`** (`4A`), and MuJoCo `Hopper-v5` Foot-Contact MSE by **`32%`** (`4B`, lifting MPPI hopping return from `134.2 ± 27.6` $\to$ **`145.6 ± 4.2`**).
2. **Real Sensor Noise vs. Clean Simulation (When Localized Gating Beats Wide Dense Networks Outright):**
   - In **noiseless simulation** (`2A`, `2B`, `3A`, `4B`), distilling `NeuralAMR`'s gate-acquired buffer into `ResNetMLP (Large) + ActiveAMR Data` achieves the lowest 1-step & contact MSE in every table—**beating even a `5× PETS Deep Ensemble`** on both 12D Contact (`0.0321` vs. `0.0362` in `3A`) and MuJoCo `Hopper-v5` (`0.0151` vs. `0.0158` Contact MSE at **`2.4×` faster MPPI control Hz** in `4B`).
   - On **real physical Vicon camera hardware** (`4A`), `NeuralAMR (Active Gate)` **beats `ResNetMLP (Large) + ActiveAMR Data` outright** (`0.9805` vs. `1.0701` All MSE; `10.88` vs. `11.06` Impact MSE; `0.3328` vs. `0.4165` Smooth MSE) at **`3.4×` fewer FLOPs**, proving that gating high-frequency capacity away from noisy smooth regimes acts as an structural inductive-bias regularizer against real sensor jitter.
3. **Candid Eager-Python Dispatch Hardware Crossover (`B = 384` vs. `B = 32,768`):**
   - On large field/rollout batches (`B = 32,768` in `2A`), `NeuralAMR`'s `3.9×` FLOP reduction translates directly into **`2.15×` faster real wall-clock latency** (`46.6 ms` vs. `99.4 ms` for `ResNetMLP Large`).
   - Conversely, at small batch and narrow width (`B = 384, width = 48–56` in `4B` MPPI), eager PyTorch per-level boolean gather/scatter (`active_idx[open_mask]`) incurs Python dispatch overhead, running at `23.6 Hz` (`1.51×` faster than `5× DeepEnsemble`'s `15.6 Hz`, despite `7.0×` fewer FLOPs, and slower in wall-clock Hz than a single fused `[384 × 128]` dense GEMM at `37.5–38.7 Hz`). Quantifying this exact `(Batch Size × Hidden Width × Active Duty Cycle)` wall-clock crossover and providing a `torch.compile`-friendly static-shape mode are key systems targets.

