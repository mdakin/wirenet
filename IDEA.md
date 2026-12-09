# Neural AMR: Manifold-Localized Adaptive Mesh Refinement in Neural Networks

> **Status:** Clean Path-A reboot complete (`main` refocused on Neural Adaptive Mesh Refinement; earlier micro-DAG & continual-learning detour archived on `archive/continual-detour`). All claims below are backed by 3-seed falsification experiments (`experiments/01_multiscale_probe.py`) and unit-tested mathematical invariants (`tests/test_wirenet.py`).

---

## 1. Motivation & Where This Sits in the Literature

Standard neural networks (MLPs, ResNets, Transformers) apply **uniform depth, uniform width, and uniform spectral bandwidth everywhere**. Whether a sample lies in a flat, smooth region covering 85% of the domain or right on a stiff shock front / sharp singularity covering 3% of the domain, it pays the exact same FLOPs and shares the exact same global weights.

Three existing paradigms address parts of this problem, leaving a clear gap:

1. **Classical Spatial AMR & Grid/Octree INRs** (*Berger & Oliger 1984*, *ACORN*, *Instant-NGP*):
   Subdivide space recursively where error is high, **but partition ambient coordinates via $2^D$ trees**. This works in 2D/3D ($2^2 = 4, 2^3 = 8$), and collapses in $D = 12+$ ($2^{12} = 4,096$ cells at depth 1; $16.7\text{M}$ cells at depth 2—useless for 12D robot contact dynamics, high-D PDEs, or noisy state spaces).
2. **Dynamic Network Growth** (*Net2Net*, *GradMax*, *Firefly*):
   Start small and grow neurons/layers when gradient bottlenecks appear, **but grow uniformly**—every easy input pays the newly added FLOPs forever.
3. **Flat Conditional Compute** (*Top-$k$ MoE*, *Mixture-of-Depths*):
   Pre-allocate fixed expert capacity upfront and rely on **load-balancing losses that force uniform routing**—the exact opposite of AMR, where 85–95% of smooth states *should* exit cheaply at depth 0 while 2–15% stiff/singular states zoom 1–2 levels deeper.
4. **Spectral Bias Isolation:**
   Standard MLPs exhibit strong low-frequency spectral bias. Injecting high-frequency features *globally* (e.g., global Fourier/SIREN layers) costs dense FLOPs everywhere and severely overfits high-dimensional noise across smooth regions.

**Neural AMR (`NeuralAMRNet`)** bridges dynamic growth and localized conditional compute: it starts as a compact, low-frequency coarse residual network ($d = 0$) and **autonomously grows nested, high-frequency local refinement levels ($d = 1, 2, \dots$) directly on high-error manifolds in arbitrary dimension $D$**.

![Neural AMR High-Level Concept](outputs/wirenet_concept.png)

*(Why we dropped the earlier `WireDAG` micro-MLP wiring: Experiment 01 on the archived branch showed that fragmenting a network into narrow 12D micro-MLPs with $L_0$-gated cross-layer wires pays a heavy rank-bottleneck tax compared to a clean pre-norm residual stream, which already provides 0-hop skip highways for free.)*

---

## 2. Mathematical Formulation (Four Core Mechanisms)

At refinement depth $L$, `NeuralAMRNet` (`src/wirenet/amr.py`) represents:
$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} G_d(x) \cdot \Delta f_d\big(x, h_{d-1}(x)\big), \qquad G_d(x) = \prod_{k=1}^{d} g_k\big(x, h_{k-1}(x)\big)$$

Naïve neural subdivision fails due to four subtle traps (which we hit and diagnosed):
1. Measuring gradient variance *across* steps on batch-averaged gradients cancels within-batch opposing pulls by $1/B$.
2. Uniform homoscedastic noise also produces opposing gradients, causing naïve conflict triggers to hallucinate splits on pure IID noise.
3. Joint end-to-end training lets $f_0$ and $\Delta f_1$ **co-adapt** across smooth regions, preventing gates from shutting off; conversely, penalizing $g_d$ directly before a zero-initialized $\Delta f_d$ locks onto high-frequency phases causes a **chicken-and-egg deadlock** where gates close over the sharpest pockets first.
4. In high-D noisy spaces ($D = 12$), deep AMR pockets contain fewer training samples ($N_d = p_d N$), so projecting raw noisy coordinates directly into high-frequency $\sin(\omega_d W x)$ overfits distractor dimensions.

Here is how `NeuralAMRNet` resolves all four from first principles:

### A. Single-Pass Within-Batch Gradient Conflict + Kurtosis Trigger (`src/wirenet/conflict.py`)
For any linear layer $z_i = W a_i + b$ evaluated on a batch of $B$ samples with backpropagated output sensitivities $u_i = \partial \mathcal{L} / \partial z_i$, sample $i$'s effective parameter gradient $v_i = B\,(u_i a_i^T, u_i)$ satisfies $\frac{1}{B}\sum_{i=1}^B v_i = (\nabla_W \mathcal{L}, \nabla_b \mathcal{L}) = \bar{g}$, and its exact squared norm is:
$$\|v_i\|_2^2 = B^2 \|u_i\|_2^2 \left(\|a_i\|_2^2 + \mathbb{I}[\text{bias}]\right)$$
Via lightweight tensor hooks ($O(B(D_{\text{in}} + D_{\text{out}}))$ overhead, verified to `< 1e-4` against per-sample backprop in `tests/test_wirenet.py`), the active frontier tracks:
1. **Directional Conflict Ratio:**
   $$\rho_{\text{conflict}} = 1 - \frac{\|\bar{g}\|_2^2}{\frac{1}{B}\sum_{i=1}^B \|v_i\|_2^2 + \varepsilon} \in [0, 1]$$
   Low during coherent global descent; approaches `1.0` when opposing sample pulls cancel out.
2. **Residual Error Kurtosis (Noise Immunity):**
   $$\kappa_{\text{err}} = \frac{\mathbb{E}[r_i^4]}{\big(\mathbb{E}[r_i^2]\big)^2}$$
   For any 1D homoscedastic Gaussian noise $r_i \sim \mathcal{N}(0, \sigma^2)$ (independent of $\sigma$ and $D$), $\kappa_{\text{err}} \equiv \mathbf{3.0}$. For a localized multi-scale pocket covering fraction $p$ of the manifold, $\kappa_{\text{err}} \sim 1/p \gg 3.0$.
   **Trigger Rule:** Subdivide $d \to d+1$ only when $\rho_{\text{conflict}} \ge 0.78$ **and** $\kappa_{\text{err}} \ge 4.2$—requiring **zero hardcoded split epochs or pruning quotas**.

### B. Decoupled Multi-Resolution Supervision + Neural A-Posteriori Error Gating (`src/wirenet/gates.py`)
Each coarse level optimizes global error independently via stop-gradient decoupling ($\text{sg}(\hat{y}_{d-1}), \text{sg}(h_{d-1})$), so $f_0$ never offloads smooth background work onto finer levels.

Instead of driving $g_d$ via $\Delta f_d$ before $\Delta f_d$ converges, `LocalizedZoomGate` trains as a **self-supervised neural a-posteriori error estimator** (analogous to Berger-Oliger / Zienkiewicz-Zhu error indicators in PDEs), predicting via `pos_weight=2.0` binary cross-entropy whether parent squared residual exceeds $\tau_{\text{refine}} = 1.65$ times the active-region parent EMA MSE:
$$e_{d-1, i} > 1.65 \, \bar{e}_{d-1 \mid G_{d-1} > 0}, \qquad g_d(x) = \text{clamp}\big(2\sigma(z_d(x)) - 1,\; 0.0,\; 1.0\big)$$
- **Exact `0.0` Conditional Skip:** Whenever $z_d(x) \le 0$ (weighted error probability $\le 1/3$), $g_d(x) = \mathbf{0.0}$ identically. At inference, samples with $g_d(x) = 0$ exit immediately—skipping $\Delta f_d$ **and** all deeper gates/cores $d+1 \dots L$.
- **$\chi_1^2$ Homoscedastic Noise Floor:** For Gaussian background noise, $\mathbb{P}(\chi_1^2 > 1.65) = 0.199 < 1/3$, so the Bayes-optimal gate logit is negative ($g_d^*(x) = 0.0$) on noisy smooth regions while staying smoothly open across nodal zero-crossings inside oscillatory pockets.

### C. Function-Preserving Subspace-Inherited Wavelets (`src/wirenet/amr.py`)
Each `RefinementCore` at depth $d \ge 1$ pairs smooth parent-context features with dyadically scaled sinusoidal wavelets ($\omega_d = 2.5^d$) built primarily from the **parent's denoised representation $h_{d-1}$** plus a small-init raw-$x$ skip:
$$h_{\text{freq}} = \sin\!\Big(\omega_d \big(W_{fh}\, \text{sg}(h_{d-1}) + W_{fx}\, x\big)\Big), \qquad h_{\text{ctx}} = \text{SiLU}\big(W_x x + W_h\, \text{sg}(h_{d-1})\big)$$
Inheriting $h_{d-1}$ (which was denoised on 100% of $N$ training samples at $d=0$) lets deep pockets with $N_d = p_d N$ samples resolve high-frequency shockwaves without overfitting distractor noise dimensions. Zero-initializing the output head guarantees an **exact `0.0` function jump** (`< 1e-7`) upon subdivision.

---

## 3. Falsification Benchmarks & 3-Seed Results (`experiments/01_multiscale_probe.py`)

We evaluated `NeuralAMRNet` across 3 seeds (`[0, 1, 2]`) against uniform **`ResNetMLP`** scaling curves (Small / Med / Large), **`MultiScaleFourierMLP`** (applying the exact same frequencies `{1.0, 2.5, 6.25}` *globally everywhere*), **`FlatMoE`** (top-2 conditional compute with Switch load-balancing), **Classical Spatial Partitioning** (`CART / KD-Tree`), and single-factor ablations.

### Benchmark 1A: 2D Multi-Scale Adaptive Mesh Regression
Smooth global wave across $[-1, 1]^2$ + localized Level-1 high-frequency bump around `(0.35, 0.30)` + nested Level-2 sharp pocket around `(0.42, 0.36)` (`4,000` train / `2,000` test).

| Model | Params | Active FLOPs (Max) | Test MSE (3 Seeds) | Autonomous Mesh / Notes |
| :--- | ---: | ---: | :--- | :--- |
| `ResNetMLP (Small)` | 1,881 | `3,320` (`3,320`) | `0.00155 ± 0.00038` | Spectral bias stalls on pocket |
| `ResNetMLP (Med)` | 5,689 | `10,584` (`10,584`) | `0.00114 ± 0.00012` | Uniform dense baseline |
| `ResNetMLP (Large)` | 11,545 | `21,944` (`21,944`) | `0.00123 ± 0.00025` | 6.6× FLOPs, still spectrally limited |
| `FlatMoE (6×26, top-2)` | 4,860 | `3,040` (`9,120`) | `0.00937 ± 0.00258` | Load-balancing prevents focal zoom |
| `MultiScaleFourierMLP (Global)` | 5,689 | `10,584` (`10,584`) | `0.00046 ± 0.00028` | Global high-freq everywhere |
| `NeuralAMR (Ablation: Co-Adapted)` | 9,623 | `5,707` (`17,561`) | `0.00085 ± 0.00043` | No detach; `d2` fails to open (`0.0%`) |
| `NeuralAMR (Ablation: Uniform g=1)` | 9,215 | `16,840` (`16,840`) | `0.00033 ± 0.00007` | No early exit (`100%` open everywhere) |
| **`NeuralAMR (Self-Refining d≤2)`** | **11,229** | **`5,540`** (`20,520`) | **`0.00044 ± 0.00008`** | **`Lvls: 2.0` (`d1: 5.4%, d2: 0.6%`) — `3.7×` FLOP compression** |

![Benchmark 1A 2D Multi-Scale AMR Diagnostics](outputs/exp01_task1a_multiscale_amr.png)

**What happened on 1A:**
- Starting from a `3.3K`-FLOP coarse trunk, `NeuralAMRNet` autonomously detected localized bottlenecks at **epoch 25** (`conflict_ratio = 0.993, kurtosis = 25.1`) and **epoch 50** (`conflict_ratio = 0.995, kurtosis = 4.34`), carving a nested 2-level spatial mesh directly over `(0.35, 0.30)` and `(0.42, 0.36)` (Panel 2 above).
- It achieved **`2.6×` lower MSE than `ResNetMLP (Med)` at `1.9×` fewer Active FLOPs** (`0.00044` @ `5.5K` vs. `0.00114` @ `10.6K`), **`2.8×` lower MSE than `ResNetMLP (Large)` at `4.0×` fewer FLOPs**, and matched `MultiScaleFourierMLP` (`0.00046` @ `10.6K`) at **half the Active FLOPs** and `3.5×` lower seed variance.
- Compared to the archived micro-DAG `Fractal WireDAG` on the exact same task (`0.00560` MSE @ `9,692` FLOPs, `97.2%` zoom), removing micro-DAG width fragmentation and fixing co-adaptation reduced Test MSE by **`12.7×`** at **`43%` fewer Active FLOPs**.

---

### Benchmark 1B: 12D Curved Oblique Shock / Contact Manifold + 4D Distractor Noise
8 physical state dimensions + **4 pure high-variance Gaussian noise dimensions** ($\sigma = 1.2$). Smooth free-flight potential everywhere, plus a Level-1 boundary layer (`~18%` volume) and nested Level-2 stiff shock core (`~4.5%` volume) along a **curved oblique hypersurface** $\phi(x) = u_1^T x_{1:8} + 0.4(u_2^T x_{1:8})^2 - 0.35 = 0$ (`6,000` train / `2,000` test).

| Model | Params | Active FLOPs (Max) | Test MSE (3 Seeds) | Autonomous Mesh / Notes |
| :--- | ---: | ---: | :--- | :--- |
| `Spatial Partition Tree (CART/KD)` | 1,022 | `15` (`256`) | `0.19374 ± 0.00000` | Axis-aligned spatial splits fail in 12D |
| `FlatMoE (6×32, top-2)` | 9,108 | `5,904` (`17,712`) | `0.06678 ± 0.00586` | Uniform routing fails on shock core |
| `MultiScaleFourierMLP (Global)` | 8,801 | `16,632` (`16,632`) | `0.02579 ± 0.00238` | **Global high-freq overfits 4D noise (`2.7×` worse!)** |
| `ResNetMLP (Small)` | 2,881 | `5,232` (`5,232`) | `0.00962 ± 0.00041` | Smooth fit; misses sharp shock core |
| `ResNetMLP (Med)` | 8,801 | `16,632` (`16,632`) | `0.01102 ± 0.00053` | Extra uniform width overfits noise dims |
| `ResNetMLP (Large)` | 17,921 | `34,432` (`34,432`) | `0.01234 ± 0.00198` | Further global noise overfitting |
| `NeuralAMR (Ablation: Uniform g=1)` | 14,403 | `26,864` (`26,864`) | `0.00857 ± 0.00128` | `2.8×` more FLOPs than localized AMR |
| **`NeuralAMR (Self-Refining d≤2)`** | **17,037** | **`9,600`** (`31,744`) | **`0.00855 ± 0.00118`** | **Best overall (`d1: 14.5%, d2: 1.7%`) — `3.3×` FLOP compression** |

---

### Benchmark 1C (Null / Falsification Control): 8D Globally Smooth + Homoscedastic Noise
Globally smooth 8D target corrupted everywhere by uniform Gaussian noise ($\sigma = 0.20$, zero localized pockets), evaluated against clean ground-truth $f_{\text{smooth}}(x)$ so overfitting noise increases Test MSE.

| Model | Params | Active FLOPs | Clean Test MSE (3 Seeds) | Splits Triggered |
| :--- | ---: | ---: | :--- | :---: |
| `ResNetMLP (Small)` | 2,785 | `5,040` | `0.00381 ± 0.00067` | — |
| `ResNetMLP (Large)` | 13,665 | `26,096` | `0.00562 ± 0.00025` | — *(overfits noise)* |
| `MultiScaleFourierMLP (Global)` | 8,625 | `16,280` | `0.01762 ± 0.00194` | — *(severe noise overfitting)* |
| **`NeuralAMR (Self-Refining d≤2)`** | **2,785** | **`5,040`** | **`0.00394 ± 0.00012`** | **`0.0 / 2` across all 3 seeds!** |

![Benchmark 1B 12D Shock Manifold & 1C Null Control](outputs/exp01_highd_and_null_control.png)

---

## 4. Experiment 02: Non-Synthetic Physical Stiffness (`experiments/02_physical_stiffness.py`)

Synthetic multi-scale targets built from `sin`/`cos` pockets can accidentally favor periodic wavelets. To test `NeuralAMRNet` on **real, non-periodic physical discontinuities and unilateral kinks**, we built two differential-equation benchmarks across 3 seeds (`[0, 1, 2]`):

1. **Benchmark 2A — 5D Parametric Viscous Burgers' Shockwave PDE Surrogate $u(x, t;\, \log\nu, \alpha_1, \alpha_2)$:**
   Integrates $u_t + \partial_x(\frac{1}{2}u^2) = \nu u_{xx}$ via 2nd-order TVD MUSCL-Godunov finite volumes + exact FFT viscous diffusion across $\nu \in [0.0018, 0.045]$ (`25×` Reynolds span) and wave amplitude/phase parameters. Budget: **`12,000` spacetime evaluations** across `240` training PDE trajectories; evaluated on **`60` completely unseen test PDE trajectories** (`4.6%` sharp shock-front volume $|u_x| > 5$) plus **real wall-clock latency** on a `32,768`-point $(x, t)$ grid.
2. **Benchmark 2B — 12D Planar Rigid-Body Frictional Contact World Model $(s_t, a_t, \text{terrain}) \to \Delta s$:**
   Simulates a 3-DoF rigid rod (`[x, y, θ, vx, vy, ω]`) under 3D thruster forces (`[ux, uy, u_τ]`) over sloped frictional terrain (`[slope, offset, μ]`, `12D -> 6D`), integrated with `40` stiff Hunt-Crossley / Coulomb stick-slip substeps (`14.5%` ground impacts, `85.5%` ballistic free-flight). Budget: **`7,000` physics simulator calls**; evaluated on `2,000` unseen transitions **and** `64` held-out **20-step closed-loop bounce rollouts**.

### The Finite-Sample AMR Paradox & Importance-Weighted Active Gate Collocation

Testing on 12D Rigid-Body Contact uncovered a fundamental statistical distinction between classical PDE AMR and fixed-dataset ML:
- **On a fixed static dataset (`N = 7,000` uniform 12D transitions):** Zooming into a `14.5%` contact pocket leaves only $N_1 = 1,015$ contact samples in $\mathbb{R}^{12}$ ($1,015^{1/12} \approx 1.78$ samples/axis). `CoarseTrunk` partially memorizes those `1,015` points (`Train Contact MSE = 0.067` vs. `Test = 0.114`), leaving biased in-sample residuals for child cores (*analogous to target leakage in unregularized gradient boosting*).
- **The Active AMR Solution (Same Total Physics Budget, Zero Labels):** Because `LocalizedZoomGate` discovers **`97.6%` of true physical contact transitions** (`1.6%` false-positive rate on free-flight) with **zero contact labels**, `NeuralAMR (Active Gate)` spends the first `~57%` of the physics budget uniformly (`4,000` calls in 2B; `7,000` in 2A) to train `CoarseTrunk` + `gate_1`, then uses `gate_1(x) > 0` to direct the remaining `~43%` of the budget (`3,000` calls in 2B; `5,000` in 2A) directly onto high-error manifolds—applying unbiased Farquhar importance weights ($w_{\text{IS}} = p_{\text{base}}$) to `CoarseTrunk` & `gate_1` while `RefinementCore` trains at full weight on fresh out-of-sample pocket queries (`sample_weights` in [`compute_training_loss`](src/wirenet/amr.py)).

### Benchmark 2A Results: 5D Parametric Viscous Burgers' Shockwave PDE (3 Seeds, Unseen PDEs)

| Model | Budget | Params | Active FLOPs | 32K-Grid Latency | Unseen-PDE All MSE | **Shock-Front MSE** | Smooth MSE | Mesh Zoom |
| :--- | :---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `ResNetMLP (Small)` | 12K Unif | 3,147 | `5,720` | `22.7 ms` | `0.00137 ± 0.00015` | `0.02170` | `0.00039` | — |
| `ResNetMLP (Med)` | 12K Unif | 9,247 | `17,480` | `41.2 ms` | `0.00119 ± 0.00013` | `0.02064` | `0.00024` | — |
| `ResNetMLP (Large)` | 12K Unif | 18,547 | `35,640` | `62.0 ms` | `0.00084 ± 0.00006` | `0.01313` | `0.00024` | — |
| `MultiScaleFourierMLP (Global)` | 12K Unif | 9,247 | `17,480` | `45.8 ms` | **`0.00081 ± 0.00012`** | `0.01467` | **`0.00014`** | — |
| `FlatMoE (6×32, top-2)` | 12K Unif | 7,722 | `4,924` | `52.3 ms` | `0.00447 ± 0.00051` | `0.05530` | `0.00200` | — |
| `NeuralAMR (Ablation: Uniform g=1)` | 12K Unif | 7,881 | `14,456` | `77.1 ms` | `0.00121 ± 0.00020` | `0.01999` | `0.00029` | `100% / 100%` |
| `NeuralAMR (Static 12K Dataset)` | 12K Unif | 10,147 | `8,789` | `41.7 ms` | `0.00130 ± 0.00007` | `0.02058` | `0.00036` | `d1:14.3%, d2:1.6%` |
| **`NeuralAMR (Active Gate, Same 12K)`** | **7K+5K Gate** | **15,403** | **`9,315`** | **`41.3 ms`** | **`0.00082 ± 0.00027`** | **`0.00921`** | `0.00041` | **`d1:12.3%, d2:1.3%`** |

![Benchmark 2A Parametric Burgers Shockwave PDE](outputs/exp02a_burgers_shock_pde.png)

### Benchmark 2B Results: 12D Rigid-Body Frictional Contact Dynamics + 20-Step Rollouts (3 Seeds)

| Model | Budget | Params | Active FLOPs | 1-Step All MSE | **Stiff Contact MSE** | Free-Flight MSE | **20-Step Rollout L2** | Mesh Zoom |
| :--- | :---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- |
| `ResNetMLP (Small)` | 7K Unif | 3,954 | `7,280` | `0.01882 ± 0.00109` | `0.1166` | `0.00224` | **`0.8810 ± 0.1246`** | — |
| `ResNetMLP (Med)` | 7K Unif | 10,614 | `20,160` | `0.01344 ± 0.00134` | `0.0862` | `0.00110` | `1.0173 ± 0.0554` | — |
| `ResNetMLP (Large)` | 7K Unif | 20,474 | `39,440` | **`0.01171 ± 0.00100`** | `0.0755` | **`0.00090`** | `1.2245 ± 0.2395` *(drifts)* | — |
| `MultiScaleFourierMLP (Global)` | 7K Unif | 10,614 | `20,160` | `0.01815 ± 0.00217` | `0.1167` | `0.00144` | `1.0904 ± 0.0923` | — |
| `FlatMoE (6×34, top-2)` | 7K Unif | 11,130 | `7,216` | `0.02824 ± 0.00365` | `0.1677` | `0.00458` | `1.2644 ± 0.2232` | — |
| `NeuralAMR (Ablation: Uniform g=1)` | 7K Unif | 9,374 | `17,368` | `0.01679 ± 0.00228` | `0.1032` | `0.00212` | `0.9683 ± 0.0820` | `100% / 100%` |
| `NeuralAMR (Static 7K Dataset)` | 7K Unif | 8,007 | `10,518` | `0.01768 ± 0.00263` | `0.1071` | `0.00252` | `1.0441 ± 0.1025` | `d1:15.7%` |
| **`NeuralAMR (Active Gate, Same 7K)`** | **4K+3K Gate** | **11,197** | **`11,242`** | **`0.01174 ± 0.00052`** | **`0.0607`** | `0.00343` | **`0.9378 ± 0.0383`** *(min var)* | **`d1:13.7%`** |

![Benchmark 2B 12D Rigid-Body Frictional Contact & Closed-Loop Rollouts](outputs/exp02b_rigid_contact_dynamics.png)

---

## 5. Honest Takeaways, Limitations & Where Neural AMR Wins

### What Genuinely Worked
1. **Unsupervised Physical Event & Shock Discovery:** With zero contact or shock labels, `LocalizedZoomGate` zoomed on **`97.6%` of true 12D physical contact transitions** (`1.6%` false-zoom on free-flight), enriched active contact simulator queries from `14.5%` $\to$ **`88.0%`** (`6.1×`), and tracked moving spacetime Burgers' shocks on unseen PDE trajectories (`4.6%` $\to$ `14.3%` shock-front enrichment).
2. **Coupling Architecture Growth + Active Simulator Collocation:** Under an **identical physics budget**, `NeuralAMR (Active Gate)` achieved the **lowest Shock-Front MSE (`0.00921`)** on unseen Burgers' PDEs (**`30%` lower shock error than `ResNetMLP Large` at `3.8×` fewer FLOPs and `1.5×` faster real wall-clock latency: `41.3 ms` vs. `62.0 ms`**) and the **lowest 12D Stiff Contact MSE (`0.0607`)** (**`20%` lower than `ResNetMLP Large`'s `0.0755` at `3.5×` fewer FLOPs** while cutting 20-step rollout drift from `1.2245` down to `0.9378 ± 0.0383`).
3. **Noise Immunity & Zero False Splits:** On noisy 12D targets (1B) and smooth + IID noise controls (1C), `NeuralAMRNet` beat global Fourier networks by `3×–4.5×` and triggered **`0.0` false splits** across all seeds.

### Honest Limitations (Where Uniform Networks Still Tie or Win)
1. **Fixed Offline High-D Datasets Without Simulator Access:** When data is fixed offline and sparse in high dimensions (`Static 7K` in 2B, only `1,015` contact points in $\mathbb{R}^{12}$), a single wide shared `ResNetMLP (Large)` regularizes better across all `7,000` points on 1-step MSE (`0.0117` vs. `0.0177` static AMR), even though its closed-loop rollouts drift more (`1.225` vs. `1.044`). Neural AMR shines brightest when either (a) sample density covers the pocket (2D/5D fields, point clouds, images), (b) distractor noise penalizes global high-frequency networks (1B), or (c) the learned gate actively guides simulator/PDE collocation (2A, 2B).
2. **Dense GEMM Cache Efficiency at Small Widths:** On noiseless 5D PDEs, `MultiScaleFourierMLP` (`45.8 ms`) nearly matches `NeuralAMR`'s `41.3 ms` wall-clock latency despite `1.88×` more FLOPs because one dense `[32768 × 46]` matmul has zero mask-gather overhead. At larger hidden widths (`width >= 128–256`) or custom block-sparse kernels, the `3.5×` FLOP compression translates even more strongly to wall-clock latency.

