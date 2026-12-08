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

## 4. Honest Takeaways, Limitations & Next Steps

### What Genuinely Worked
1. **True High-D Manifold AMR where $2^D$ octrees and global Fourier networks fail:** In 12D with 4 distractor noise dimensions (1B), classical spatial partitioning collapsed (`0.194`) and global high-frequency wavelets (`MultiScaleFourierMLP`) severely overfit noise (`0.0258`). `NeuralAMRNet` autonomously discovered the curved oblique boundary layer (`14.5%`) and stiff core (`1.7%`), achieving the lowest error (`0.00855`) at `3.3×` FLOP compression (`9.6K` vs. `31.7K`).
2. **Zero false splits on homoscedastic noise (1C):** Pairing within-batch gradient cancellation with the $\kappa = 3.0$ Gaussian kurtosis boundary prevented **100% of false subdivisions** across all seeds when no localized multi-scale structure existed.
3. **Subspace-inherited wavelets matter in high-D:** Having `RefinementCore` build $\sin(\omega_d \cdot)$ primarily from the coarse trunk's denoised features $h_{d-1}$ (trained on 100% of data) reduced 12D Test MSE from `0.01097` to `0.00855` by preventing sparse deep pockets ($N_d = p_d N$) from overfitting raw noise coordinates.

### Honest Limitations & Open Research Questions
1. **Theoretical Active FLOPs vs. GPU Wall-Clock Latency:** On CPU single-thread execution, dynamic sub-batch indexing (`x[open_mask]`) already reduces wall-clock step time when zoom rates are `< 20%`. However, on GPUs at small hidden widths (`width = 24–32`), index gather/scatter kernel launches outweigh dense matmul savings until block widths or sequence/point-cloud batch sizes are much larger (`B >= 4096` or `width >= 256`, e.g., grouped GEMM / Triton block-sparse kernels).
2. **Total Parameter Footprint:** While *Active FLOPs* compress by `3.3×–3.7×`, *stored parameters* grow linearly with spawned levels (`11K–17K` params vs. `5.7K–8.8K` for `ResNetMLP Med`). On memory-constrained tasks where total parameter count (rather than active FLOPs or noise isolation) is the primary bottleneck, low-rank or shared-basis refinement cores may be needed.
3. **High-Impact Real-World Domains to Test Next:**
   - **Stiff Robotics Contact & Hybrid Dynamical Systems** (e.g., MuJoCo / Brax state-transition models with smooth free-flight and stiff `12D–24D` frictional contact manifolds).
   - **High-Dimensional PDE Surrogates & Neural Operators / PINNs** with moving shock fronts (Burgers', compressible Euler, Hamilton-Jacobi-Bellman value functions with sharp kinks).
   - **Adaptive Token / Patch Refinement** in dense coordinate fields, point clouds, or long-context sequences where `B` is naturally tens of thousands of tokens/points per forward pass (making `x[open_mask]` immediately wall-clock faster on GPU).
