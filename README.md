# WireNet — Neural Adaptive Mesh Refinement (`NeuralAMR`)

**Manifold-Localized, $C^2$-Smooth Recursive Refinement & Unbiased Active Collocation for Multi-Scale Neural Networks.**

📄 **Read the complete mathematical formulation, ablations, synthetic falsification, and physical PDE/contact benchmarks:** [**`IDEA.md`**](IDEA.md)

![Neural AMR High-Level Concept](outputs/wirenet_concept.png)

`wirenet` is a PyTorch research library investigating **Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)** for inhomogeneously regular physical fields, PDEs, and hybrid dynamical systems ($D = 5\text{–}30$)—bridging **dynamic network growth** (*Net2Net*, *GradMax*, which grow capacity uniformly across all inputs), **conditional compute** (*MoE*, *Mixture-of-Depths*, which pre-allocate fixed experts and enforce uniform load-balancing), and **adaptive physics collocation** (where classical $2^D$ spatial octrees collapse in $D \ge 5$).

Instead of applying uniform width, depth, and spectral bandwidth everywhere, `NeuralAMRNet` starts as a compact, low-frequency coarse residual network ($d = 0$) and **autonomously spawns nested, multi-scale refinement levels** ($d = 1, 2, \dots$) only *when* and *where* localized representational bottlenecks appear:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

1. **Exact Weighted Conflict + Multi-Output Kurtosis Subdivision ([`ConflictMonitor`](src/wirenet/conflict.py)):** Reconstructs exact weighted within-batch per-sample gradient cancellation ($\rho_{\text{conflict}} = 1 - \|\bar{g}_{\tilde{w}}\|^2 / \mathbb{E}_{\tilde{w}}[\|g_i\|^2]$) in a single pass, paired with dimension-invariant MSE-weighted channel kurtosis ($\kappa_{\tilde{w}} \ge 4.2$, vs. universal $\kappa = 3.0$ for Gaussian noise in any output dimension $K \ge 1$) so the model refines localized pockets while refusing false splits on homoscedastic noise (`0/2` false splits across all seeds).
2. **$C^2$-Smooth Quintic Error Gating & Tikhonov Collar Compensation ([`LocalizedZoomGate`](src/wirenet/gates.py)):** Stop-gradient multi-resolution supervision prevents coarse/fine co-adaptation while each gate trains as a self-supervised a-posteriori error indicator passed through the quintic Hermite collar $\psi_{C^2}(t) = 6t^5 - 15t^4 + 10t^3$—preserving **exact `0.0`** ($z_d \le 0$) and **exact `1.0`** ($z_d \ge \ln 9$) with continuous 1st and 2nd spatial derivatives everywhere ($\nabla_x^2 \hat{y}$) and discovering **`98.6%` of true 12D physical contact transitions** (`0` contact labels).
3. **Unbiased Multiple Importance Sampling (MIS) Active Collocation & Solver-Free $C^2$ PINNs ([`NeuralAMRNet`](src/wirenet/amr.py)):** Resolves the **Finite-Sample AMR Paradox** ($N_d = p_d N$ sparsity inside high-dimensional pockets) by using $g_1(x) > 0$ to direct simulator/PDE queries under an **identical total sample budget** with exact Veach–Guibas balance-heuristic weights:
   - **Beats Greedy Ensemble Variance as an Acquisition Oracle:** Training `ResNetMLP (Large)` on `NeuralAMR`'s level-set gate buffer achieves lower 1-step (`0.00516`) and stiff-contact MSE (`0.0321`) than buffers acquired by `10`-pass `MC-Dropout` (`0.0364`) or a `5× Deep Ensemble` (`0.0361`), while `NeuralAMR (Active Gate)` itself runs at **`8.3×` fewer inference FLOPs** than the `5× Deep Ensemble`.
   - **Solver-Free 2nd-Order Parametric `PINN-AMR`:** Enabled by the $C^2$ quintic gate collar, `PINN-AMR` trains purely from $u_t + u u_x - \nu u_{xx} = 0$ (`0` solver labels), matching/beating `PINN-RAR` and `PINN-RAD` on 20 unseen PDE trajectories at **`2.5×` fewer inference FLOPs** and **`9.5×` faster `0`-autograd candidate scanning**.
4. **Validated on Real Physical Motion-Capture Hardware & MuJoCo Closed-Loop Control ([`experiments/04_real_robotics_contact.py`](experiments/04_real_robotics_contact.py)):**
   - **Real Hardware *ContactNets* 3D Cube-Tossing (`570` physical Vicon tosses, UPenn DAIR Lab):** Under a `24%` (`9,000`-frame) label budget, `NeuralAMR (Active Gate)` achieves **`4.9×` unsupervised 3D impact enrichment** and **beats every single-model baseline—including `ResNetMLP (Large) + ActiveAMR Data` (`0.9805` vs. `1.0701` All MSE; `10.88` vs. `11.06` Impact MSE) at `3.4×` fewer FLOPs**, because gating high-frequency cores off `88.3%` of frames prevents memorizing Vicon camera velocity jitter across smooth flight/rest.
   - **MuJoCo `Hopper-v5` Active World-Model + Closed-Loop MPPI Control (`10K` simulator budget):** `NeuralAMR`'s self-supervised gate discovers **`72.8%` true MuJoCo foot-contact transitions** (`0` contact flags), lifting `NeuralAMR` MPPI hopping return from `134.2` $\to$ **`145.6`** (`1.51×` faster Hz than `5× PETS DeepEnsemble`), while `ResNetMLP (Large) + ActiveAMR Data` beats `5× PETS DeepEnsemble` on both Foot-Contact MSE (`0.0151` vs. `0.0158`) and MPPI Return (`144.7` vs. `142.0`) at **`2.4×` faster real MPPI control Hz (`37.5 Hz` vs. `15.6 Hz`)**.

## Quick Start

```bash
uv sync --extra dev --extra robotics
uv run pytest -v
uv run ruff check src tests experiments
uv run mypy src tests experiments
uv run python experiments/generate_concept_diagram.py
uv run python -u experiments/01_multiscale_probe.py
uv run python -u experiments/02_physical_stiffness.py
uv run python -u experiments/03_active_and_pinn.py
uv run python -u experiments/04_real_robotics_contact.py
```
