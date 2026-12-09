# WireNet — Neural Adaptive Mesh Refinement (`NeuralAMR`)

**Manifold-Localized, Function-Preserving Recursive Refinement & Active Collocation for Multi-Scale Neural Networks.**

📄 **Read the mathematical formulation, ablations, synthetic falsification, and real-physics benchmarks:** [**`IDEA.md`**](IDEA.md)

![Neural AMR High-Level Concept](outputs/wirenet_concept.png)

`wirenet` is a from-scratch PyTorch research sandbox investigating **Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)**—bridging **dynamic network growth** (*Net2Net*, *GradMax*, which grow capacity uniformly across all inputs), **conditional compute** (*MoE*, *Mixture-of-Depths*, which pre-allocate fixed experts and enforce uniform load-balancing), and **adaptive physics collocation** (where classical $2^D$ spatial octrees blow up in $D \ge 5$).

Instead of applying uniform width, depth, and spectral bandwidth everywhere, `NeuralAMRNet` starts as a compact, low-frequency coarse residual network ($d = 0$) and **autonomously spawns nested, multi-scale refinement levels** ($d = 1, 2, \dots$) only *when* and *where* localized representational bottlenecks appear:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

1. **Conflict + Kurtosis Autonomous Subdivision ([`ConflictMonitor`](src/wirenet/conflict.py)):** Computes exact within-batch per-sample gradient cancellation ($\rho_{\text{conflict}} = 1 - \|\bar{g}\|^2 / \mathbb{E}[\|g_i\|^2]$) in a single pass, paired with residual kurtosis ($\kappa = \mathbb{E}[r^4] / (\mathbb{E}[r^2])^2 \ge 4.2$, vs. $\kappa = 3.0$ for Gaussian noise) so the model refines localized pockets while refusing false splits on homoscedastic noise.
2. **Decoupled Supervision & Neural A-Posteriori Error Gating ([`LocalizedZoomGate`](src/wirenet/gates.py)):** Stop-gradient multi-resolution training prevents coarse/fine co-adaptation while each gate learns a self-supervised error indicator hitting **exact `0.0`** on smooth regions—skipping $\Delta f_d$ and all deeper levels (`~3×` real wall-clock latency speedup on 32K PDE grids) and discovering **`97.6%` of true physical contact states** with zero contact labels.
3. **Importance-Weighted Active AMR Collocation ([`NeuralAMRNet`](src/wirenet/amr.py)):** Resolves the **Finite-Sample AMR Paradox** ($N_d = p_d N$ sparsity inside high-dimensional pockets) by using the learned error gate $g_1(x) > 0$ to focus simulator/PDE queries under an **identical total sample budget**—achieving the lowest unseen-PDE shock error (`0.00921` vs. `0.01313` `ResNetMLP Large` at `3.8×` fewer FLOPs) and lowest 12D stiff contact error (`0.0607` vs. `0.0755` `ResNetMLP Large` at `3.5×` fewer FLOPs).

> **Historical Note:** An earlier exploration of micro-MLP cross-layer wire pruning and domain-incremental continual learning is preserved on the local `archive/continual-detour` git branch.

## Quick Start

```bash
uv sync --extra dev
.venv/bin/pytest -v
.venv/bin/python experiments/generate_concept_diagram.py
.venv/bin/python -u experiments/01_multiscale_probe.py
.venv/bin/python -u experiments/02_physical_stiffness.py
```
