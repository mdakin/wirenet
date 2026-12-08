# WireNet — Neural Adaptive Mesh Refinement (`NeuralAMR`)

**Manifold-Localized, Function-Preserving Recursive Refinement for Multi-Scale Neural Networks.**

📄 **Read the full mathematical formulation, ablations, and falsification benchmarks:** [**`IDEA.md`**](IDEA.md)

![Neural AMR High-Level Concept](outputs/wirenet_concept.png)

`wirenet` is a from-scratch PyTorch research sandbox investigating **Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)**—bridging **dynamic network growth** (*Net2Net*, *GradMax*, which grow capacity uniformly across all inputs) and **conditional compute** (*MoE*, *Mixture-of-Depths*, which pre-allocate fixed experts and enforce uniform load-balancing rather than concentrated coarse-to-fine zoom).

Instead of applying uniform width, depth, and spectral bandwidth everywhere—or relying on classical $2^D$ spatial octrees that blow up in high dimensions ($2^{12} = 4,096$ cells at depth 1; $16.7\text{M}$ at depth 2)—`NeuralAMRNet` starts as a compact, low-frequency coarse residual network ($d = 0$) and **autonomously spawns nested, multi-scale refinement levels** ($d = 1, 2, \dots$) only *when* and *where* localized representational bottlenecks appear:

$$\hat{y}_L(x) = f_0(x) + \sum_{d=1}^{L} \left(\prod_{k=1}^{d} g_k(x, h_{k-1})\right) \Delta f_d(x, h_{d-1})$$

1. **Conflict + Kurtosis Autonomous Subdivision ([`ConflictMonitor`](src/wirenet/conflict.py)):** Computes exact within-batch per-sample gradient cancellation ($\rho_{\text{conflict}} = 1 - \|\bar{g}\|^2 / \mathbb{E}[\|g_i\|^2]$) in a single pass, paired with residual kurtosis ($\kappa = \mathbb{E}[r^4] / (\mathbb{E}[r^2])^2 \ge 4.2$, vs. $\kappa = 3.0$ for Gaussian noise) so the model refines localized pockets while refusing false splits on homoscedastic noise.
2. **Decoupled Supervision & Neural A-Posteriori Error Gating ([`LocalizedZoomGate`](src/wirenet/gates.py)):** Stop-gradient multi-resolution training prevents coarse/fine co-adaptation while each gate learns a self-supervised error indicator hitting **exact `0.0`** on smooth regions—skipping $\Delta f_d$ and all deeper levels.
3. **Subspace-Inherited Multi-Scale Wavelets ([`RefinementCore`](src/wirenet/amr.py)):** Zero-initialized readout guarantees an exact `0.0` loss jump at subdivision, while frequency-scaled wavelets ($\omega_d = 2.5^d$) inherit denoised parent features $h_{d-1}$ to break spectral bias locally without overfitting high-dimensional distractor noise.

> **Historical Note:** An earlier exploration of micro-MLP cross-layer wire pruning and domain-incremental continual learning is preserved on the `archive/continual-detour` git branch. See [`IDEA.md`](IDEA.md) for why `main` refocused cleanly on Manifold-Localized Neural AMR.

## Quick Start

```bash
uv sync --extra dev
.venv/bin/pytest -v
.venv/bin/python experiments/generate_concept_diagram.py
.venv/bin/python -u experiments/01_multiscale_probe.py
```
