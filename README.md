# WireNet

**Dynamic Sparse Micro-MLP DAGs with Function-Preserving Fractal Subdivision.**

📄 **Read the idea, visual intuition, and Experiment 01 results:** [**`IDEA.md`**](IDEA.md)

![WireNet High-Level Concept](outputs/wirenet_concept.png)

`wirenet` is a from-scratch research sandbox exploring whether neural networks built as **Directed Acyclic Graphs (DAGs) of recursive compute nodes**—combining:

1. **Learned Sparse Cross-Layer Wiring** (Hard-Concrete $L_0$ topology gates $z_{i \to j} \in [0, 1]$ with zero hardcoded pruning fractions),
2. **Input-Dependent Dynamic Routing** ($r_{i \to j}(x) \in [0, 1]$ per active wire), and
3. **Non-Destructive Fractal Subdivision** ($y_v(x) = f_{\text{coarse}}(x) + g_v(x) \cdot \text{SubDAG}_v(x)$ triggered by gradient directional conflict, with exact conditional FLOP skipping when $g_v(x) = 0$)

can achieve better accuracy-per-active-FLOP, localized multi-scale refinement, or continual-learning retention than strong flat baselines (**ResNet-MLP**, **DenseNet-MLP**, **Gated-Input ResNet-MLP**, and **Flat MoE**).

## Quick Start

```bash
uv sync --extra dev
.venv/bin/pytest -v
.venv/bin/python experiments/generate_concept_diagram.py
.venv/bin/python experiments/01_multiscale_probe.py
```
