# WireNet: Idea, Intuition & Early Experimental Notes

> **Status:** Early falsification stage (Experiment 01 complete). This document records the core hypothesis, visual architecture, honest baseline numbers, and open questions before scaling further.

---

## 1. The Core Intuition

Standard neural networks (MLPs, ResNets, Transformers) apply **uniform depth and uniform width everywhere**—every input feature and every sample flows through the exact same sequence of layers.

**WireNet** explores an alternative inspired by two ideas working together:

1. **Sparse Cross-Layer Wiring (DAG instead of strict layers):**
   Instead of rigid layer-by-layer stacks, compute nodes sit in a Directed Acyclic Graph (`WireDAG`). Any node $j$ can read directly from *any* earlier node $i < j$ (including raw inputs), and any node can wire directly to the output. Simple features can exit in 0–1 hops while complex interactions traverse deeper chains.
2. **Fractal / Recursive Node Subdivision (Neural Adaptive Mesh Refinement):**
   Nodes are not fixed shallow units. Just like **Adaptive Mesh Refinement (AMR)** in physics—which starts with a coarse grid and recursively refines only cells with high local error—a capacity-starved node in WireNet can subdivide recursively ($d = 0 \to 1 \to 2 \to \dots$) into an internal sub-network (`SubDAG`), while preserving its coarse computation intact.

![WireNet High-Level Concept](outputs/wirenet_concept.png)

---

## 2. Minimal Mathematical Formulation

### A. Decoupled Wire Gating (`src/wirenet/dag.py`)
Every potential wire $i \to j$ ($i < j$) combines two gates:
$$\alpha_{i \to j}(x) = \underbrace{z_{i \to j}}_{\text{static } L_0 \text{ topology}} \cdot \underbrace{r_{i \to j}(x)}_{\text{dynamic input gate}}$$
- **$z_{i \to j} \in [0, 1]$** (`HardConcreteGate`): static structural gate trained with a differentiable expected-$L_0$ penalty so unused wires can prune cleanly to exact `0.0` with **zero hardcoded pruning fractions**.
- **$r_{i \to j}(x) = \sigma(h_i \cdot k_{i \to j} + b_{i \to j})$**: lightweight input-conditioned routing weight modulating how strongly an active wire fires for a given sample $x$.

### B. Non-Destructive Fractal Subdivision (`src/wirenet/fractal.py`)
When a leaf node $v$ exhibits high **gradient directional conflict**—$\text{Var}(g) = \mathbb{E}[\|g\|^2] - \|\mathbb{E}[g]\|^2$, meaning different samples pull the same weights in opposing directions—it subdivides *without* destroying its learned function:
$$y_v(x) = f_{\text{coarse}}(x) + g_v(x) \cdot \text{SubDAG}_v(x)$$
- `SubDAG_v` is itself a full `WireDAG` whose readout is **zero-initialized**, so subdivision causes an exact `0.0` loss jump (verified to `< 1e-6` in `tests/test_wirenet.py`).
- **$g_v(x) \in [0, 1]$** (`ConditionalZoomGate`) is an input-conditioned Hard-Concrete gate. At evaluation time, samples with $g_v(x) = 0.0$ **literally skip executing `SubDAG_v`**, saving active FLOPs.
- Any leaf inside `SubDAG_v` can subdivide again recursively ($d = 2, 3, \dots$).

---

## 3. Experiment 01: Multi-Scale & Mixed-Depth Falsification Probe

Before testing on large datasets, we built a fast 3-seed falsification suite (`experiments/01_multiscale_probe.py`) against strong flat baselines (**`ResNetMLP`**, **`DenseNetMLP`**, **`GatedResNetMLP`** with $L_0$ input gates, and **`FlatMoE`**):

- **Task 1A (2D Multi-Scale AMR):** Smooth global background across $[-1, 1]^2$, plus a localized Level-1 high-frequency bump and a nested Level-2 sharp pocket inside it.
- **Task 1B (16D Mixed-Depth + Noise):** Group 0 (4D shallow linear), Groups 1–2 (8D deep regime-dependent nonlinear interaction), Group 3 (4D pure high-variance Gaussian noise, $\sigma = 1.5$).

### Task 1A Results (3-Seed Mean ± Std)

| Model | Params | Active FLOPs | Test MSE | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `ResNetMLP (Small)` | 1,841 | 3,320 | `0.00341 ± 0.00193` | Uniform 2-block ResNet |
| **`ResNetMLP (Med)`** | **5,617** | **10,584** | **`0.00150 ± 0.00021`** | **Best overall** |
| `DenseNetMLP` | 5,283 | 10,344 | `0.00721 ± 0.00135` | Fixed all-to-all concat skips |
| `FlatMoE (6×24, top-2)` | 4,860 | 3,040 | `0.01172 ± 0.00276` | Flat conditional compute |
| `WireDAG Static (Sum)` | 3,653 | 7,200 | `0.01188 ± 0.00259` | Wires `21/21` (no subdiv) |
| `Fractal WireDAG (d≤2, Sum)` | 5,161 | 9,692 | `0.00560 ± 0.00263` | Wires `15/15`, Zoom `97.2%` |
| `Fractal WireDAG (d≤2, Concat)` | 8,163 | 13,354 | `0.00247 ± 0.00162` | Wires `15/15`, Zoom `80.7%` |

![Task 1A Diagnostic Plot](outputs/exp01_task1a_multiscale_amr.png)

### Task 1B Results (3-Seed Mean ± Std)

| Model | Params | Active FLOPs | Test MSE | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`ResNetMLP (Matched)`** | **7,441** | **14,160** | **`0.25035 ± 0.02328`** | **Best overall** |
| `GatedResNetMLP (4-Group L0)` | 7,445 | 14,160 | `0.26550 ± 0.02774` | Gates `[1, 1, 1, 1]` |
| `DenseNetMLP` | 6,837 | 13,452 | `0.29573 ± 0.02322` | — |
| `FlatMoE (6×28, top-2)` | 8,004 | 5,232 | `0.59746 ± 0.04795` | — |
| `Fractal WireDAG (K=1)` | 6,223 | 11,955 | `0.39383 ± 0.02475` | Wires `15/15`, Zoom `100%` |
| `Fractal WireDAG (K=4, Sum)` | 6,505 | 12,733 | `0.44338 ± 0.07564` | Wires `30/30`, Zoom `99.0%` |
| `Fractal WireDAG (K=4, Concat)` | 13,644 | 25,502 | `0.28515 ± 0.03287` | Wires `30/30`, Zoom `99.3%` |

![Task 1B Diagnostic Plot](outputs/exp01_task1b_mixed_depth.png)

---

## 4. Honest Takeaways & What We Learned

1. **Plain `ResNetMLP` won both tasks.** On smooth IID regression at this scale, a single wide residual stream (`width=36–40`) beats fragmented micro-MLPs (`state_dim=12–14`) per parameter and per FLOP.
2. **Non-destructive subdivision works mechanically:** Subdividing cut `WireDAG`'s Task 1A MSE by >2× (`0.0119 → 0.0056` in `sum`, `0.00247` in `concat`) with zero loss shock, outperforming both `DenseNetMLP` and `FlatMoE`.
3. **Why the zoom gate didn't localize (`AvgZoom = 80–100%`):** Because `coarse_net` kept training jointly with `sub_dag`, the two co-adapted across the *entire* domain—offloading smooth background signal into `sub_dag` so `zoom_gate` could no longer turn off on the smooth 80% region.
4. **Why no wires pruned (`30/30` active):** The $L_0$ penalty (`4e-4` to `1.5e-3`) was too weak relative to `MSE = 0.25` and `init_prob = 0.85` to push any wire gate below `0.5` in 90 epochs (even `GatedResNetMLP` kept `[1, 1, 1, 1]`).
5. **Width-fragmentation tax:** Narrow 12D micro-MLPs in `sum` mode create bottlenecks; `concat` mode recovered substantial accuracy (`0.0056 → 0.00247` on 1A; `0.443 → 0.285` on 1B) at higher FLOP cost.

---

## 5. Next Planned Experiments

- **Experiment 02A — Frozen-Coarse Hierarchical Refinement (True Neural AMR):** Freeze `coarse_net` upon subdivision so `sub_dag` fits *only* the localized residual error, testing whether `zoom_gate` cleanly locks onto sharp pockets (`AvgZoom ~ 15–25%`) and beats a ResNet of equal active FLOPs on harder multi-scale landscapes.
- **Experiment 02B — Continual / Incremental Learning (Zero Forgetting):** Freeze the root network after Task 1 and subdivide only high-conflict nodes with gated child `SubDAG`s when Task 2 arrives—testing whether fractal residual subdivision prevents catastrophic forgetting by construction.
