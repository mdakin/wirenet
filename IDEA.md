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

## 5. Experiment 02B: Continual Learning via Fractal Subdivision (NO Task ID)

To test where recursive fractal subdivision genuinely beats monolithic ResNets, we pivoted to **4-task sequential domain-incremental continual learning** (`experiments/02_continual_fractal.py`, 3 seeds, **NO task ID at test time**).

### Mechanism (`fractal_readout=True` + `NoveltyEnvelope` + Cross-Level `raw_x` Skip)
1. Train root `WireDAG` on Task 0, then **freeze all Task 0 weights** and fit a tiny frozen K-prototype familiarity detector ([`NoveltyEnvelope`](src/wirenet/gates.py)) on Task 0's raw inputs (storing zero raw samples—only $K \times (d+1)$ floats).
2. When Task $t \ge 1$ arrives, subdivide the active frontier readout node ($d \to d+1$):
   $$y_d(x) = y_{d-1}(x) + m_{\text{novel}}^{(d-1)}(x) \cdot g_{\text{learned}}^{(d-1)}(x) \cdot \text{SubDAG}_d\big([a_{d-1}, x]\big)$$
   - Familiar Task $0 \dots t-1$ inputs hit $m_{\text{novel}} \approx 0$, **exiting early at shallower fractal depth** (zero weight overwrite, fewer FLOPs).
   - Novel Task $t$ inputs zoom into `SubDAG_d`, reusing frozen parent features $a_{d-1}$ plus uncompressed $x$ while writing an unconstrained residual directly in logit space (`fractal_readout=True`, eliminating depth rank attenuation).

### Benchmark 2A: 4-Regime 16D Classification (Conflicting Nonlinear Rules, 3 Seeds)

| Model | Replay | Params | Active FLOPs | Final Avg Acc | Forgetting | Per-Task `[T0 / T1 / T2 / T3]` |
| :--- | :---: | ---: | :---: | ---: | ---: | :--- |
| `ResNetMLP (Seq Fine-Tune)` | `0%` | 18,244 | `35.3K` | `41.88 ± 0.69%` | `60.42%` | `[23.8 / 21.3 / 31.6 / 90.9]` |
| `ResNetMLP + EWC` | `0%` | 18,244 | `35.3K` | `43.81 ± 1.61%` | `58.06%` | `[27.6 / 25.7 / 31.5 / 90.4]` |
| **`Fractal WireNet (Novelty Zoom)`** | **`0%`** | **14,336** | **`9.9K → 28.2K`** | **`67.77 ± 1.79%`** | **`2.81%`** | **`[79.0 / 69.5 / 54.9 / 67.7]`** |
| `ResNetMLP + Replay (2%)` | `2%` | 18,244 | `35.3K` | `55.35 ± 0.90%` | `40.06%` | `[38.7 / 47.9 / 46.1 / 88.7]` |
| `ResNetMLP + EWC + Replay (2%)` | `2%` | 18,244 | `35.3K` | `60.92 ± 2.83%` | `31.92%` | `[40.8 / 60.0 / 54.1 / 88.7]` |
| `Fractal WireNet + Replay (2%)` | `2%` | 14,987 | `10.3K → 29.4K` | `67.17 ± 1.78%` | `2.31%` | `[78.4 / 69.4 / 54.6 / 66.3]` |
| *`ResNetMLP (Joint Oracle Ceiling)`* | *`100%`* | *18,244* | *`35.3K`* | *`86.23 ± 0.77%`* | *`0.00%`* | *`[83.3 / 86.3 / 85.4 / 89.9]`* |

### Benchmark 2B: Real Handwritten Digits (64D, 10 Classes, 4 Sequential Domains, 3 Seeds)
*(Sequential domains: Upright $\to$ $90^\circ$ Rotated $\to$ $180^\circ$ Rotated $\to$ Contrast-Inverted; evaluated combined with NO task ID)*

| Model | Replay | Params | Active FLOPs | Final Avg Acc | Forgetting | Per-Task `[Up / R90 / R180 / Inv]` |
| :--- | :---: | ---: | :---: | ---: | ---: | :--- |
| `ResNetMLP (Seq Fine-Tune)` | `0%` | 44,842 | `87.9K` | `35.98 ± 0.92%` | `80.77%` | `[ 4.1 / 15.7 / 27.4 / 96.7]` |
| `ResNetMLP + EWC` | `0%` | 44,842 | `87.9K` | `36.02 ± 0.89%` | `80.69%` | `[ 4.2 / 15.7 / 27.6 / 96.6]` |
| **`Fractal WireNet (Novelty Zoom)`** | **`0%`** | **31,992** | **`23.5K → 71.0K`** | **`89.15 ± 0.70%`** | **`3.90%`** | **`[90.4 / 90.9 / 82.4 / 92.8]`** |
| `ResNetMLP + Replay (3%)` | `3%` | 44,842 | `87.9K` | `83.39 ± 0.52%` | `17.43%` | `[69.1 / 78.2 / 89.1 / 97.1]` |
| `ResNetMLP + EWC + Replay (3%)` | `3%` | 44,842 | `87.9K` | `83.46 ± 0.57%` | `17.33%` | `[69.3 / 78.2 / 89.2 / 97.1]` |
| **`Fractal WireNet + Replay (3%)`** | **`3%`** | **34,371** | **`25.0K → 75.7K`** | **`89.98 ± 0.48%`** | **`2.57%`** | **`[91.2 / 93.1 / 82.3 / 93.3]`** |
| *`ResNetMLP (Joint Oracle Ceiling)`* | *`100%`* | *44,842* | *`87.9K`* | *`96.54 ± 0.50%`* | *`0.00%`* | *`[96.6 / 96.3 / 96.7 / 96.6]`* |

![Experiment 02B Continual Learning Results](outputs/exp02_continual_fractal.png)

### Key Takeaways from Experiment 02B
- On real 64D handwritten digits with **0% replay and no task ID**, `Fractal WireNet` reached **`89.15%` avg accuracy (`3.9%` forgetting)**—beating `ResNetMLP + EWC` by **`+53.1%`** and beating `ResNetMLP + EWC + 3% Replay` (`83.46%`).
- However, this immediately raised a critical ablation question: *How much of that win comes from fractal residual reuse vs. simply routing between independent frozen MLPs using `NoveltyEnvelope`?*

---

## 6. Experiment 03: Killer Ablation (Fractal Reuse vs. Independent Prototype Ensemble & 8-Task Tree Scaling)

To answer that honestly, `experiments/03_transfer_and_tree.py` (3 seeds, real 64D handwritten digits, NO task ID) tested:
- **Benchmark 3A (Few-Shot Forward Transfer):** `T0` Upright (`1,347` samples) $\to$ `T1` Noisy (`60` samples) $\to$ `T2` Shifted (`60` samples) $\to$ `T3` Inverted (`60` samples).
- **Benchmark 3B (8-Task Scaling):** 8 sequential digit domains (`Upright, Rot-90, Rot-180, Rot-270, Invert, Inv-R90, H-Flip, NoisyShift`), comparing Linear Chain ($O(T)$) vs. Balanced Binary Fractal Tree ($O(\log T)$) vs. `IndependentPrototypeEnsemble` (plain independent 2-layer MLPs routed by `argmin` over `NoveltyEnvelope` prototypes—**zero** fractal recursion, **zero** parent reuse).

### Benchmark 3A: Few-Shot Forward-Transfer Ablation (3 Seeds)

| Model | Params | Avg FLOPs | All-4 Avg Acc | Few-Shot `T1–T3` | Forgetting | Per-Task `[Up / Noisy / Shift / Inv]` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `ResNetMLP + EWC (0% Replay)` | 35,206 | `68.9K` | `23.28 ± 0.05%` | `30.99%` | `82.89%` | `[ 0.1 /  0.3 /  8.0 / 84.7]` |
| `ResNetMLP + EWC + Replay (3%)` | 35,206 | `68.9K` | `76.17 ± 1.83%` | `75.19%` | `13.04%` | `[79.1 / 65.6 / 74.4 / 85.6]` |
| **`Independent Proto-Gated Ensemble`** | **36,904** | **`26.9K`** | **`83.61 ± 0.24%`** | **`79.98%`** | **`0.74%`** | **`[94.5 / 73.6 / 78.8 / 87.5]`** |
| `Fractal Tree (ResLogit Only)` | 21,856 | `32.0K` | `75.56 ± 0.52%` | `69.43%` | `3.63%` | `[93.9 / 66.3 / 69.6 / 72.4]` |
| `Fractal Tree (Full: Res+ParentFeat)` | 23,884 | `33.6K` | `73.07 ± 1.32%` | `66.32%` | `4.94%` | `[93.3 / 62.7 / 64.5 / 71.8]` |

### Benchmark 3B: 8-Task Continual Scaling (3 Seeds, NO Task ID)

| Model | Params | Avg FLOPs | 8-Task Avg Acc | Forgetting | Depth (`Max/Avg`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `ResNetMLP (Seq Fine-Tune)` | 63,462 | `124.8K` | `30.21 ± 1.69%` | `74.97%` | `0 / 0.0` |
| `ResNetMLP + EWC (0% Replay)` | 63,462 | `124.8K` | `30.42 ± 1.59%` | `74.75%` | `0 / 0.0` |
| `ResNetMLP + EWC + Replay (3%)` | 63,462 | `124.8K` | `81.56 ± 0.58%` | `16.21%` | `0 / 0.0` |
| **`Independent Proto-Gated Ensemble`** | **73,808** | **`39.2K`** | **`93.21 ± 0.03%`** | **`1.45%`** | **`0 / 0.0`** |
| `Fractal WireNet — Linear Chain` | 42,864 | `57.6K` | `77.45 ± 0.34%` | `2.99%` | `7 / 3.4` |
| `Fractal WireNet — Binary Tree` | 42,864 | `50.8K` | `83.04 ± 0.30%` | `1.90%` | `3 / 1.5` |
| *`ResNetMLP (Joint 8-Task Oracle)`* | *63,462* | *`124.8K`* | *`95.70 ± 0.11%`* | *`0.00%`* | *`0 / 0.0`* |

![Experiment 03 Ablation and 8-Task Tree Scaling](outputs/exp03_transfer_and_tree.png)

---

## 7. Honest Scientific Verdict (After Experiments 01–03)

1. **Binary tree branching beat linear chaining (`83.0%` vs `77.5%`, fewer FLOPs)**—confirming $O(\log T)$ tree depth scales much better than $O(T)$ linear chaining.
2. **However, `IndependentPrototypeEnsemble` decisively beat `FractalTreeWireNet` on BOTH 3A (`83.6%` vs `73.1%`) and 3B (`93.2%` vs `83.0%`) at fewer active FLOPs and lower forgetting.**
3. **What actually caused the win in Exp 02B:** Freezing per-task modules + K-prototype familiarity routing (`NoveltyEnvelope`) drove almost all of the gain over EWC/Replay. Nesting neural sub-DAGs residually inside frozen parents from *different* domains actually hurt via **negative transfer** (children had to undo confident wrong parent logits) and cascading partial `m_novel` routing errors.
4. **Where hierarchical/fractal ideas could still genuinely win (if revisited later):**
   - **Coarse-to-fine label taxonomies** (e.g., parent predicts coarse superclass, children refine fine subclasses—strictly positive transfer rather than conflicting pixel shifts).
   - **Hierarchical prototype routing ($O(\log T)$ tree lookup) over flat independent experts** when scaling to hundreds/thousands of domains where linear prototype search becomes slow.
   - **Shared frozen backbone + tiny low-rank / adapter deltas** when total parameter budget cannot grow linearly with independent full MLPs.

---

## 8. Experiment 04: Task-Free Self-Growing `ProtoTreeNet` & 16-Domain Scaling

Putting the findings of Experiments 01–03 together, we implemented **`ProtoTreeNet`** (`src/wirenet/prototree.py`), which cleanly **decouples routing from computation**:
1. **Shared Frozen Backbone + Tiny Rank-6 LoRA Leaf Adapters:** A single residual backbone is trained during initial warmup and frozen permanently; each discovered leaf owns only tiny rank-6 LoRA deltas + a classification head (`~3.3K` params/leaf vs. `~9.2K` for a full MLP).
2. **Balanced Binary Prototype Routing Tree (`BalancedProtoRouter`):** Indexes all frozen leaves into a height-$\lceil \log_2 L \rceil$ binary tree; inference takes $O(\log L)$ cheap distance checks (`beam=1` or `2`) and executes **only 1 leaf adapter** ($O(1)$ neural FLOPs, zero negative parent transfer).
3. **Completely Task-Free Online Drift Detection (`observe_batch`):** Never sees task boundaries during training or task IDs at test time—detects persistent loss spikes (`patience=3`), freezes mastered leaves (discarding temporary buffers $\to$ **0% replay**), and recognizes silent revisits to frozen leaves without duplicating them.

### Benchmark 4A: Task-Free 8-Domain Real Digits Stream + Silent Mid-Stream Revisit (3 Seeds)
*(Continuous stream `T0 → T1 → T2 → T3 → [42-batch Revisit T0!] → T4 → T5 → T6 → T7`; ZERO task boundaries, ZERO task IDs)*

| Model | Boundaries | Params | Route FLOPs | Total FLOPs | Final Avg Acc | Discovered Leaves (Height) | Revisits Caught |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `ResNetMLP (Online, 0% Replay)` | Task-Free | 55,630 | `0` | `109.3K` | `35.55 ± 1.13%` | `1.0 (H=0)` | `0` |
| `ResNetMLP + Reservoir Replay (3%)` | Task-Free | 55,630 | `0` | `109.3K` | `86.18 ± 0.80%` | `1.0 (H=0)` | `0` |
| `ProtoTreeNet (LoRA r=6, beam=1)` | **Task-Free** | **42,128** | **`4.2K`** | `41.1K` | `82.70 ± 0.57%` | **`8.0 (H=3)`** | **`42 / 42`** |
| **`ProtoTreeNet (LoRA r=6, beam=2)`** | **Task-Free** | **42,128** | **`7.7K`** | **`44.5K`** | **`93.28 ± 0.34%`** | **`8.0 (H=3)`** | **`42 / 42`** |
| *`Independent Full-MLPs + Flat Scan`* | *OracleBnd* | *73,808* | *`15.4K`* | *`33.0K`* | *`94.30 ± 0.26%`* | *`8.0 (H=0)`* | *—* |

### Benchmark 4B: 16-Domain Scaling (All 16 Dihedral × Contrast Real Digit Domains, 3 Seeds)

| Model | Boundaries | Params | Route FLOPs | Total FLOPs | Final Avg Acc | Discovered Leaves (Height) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `ResNetMLP (Online, 0% Replay)` | Task-Free | 76,170 | `0` | `150.0K` | `33.89 ± 1.39%` | `1.0 (H=0)` |
| `ResNetMLP + Reservoir Replay (3%)` | Task-Free | 76,170 | `0` | `150.0K` | `84.23 ± 1.30%` | `1.0 (H=0)` |
| `ProtoTreeNet (LoRA r=6, beam=1)` | **Task-Free** | **68,320** | **`5.0K`** | `41.9K` | `70.74 ± 0.86%` | **`16.0 (H=4)`** |
| **`ProtoTreeNet (LoRA r=6, beam=2)`** | **Task-Free** | **68,320** | **`9.2K`** | **`46.1K`** | **`83.26 ± 0.75%`** | **`16.0 (H=4)`** |
| *`Independent Full-MLPs + Flat Scan`* | *OracleBnd* | *147,616* | *`30.7K`* | *`48.4K`* | *`88.35 ± 0.16%`* | *`16.0 (H=0)`* |

![Experiment 04 Task-Free ProtoTreeNet and 16-Domain Scaling](outputs/exp04_task_free_prototree.png)

### Key Takeaways from Experiment 04
- **100% exact task-free structure discovery across all seeds:** Without ever seeing task boundaries, `ProtoTreeNet` discovered **exact `8.0/8` leaves** in 4A (catching **`42/42`** silent Domain-0 revisit batches with zero duplicate spawning) and **exact `16.0/16` leaves** in 4B.
- **Strong accuracy-memory-compute Pareto frontier:** On 8 domains, `ProtoTreeNet (beam=2)` reaches **`93.28%`** (**`+7.1%`** over `ResNetMLP + 3% Reservoir Replay` with **0% replay**, **`43%` fewer parameters** than `Independent Full-MLPs`, and **`2.0×` faster routing**). At 16 domains, it is **`2.16×` smaller** than `Independent Full-MLPs` (`68.3K` vs `147.6K`), uses **`3.3×` fewer routing FLOPs** (`9.2K` vs `30.7K`), and runs **`3.3×` fewer total FLOPs** than `ResNetMLP` (`46.1K` vs `150.0K`).
- **Remaining honest stress tests for real-world scale:** Moving beyond `8×8` grayscale digits to **embedding-space prototype trees** on natural RGB photos (e.g., Split-CIFAR-10 / CORe50 on a frozen pretrained/self-supervised encoder) and **heavily overlapping Class-Incremental streams** where top-2 confidence-calibrated leaf fusion may be needed.



