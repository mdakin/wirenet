# Phase 2 Verification & Empirical Report: Real-World Robotics (*ContactNets*) & MuJoCo MPPI Control

This report documents the empirical verification, Phase 2 implementation ([`experiments/04_real_robotics_contact.py`](experiments/04_real_robotics_contact.py) and [`tests/test_phase2_robotics.py`](tests/test_phase2_robotics.py)), multi-core + CUDA GPU execution, and critical potential assessment of `wirenet` (`NeuralAMRNet`).

---

## 1. Test & Static Analysis Verification

- **Unit & Invariant Suite (`pytest -v`):** **`14 / 14` passed** (`10` core mathematical/serialization invariants in [`tests/test_wirenet.py`](tests/test_wirenet.py) + `4` Phase 2 $\text{SE}(3)$ kinematics, finite-pool Horvitz–Thompson/MIS unbiasedness, and MPPI planner tests in [`tests/test_phase2_robotics.py`](tests/test_phase2_robotics.py)).
- **Lint & Type Safety (`ruff check src tests experiments` & `mypy src tests experiments`):** **`0` warnings, `0` type errors** across all `12` source, test, and experiment files.
- **Hardware Execution:** Executed across `12` parallel CPU worker processes (AMD Ryzen 7 1700X, 16 threads) and an NVIDIA GeForce GTX 1080 CUDA GPU (`torch==2.6.0+cu124`, compute capability `sm_61`, `gymnasium==1.4.0`, `mujoco==4.1.0`).

---

## 2. Benchmark 4A — Real Hardware *ContactNets* Cube-Tossing Dataset (Pfrommer et al., CoRL 2020)

- **Dataset & Trajectory-Level Split (Zero Leakage):** Public UPenn DAIR Lab `148 Hz` AprilTag/Vicon recordings of `570` physical `10.48 cm` cube tosses onto a wooden floor (`59,383` real hardware transitions), split strictly at the trajectory level into `420` train tosses (`43,433` pool transitions), `36` validation tosses, and `114` held-out test tosses (`12,049` unseen transitions; `7.7%` stiff corner/edge impacts $\|\Delta v_{\text{imp}}\|_2 \ge 2.5$).
- **Kinematics & Regimes (3 Seeds `[0, 1, 2]`):**
  - Antipodal-invariant `15D` $\text{SE}(3)$ input (`[pos(3), rot6d(6), vel(6)]`) $\to$ `6D` non-gravitational contact velocity impulse, integrated over full ~105-step 3D trajectories via ContactNets' semi-implicit Euler quaternion integrator.
  - Evaluated under **25%-Budget Pool-Based Active Selection** (`10%` Phase-1 uniform = `4,343` frames + `15%` Phase-2 active = `6,515` frames, strictly Phase-1-only normalization, `0` impact labels during selection, exact Horvitz–Thompson / Veach–Guibas MIS weights) and **100% Full-Pool Offline Training** (`43,433` frames).

| Model | Pool Budget | Active FLOPs | Impact Enrich | 1-Step All MSE | **Stiff Impact MSE** | Bulk MSE | Rollout Pos (`%`) | Rollout Angle (`°`) | Ground Pen (`%`) | Mesh Zoom |
| :--- | :---: | ---: | :---: | :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `ResNetMLP (Small, 25% Unif)` | 25% Unif | `9,536` | `8.1%` | `1.0810 ± 0.0554` | `10.079` | `0.3293` | `30.51 ± 0.60` | `48.07 ± 0.81` | `19.96` | — |
| `FlatMoE (6×38 top-2, 25% Unif)` | 25% Unif | `9,148` | `8.1%` | `1.1396 ± 0.0694` | `9.970` | `0.4019` | `40.61 ± 0.75` | `55.54 ± 1.90` | `18.74` | — |
| `MultiScaleFourierMLP (25% Unif)` | 25% Unif | `25,596` | `8.1%` | `1.2352 ± 0.0748` | `10.584` | `0.4541` | `32.94 ± 2.48` | `52.35 ± 1.92` | `18.83` | — |
| `ResNetMLP (Large, 25% Unif)` | 25% Unif | `51,948` | `8.1%` | `1.1825 ± 0.0683` | `10.262` | `0.4239` | `31.19 ± 1.11` | `48.91 ± 1.87` | `18.89` | — |
| `NeuralAMR (Static 25% Unif)` | 25% Unif | `15,257` | `8.1%` | `1.1951 ± 0.0872` | `10.711` | `0.4001` | `33.32 ± 0.86` | `57.27 ± 2.80` | `19.11` | `d1:13.0%, d2:2.2%` |
| `MCDropout (10-pass Active, 25%)` | 10%+15% | `25,596` | `29.0%` | `0.8670 ± 0.0205` | `8.435` | `0.2347` | `28.79 ± 0.83` | `43.47 ± 1.98` | `19.25` | — |
| `ResNet-L + MCDropout 25% Data` | 10%+15% | `51,948` | `29.0%` | `1.0725 ± 0.0412` | `9.513` | `0.3673` | `31.31 ± 0.98` | `52.40 ± 3.78` | `18.56` | — |
| `DeepEnsemble (5× Med Active, 25%)` | 10%+15% | `127,980` | `34.1%` | `0.7803 ± 0.0341` | `7.371` | `0.2297` | `26.44 ± 0.97` | `41.64 ± 0.42` | `18.58` | — |
| `ResNet-L + Ensemble 25% Data` | 10%+15% | `51,948` | `34.1%` | `1.0191 ± 0.0555` | `9.126` | `0.3418` | `30.29 ± 0.44` | `53.03 ± 1.62` | `18.30` | — |
| **`NeuralAMR (Active Gate, 25%)`** | **10%+15%** | **`14,816`** | **`29.3%`** | **`0.9439 ± 0.0669`** | **`9.075`** | **`0.2645`** | `31.75 ± 0.69` | **`48.24 ± 2.98`** | `18.42` | **`d1:10.6%, d2:2.4%`** |
| `ResNet-L + ActiveAMR 25% Data` | 10%+15% | `51,948` | `29.3%` | `1.0471 ± 0.0631` | `9.468` | `0.3436` | `31.87 ± 0.49` | `48.79 ± 1.87` | `19.20` | — |
| `ResNetMLP (Large, 100% Full)` | 100% Pool | `51,948` | `8.3%` | `0.9827 ± 0.0311` | `8.763` | `0.3327` | `28.11 ± 1.41` | `47.26 ± 0.97` | `18.86` | — |
| `DeepEnsemble (5× Med, 100% Full)` | 100% Pool | `127,980` | `8.3%` | `0.7566 ± 0.0229` | `7.237` | `0.2152` | `24.09 ± 0.57` | `39.95 ± 0.57` | `18.18` | — |
| **`NeuralAMR (Offline 100% Full)`** | **100% Pool** | **`14,778`** | `8.3%` | **`0.8547 ± 0.0529`** | **`8.319`** | **`0.2311`** | `28.29 ± 1.24` | **`47.02 ± 2.62`** | **`17.76`** *(best!)* | **`d1:10.3%, d2:2.5%`** |

![Benchmark 4A Real Hardware ContactNets Cube-Tossing](outputs/exp04a_contactnets_real_tosses.png)

---

## 3. Benchmark 4B — MuJoCo World-Model Learning + Closed-Loop `MPPI (B=512 × H=25)` Control

Strict `15,000` environment-step budget (`8,000` shared open-loop exploration + `7,000` active transitions from `45,000` penetration-free kinematic candidates with exact MIS weights), evaluated on `3,000` held-out transitions split by `mj_contactForce` ground reaction forces and inside a closed-loop `MPPI (B=512 × H=25)` planner (`300`-step episodes, 3 seeds `[0, 1, 2]`, plus isolated 1-core CPU and GTX 1080 GPU control-frequency timing):

### `HalfCheetah-v5` (`23D → 18D`, Stiff Floor Impact `|F_contact| ≥ 260 N`)

| Model | Active FLOPs | Impact Enrich | 1-Step All MSE | **Stiff Impact MSE** | Swing MSE | **MPPI Return (`300` Steps)** | Control Freq (CPU / GTX 1080 GPU) | Mesh Zoom |
| :--- | ---: | :---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `FlatMoE (6×44 top-2, 15K Unif)` | `15,236` | `17.4%` | `0.0491` | `0.0833` | `0.0434` | `178.5 ± 34.6` | `15.8 / 11.3 Hz` | — |
| `MultiScaleFourierMLP (15K Unif)` | `38,016` | `17.4%` | `0.0361` | `0.0700` | `0.0305` | `263.1 ± 93.5` | `26.2 / 34.6 Hz` | — |
| `ResNetMLP (Med, 15K Unif)` | `38,016` | `17.4%` | `0.0390` | `0.0745` | `0.0332` | `289.6 ± 62.1` | `29.1 / 44.9 Hz` | — |
| `ResNetMLP (Large, 15K Unif)` | `81,600` | `17.4%` | `0.0344` | `0.0669` | `0.0290` | `265.8 ± 148.9` | `19.9 / 45.1 Hz` | — |
| `MCDropout (10-pass Active, 8K+7K)` | `38,016` | `29.2%` | `0.0424` | `0.0792` | `0.0363` | `356.7 ± 37.4` | `30.3 / 46.3 Hz` | — |
| `DeepEnsemble (5× Med Active, 8K+7K)` | `190,080` | `26.2%` | `0.0340` | `0.0699` | **`0.0281`** | `553.2 ± 55.1` | `7.1 / 14.9 Hz` | — |
| `ResNet-L + Ensemble Data (8K+7K)` | `81,600` | `26.2%` | `0.0356` | `0.0697` | `0.0299` | `392.1 ± 23.8` | `19.9 / 46.9 Hz` | — |
| `NeuralAMR (Static 15K Unif)` | `46,894` | `17.4%` | `0.0543` | `0.0987` | `0.0470` | `-3.4 ± 27.7` | `12.1 / 9.2 Hz` | `d1:26.4%, d2:7.5%` |
| `NeuralAMR (Active Gate, 8K+7K)` | `46,171` | `25.4%` | `0.0518` | `0.0909` | `0.0453` | `134.8 ± 31.8` | `12.8 / 9.2 Hz` | `d1:25.8%, d2:6.1%` |
| **`ResNet-L + ActiveAMR Data (8K+7K)`** | **`81,600`** | **`25.4%`** | **`0.0335`** *(best!)* | **`0.0650`** *(best!)* | `0.0283` | **`566.2 ± 82.9`** *(best!)* | **`19.4 / 43.9 Hz`** | *(2.95× faster GPU Hz vs. Ens)* |

### `Hopper-v5` (`14D → 12D`, Stiff Floor Impact `|F_contact| ≥ 350 N`)

| Model | Active FLOPs | Impact Enrich | 1-Step All MSE | **Stiff Impact MSE** | Swing MSE | **MPPI Return (`300` Steps)** | Control Freq (CPU / GTX 1080 GPU) | Mesh Zoom |
| :--- | ---: | :---: | :--- | ---: | ---: | :--- | :---: | :--- |
| `FlatMoE (6×44 top-2, 15K Unif)` | `12,488` | `28.6%` | `0.0403` | `0.0533` | `0.0362` | `123.5 ± 28.7` | `20.6 / 16.3 Hz` | — |
| `ResNetMLP (Med, 15K Unif)` | `36,096` | `28.6%` | `0.0273` | `0.0334` | `0.0254` | `159.1 ± 18.8` | `28.0 / 38.6 Hz` | — |
| `MultiScaleFourierMLP (15K Unif)` | `36,096` | `28.6%` | `0.0287` | `0.0362` | `0.0264` | `166.7 ± 7.6` | `25.3 / 30.6 Hz` | — |
| `ResNetMLP (Large, 15K Unif)` | `78,720` | `28.6%` | **`0.0241`** | **`0.0274`** | **`0.0231`** | **`172.7 ± 2.3`** | `19.1 / 35.9 Hz` | — |
| `MCDropout (10-pass Active, 8K+7K)` | `36,096` | `63.1%` | `0.0388` | `0.0507` | `0.0351` | `165.9 ± 10.8` | `27.6 / 36.3 Hz` | — |
| `DeepEnsemble (5× Med Active, 8K+7K)` | `180,480` | `54.9%` | `0.0280` | `0.0344` | `0.0260` | `147.2 ± 32.0` | `7.2 / 13.9 Hz` | — |
| `ResNet-L + Ensemble Data (8K+7K)` | `78,720` | `54.9%` | `0.0344` | `0.0386` | `0.0330` | `140.0 ± 26.1` | `19.0 / 35.7 Hz` | — |
| `NeuralAMR (Static 15K Unif)` | `35,994` | `28.6%` | `0.0380` | `0.0424` | `0.0366` | `136.8 ± 28.1` | `10.2 / 11.7 Hz` | `d1:10.5%, d2:1.1%` |
| `NeuralAMR (Active Gate, 8K+7K)` | `38,489` | `53.2%` | `0.0378` | `0.0419` | `0.0365` | `126.6 ± 15.3` | `8.7 / 8.5 Hz` | `d1:15.8%, d2:2.6%` |
| **`ResNet-L + ActiveAMR Data (8K+7K)`** | **`78,720`** | **`53.2%`** | `0.0251` | `0.0302` | `0.0235` | **`161.3 ± 10.4`** | **`19.3 / 36.8 Hz`** | *(beats Ens & ResNet+Ens!)* |

![Benchmark 4B MuJoCo MPPI Control](outputs/exp04b_mujoco_mppi_control.png)

---

## 4. Summary of Key Findings & Project Potential

See [**Section 8 of `IDEA.md`**](IDEA.md#8-approach--project-potential-assessment-post-phase-2-critical-evaluation) for the complete research viability assessment, mechanistic diagnosis of multi-contact cross-mode interference and small-width GPU sync overhead, and prioritized Phase 3–4 roadmap.
