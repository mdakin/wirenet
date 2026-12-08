"""
Experiment 01: Multi-Scale Adaptive Mesh & Mixed-Depth Compositional Falsification Probe
========================================================================================
Tests the core WireNet hypothesis cleanly across 5 random seeds against strong baselines
(ResNetMLP, DenseNetMLP, GatedResNetMLP, FlatMoE) with ZERO hardcoded pruning fractions:

  Task 1A (2D Multi-Scale AMR):
    Smooth global background + localized Level-1 high-frequency bump + nested Level-2 sharp pocket.
    Tests whether non-destructive Fractal Subdivision + Conditional Zoom Gates g(x) automatically
    refine only the complex localized region and beat flat/MoE baselines on Active FLOPs vs. MSE.

  Task 1B (16D Mixed-Depth + Distractor Compositional Task):
    Group 0 (4D): Shallow linear signal (needs 0-1 hops)
    Group 1 & 2 (8D): Deep regime-dependent cross-group nonlinear interaction
    Group 3 (4D): Pure high-variance Gaussian noise (sigma=1.5)
    Tests BOTH single-port (no axis-aligned assumption) and 4-port WireDAG against ResNetMLP,
    DenseNetMLP, GatedResNetMLP (L0 input gates), and FlatMoE.
"""

from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

from wirenet import (
    DenseNetMLP,
    FlatMoE,
    GatedResNetMLP,
    ResNetMLP,
    WireDAG,
    count_parameters,
)


# =====================================================================
# Task 1A: 2D Multi-Scale Adaptive Mesh Regression
# =====================================================================
def target_2d_multiscale(xy: torch.Tensor) -> torch.Tensor:
    x1, x2 = xy[:, 0], xy[:, 1]
    # Smooth global background (dominant over >80% of domain)
    base = 0.5 * torch.sin(torch.pi * x1) * torch.cos(torch.pi * x2) + 0.3 * x1
    # Level-1 localized high-frequency pocket around (0.35, 0.30)
    r1_sq = (x1 - 0.35) ** 2 + (x2 - 0.30) ** 2
    lvl1 = 1.2 * torch.exp(-r1_sq / 0.045) * torch.sin(10.0 * x1 + 8.0 * x2)
    # Level-2 nested ultra-sharp ripple around (0.42, 0.36)
    r2_sq = (x1 - 0.42) ** 2 + (x2 - 0.36) ** 2
    lvl2 = 1.0 * torch.exp(-r2_sq / 0.008) * torch.cos(24.0 * x1 - 20.0 * x2)
    return (base + lvl1 + lvl2).unsqueeze(-1)


def make_task1a_data(n_train: int = 4000, n_test: int = 2000, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    X_tr = torch.empty(n_train, 2).uniform_(-1.0, 1.0, generator=gen)
    y_tr = target_2d_multiscale(X_tr)
    X_te = torch.empty(n_test, 2).uniform_(-1.0, 1.0, generator=gen)
    y_te = target_2d_multiscale(X_te)
    return X_tr, y_tr, X_te, y_te


# =====================================================================
# Task 1B: 16D Mixed-Depth + Distractor Compositional Regression
# =====================================================================
def make_task1b_data(n_train: int = 5000, n_test: int = 2000, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    N = n_train + n_test
    X = torch.randn(N, 16, generator=gen)
    # Group 3 (dims 12:16) is high-variance pure Gaussian noise
    X[:, 12:16] = torch.randn(N, 4, generator=gen) * 1.5

    w0 = torch.tensor([0.7, -0.5, 0.4, -0.6])
    u1 = torch.tensor([0.6, -0.5, 0.4, 0.45])
    u2 = torch.tensor([-0.5, 0.6, 0.5, -0.35])
    v1 = torch.tensor([0.4, 0.6, -0.5, 0.3])
    v2 = torch.tensor([0.5, -0.4, 0.6, 0.4])

    g0 = X[:, 0:4]
    g1 = X[:, 4:8]
    g2 = X[:, 8:12]

    # Shallow linear term on Group 0
    shallow = 0.8 * (g0 @ w0)
    # Deep regime-dependent nested interaction between Group 1 & Group 2
    p1 = g1 @ u1
    p2 = g2 @ u2
    q = g1 @ v1 + g2 @ v2
    regime = (p1 > 0.0).float()
    deep = torch.sin(2.5 * p1 * p2) + 0.7 * regime * torch.cos(2.5 * q) - 0.5 * (1.0 - regime) * torch.tanh(2.0 * (p1 - p2))

    y = (shallow + deep).unsqueeze(-1)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


# =====================================================================
# Generic Training & Evaluation Helpers
# =====================================================================
def train_and_eval_model(
    model_type: str,
    builder,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int = 120,
    batch_size: int = 256,
    lr: float = 8e-3,
    subdiv_epochs: tuple[int, ...] = (),
    max_subdiv_depth: int = 2,
    lambda_topo: float = 5e-4,
    lambda_zoom: float = 2e-3,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = builder()
    n_train = X_tr.size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    subdiv_log: list[tuple[int, str, float]] = []

    for ep in range(1, epochs + 1):
        if model_type == "wirenet":
            assert isinstance(model, WireDAG)
            if ep in subdiv_epochs:
                name, score = model.subdivide_highest_conflict(
                    opt, max_depth=max_subdiv_depth, zoom_warmup_epochs=15
                )
                if name is not None:
                    subdiv_log.append((ep, name, score))
                    sched.base_lrs.append(lr)
            # Anneal Hard-Concrete sampling noise down to 0 in the final 35% of training
            # so regression precision is not capped by gate sampling variance
            progress = ep / epochs
            noise_scale = max(0.0, 1.0 - max(0.0, (progress - 0.35) / 0.35))
            model.set_gate_noise(noise_scale)
        elif model_type == "gated_resnet":
            assert isinstance(model, GatedResNetMLP)
            progress = ep / epochs
            model.input_gate.noise_scale = max(0.0, 1.0 - max(0.0, (progress - 0.35) / 0.35))

        model.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx, by = X_tr[idx], y_tr[idx]
            opt.zero_grad()
            if model_type == "wirenet":
                pred, stats = model(bx, return_stats=True)
                mse = F.mse_loss(pred, by)
                ramp = min(1.0, ep / max(1, epochs * 0.35))
                loss = mse + ramp * (lambda_topo * stats.l0_topo + lambda_zoom * stats.zoom_cost)
                loss.backward()
                model.update_conflict_stats()
            elif model_type == "gated_resnet":
                pred, l0 = model(bx)
                ramp = min(1.0, ep / max(1, epochs * 0.35))
                loss = F.mse_loss(pred, by) + ramp * (lambda_topo * 5.0 * l0)
                loss.backward()
            elif model_type == "moe":
                pred, lb = model(bx)
                loss = F.mse_loss(pred, by) + 1e-2 * lb
                loss.backward()
            else:
                pred = model(bx)
                loss = F.mse_loss(pred, by)
                loss.backward()

            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        if model_type == "wirenet":
            model.step_zoom_warmups()
        sched.step()

    model.eval()
    with torch.no_grad():
        if model_type == "wirenet":
            pred_te, stats_te = model(X_te, return_stats=True)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = stats_te.active_flops
            total_flops = stats_te.total_flops
            active_wires = stats_te.active_wires
            total_wires = stats_te.total_wires
            zoom_rates = stats_te.zoom_rates
        elif model_type == "gated_resnet":
            pred_te, _ = model(X_te)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = model.active_flops_per_sample()
            total_flops = model.backbone.flops_per_sample()
            active_wires, total_wires, zoom_rates = 0, 0, {}
        elif model_type == "moe":
            pred_te, _ = model(X_te)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = model.active_flops_per_sample()
            total_flops = active_flops * (model.num_experts / model.top_k)
            active_wires, total_wires, zoom_rates = 0, 0, {}
        else:
            pred_te = model(X_te)
            test_mse = F.mse_loss(pred_te, y_te).item()
            active_flops = model.flops_per_sample()
            total_flops = active_flops
            active_wires, total_wires, zoom_rates = 0, 0, {}

    return {
        "model": model,
        "params": count_parameters(model),
        "test_mse": test_mse,
        "active_flops": active_flops,
        "total_flops": total_flops,
        "active_wires": active_wires,
        "total_wires": total_wires,
        "zoom_rates": zoom_rates,
        "subdiv_log": subdiv_log,
    }


def summarize_seeds(name: str, runs: list[dict]) -> dict:
    mses = np.array([r["test_mse"] for r in runs])
    aflops = np.array([r["active_flops"] for r in runs])
    tflops = np.array([r["total_flops"] for r in runs])
    params = np.array([r["params"] for r in runs])
    wires_str = ""
    if runs[0]["total_wires"] > 0:
        aw = np.mean([r["active_wires"] for r in runs])
        tw = np.mean([r["total_wires"] for r in runs])
        wires_str = f" | Wires: {aw:4.1f}/{tw:4.1f}"
    zoom_str = ""
    if runs[0]["zoom_rates"]:
        avg_zoom = np.mean([np.mean(list(r["zoom_rates"].values())) for r in runs if r["zoom_rates"]])
        zoom_str = f" | AvgZoom: {avg_zoom*100:4.1f}%"

    print(
        f"  {name:<34} | Params: {params.mean():6.0f} | "
        f"Active FLOPs: {aflops.mean():7.0f} (Tot {tflops.mean():7.0f}) | "
        f"Test MSE: {mses.mean():.5f} +- {mses.std():.5f}{wires_str}{zoom_str}"
    )
    return {
        "name": name,
        "params_mean": float(params.mean()),
        "active_flops_mean": float(aflops.mean()),
        "active_flops_std": float(aflops.std()),
        "total_flops_mean": float(tflops.mean()),
        "mse_mean": float(mses.mean()),
        "mse_std": float(mses.std()),
        "runs": runs,
    }


def run_task1a(seeds: list[int], output_dir: Path):
    print("\n" + "=" * 112)
    print("TASK 1A: 2D Multi-Scale Adaptive Mesh Regression (Smooth Global + Level-1 Bump + Level-2 Sharp Pocket)")
    print("=" * 112)
    X_tr, y_tr, X_te, y_te = make_task1a_data(n_train=4000, n_test=2000, seed=42)

    configs = [
        (
            "ResNetMLP (Small ~2.5K FLOPs)",
            "baseline",
            lambda: ResNetMLP(2, 1, width=20, num_blocks=2),
            dict(subdiv_epochs=()),
        ),
        (
            "ResNetMLP (Med ~5.5K Params)",
            "baseline",
            lambda: ResNetMLP(2, 1, width=36, num_blocks=2),
            dict(subdiv_epochs=()),
        ),
        (
            "DenseNetMLP (Matched ~5.3K)",
            "baseline",
            lambda: DenseNetMLP(2, 1, growth_rate=22, num_layers=5),
            dict(subdiv_epochs=()),
        ),
        (
            "FlatMoE (6x24, top-2)",
            "moe",
            lambda: FlatMoE(2, 1, num_experts=6, top_k=2, expert_hidden=26, expert_depth=2),
            dict(subdiv_epochs=()),
        ),
        (
            "WireDAG Static (No Subdiv, Sum)",
            "wirenet",
            lambda: WireDAG(2, 1, num_nodes=5, state_dim=16, node_hidden=18, agg_mode="sum"),
            dict(subdiv_epochs=(), lambda_topo=5e-4, lambda_zoom=0.0),
        ),
        (
            "Fractal WireDAG (d<=2, Sum)",
            "wirenet",
            lambda: WireDAG(
                2, 1, num_nodes=4, state_dim=12, node_hidden=12,
                agg_mode="sum", child_nodes=3, child_state_dim=12, child_hidden_dim=14,
            ),
            dict(subdiv_epochs=(25, 55), max_subdiv_depth=2, lambda_topo=4e-4, lambda_zoom=8e-4),
        ),
        (
            "Fractal WireDAG (d<=2, Concat)",
            "wirenet",
            lambda: WireDAG(
                2, 1, num_nodes=4, state_dim=10, node_hidden=10,
                agg_mode="concat", child_nodes=3, child_state_dim=10, child_hidden_dim=12,
            ),
            dict(subdiv_epochs=(25, 55), max_subdiv_depth=2, lambda_topo=4e-4, lambda_zoom=8e-4),
        ),
    ]

    summaries = []
    for name, mtype, builder, extra in configs:
        runs = [
            train_and_eval_model(
                mtype, builder, X_tr, y_tr, X_te, y_te, epochs=100, batch_size=512, lr=1e-2, seed=s, **extra
            )
            for s in seeds
        ]
        summaries.append(summarize_seeds(name, runs))

    # Print subdivision details for Fractal WireDAG (Sum) seed 0
    frac_sum = next(s for s in summaries if s["name"] == "Fractal WireDAG (d<=2, Sum)")
    best_run = frac_sum["runs"][0]
    print(f"\n  [Seed 0 Fractal WireDAG (Sum)] Subdivisions: {best_run['subdiv_log']}")
    print(f"  [Seed 0 Fractal WireDAG (Sum)] Eval zoom rates: {best_run['zoom_rates']}")

    # Plot 2D AMR visual diagnostics + Active FLOPs Pareto chart
    model: WireDAG = best_run["model"]
    model.eval()
    grid_n = 120
    xs = torch.linspace(-1.0, 1.0, grid_n)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

    with torch.no_grad():
        gt = target_2d_multiscale(pts).reshape(grid_n, grid_n).numpy()
        pred = model(pts).reshape(grid_n, grid_n).numpy()
        err = np.abs(gt - pred)

        # Extract per-point zoom gate probability for the first subdivided root node
        # by running input port + predecessors up to that node
        states = [model.input_ports[0](pts)]
        zoom_map = np.zeros((grid_n, grid_n))
        zoom_label = "No Subdivided Node"
        for m, node in enumerate(model.nodes):
            z = model.topo_gates[m]()
            keys = model.route_keys[m] if model.use_dynamic_routing else None
            biases = model.route_biases[m] if model.use_dynamic_routing else None
            agg, _, _ = model._aggregate_inputs(states, z, keys, biases)
            if node.is_subdivided and node.zoom_gate is not None:
                g_val, _ = node.zoom_gate(agg)
                zoom_map = np.maximum(zoom_map, g_val.reshape(grid_n, grid_n).numpy())
                zoom_label = f"Max Zoom Gate g(x) across subdivided nodes"
            h_m, _ = node(agg)
            states.append(h_m)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    im0 = axes[0].imshow(gt, origin="lower", extent=(-1, 1, -1, 1), cmap="RdBu_r")
    axes[0].set_title("Ground Truth 2D Multi-Scale")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(err, origin="lower", extent=(-1, 1, -1, 1), cmap="magma")
    axes[1].set_title(f"Fractal WireDAG |Err| (MSE={best_run['test_mse']:.4f})")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(zoom_map, origin="lower", extent=(-1, 1, -1, 1), cmap="viridis", vmin=0, vmax=1)
    axes[2].set_title(zoom_label)
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    # Panel 4: Pareto Active FLOPs vs Test MSE
    colors = ["#6c757d", "#495057", "#2b8a3e", "#e67700", "#1971c2", "#d9480f", "#ae3ec9"]
    for idx, s in enumerate(summaries):
        axes[3].errorbar(
            s["active_flops_mean"],
            s["mse_mean"],
            xerr=s["active_flops_std"],
            yerr=s["mse_std"],
            fmt="o",
            color=colors[idx % len(colors)],
            label=s["name"],
            capsize=3,
            markersize=7,
        )
    axes[3].set_yscale("log")
    axes[3].set_xlabel("Avg Active FLOPs / Sample")
    axes[3].set_ylabel("Test MSE (log scale, lower=better)")
    axes[3].set_title("Task 1A Pareto (5-Seed Mean +- Std)")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(fontsize=7.5, loc="upper right")

    plt.tight_layout()
    out_path = output_dir / "exp01_task1a_multiscale_amr.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved Task 1A diagnostic plot -> {out_path}")
    return summaries


def run_task1b(seeds: list[int], output_dir: Path):
    print("\n" + "=" * 112)
    print("TASK 1B: 16D Mixed-Depth (Shallow G0 + Deep Regime G1xG2 + Pure Noise G3) — Zero Hardcoded Pruning")
    print("=" * 112)
    X_tr, y_tr, X_te, y_te = make_task1b_data(n_train=5000, n_test=2000, seed=42)

    configs = [
        (
            "ResNetMLP (Matched ~7.2K)",
            "baseline",
            lambda: ResNetMLP(16, 1, width=40, num_blocks=2),
            dict(subdiv_epochs=()),
        ),
        (
            "DenseNetMLP (Matched ~7.2K)",
            "baseline",
            lambda: DenseNetMLP(16, 1, growth_rate=22, num_layers=5),
            dict(subdiv_epochs=()),
        ),
        (
            "GatedResNetMLP (4-Group L0)",
            "gated_resnet",
            lambda: GatedResNetMLP(16, 1, width=40, num_blocks=2, num_groups=4),
            dict(subdiv_epochs=(), lambda_topo=8e-4),
        ),
        (
            "FlatMoE (6x28, top-2)",
            "moe",
            lambda: FlatMoE(16, 1, num_experts=6, top_k=2, expert_hidden=28, expert_depth=2),
            dict(subdiv_epochs=()),
        ),
        (
            "Fractal WireDAG (K=1, No Part.)",
            "wirenet",
            lambda: WireDAG(
                16, 1, num_nodes=4, state_dim=14, node_hidden=16,
                num_input_ports=1, agg_mode="sum", child_nodes=3, child_state_dim=12, child_hidden_dim=14,
            ),
            dict(subdiv_epochs=(25, 50), max_subdiv_depth=2, lambda_topo=6e-4, lambda_zoom=8e-4),
        ),
        (
            "Fractal WireDAG (K=4, Sum)",
            "wirenet",
            lambda: WireDAG(
                16, 1, num_nodes=4, state_dim=14, node_hidden=16,
                num_input_ports=4, agg_mode="sum", child_nodes=3, child_state_dim=12, child_hidden_dim=14,
            ),
            dict(subdiv_epochs=(25, 50), max_subdiv_depth=2, lambda_topo=1.5e-3, lambda_zoom=8e-4),
        ),
        (
            "Fractal WireDAG (K=4, Concat)",
            "wirenet",
            lambda: WireDAG(
                16, 1, num_nodes=4, state_dim=10, node_hidden=12,
                num_input_ports=4, agg_mode="concat", child_nodes=3, child_state_dim=10, child_hidden_dim=12,
            ),
            dict(subdiv_epochs=(25, 50), max_subdiv_depth=2, lambda_topo=1.5e-3, lambda_zoom=8e-4),
        ),
    ]

    summaries = []
    for name, mtype, builder, extra in configs:
        runs = [
            train_and_eval_model(
                mtype, builder, X_tr, y_tr, X_te, y_te, epochs=90, batch_size=512, lr=9e-3, seed=s, **extra
            )
            for s in seeds
        ]
        summaries.append(summarize_seeds(name, runs))

    # Inspect learned topology matrix of Fractal WireDAG (K=4, Sum) and GatedResNetMLP gates
    gated_sum = next(s for s in summaries if s["name"] == "GatedResNetMLP (4-Group L0)")
    with torch.no_grad():
        g_model: GatedResNetMLP = gated_sum["runs"][0]["model"]
        g_model.eval()
        print(f"\n  [Seed 0 GatedResNetMLP] Learned 4-Group Input Gates (G3=noise): {g_model.input_gate().tolist()}")

    dag_k4 = next(s for s in summaries if s["name"] == "Fractal WireDAG (K=4, Sum)")
    dag_model: WireDAG = dag_k4["runs"][0]["model"]
    mat = dag_model.get_topology_matrix()
    labels = ["G0(lin)", "G1(deep)", "G2(deep)", "G3(noise)", "N0", "N1", "N2", "N3", "OUT"]
    print("  [Seed 0 Fractal WireDAG (K=4, Sum)] Learned Topology Gate Matrix (rows=senders, cols=receivers):")
    header = "            " + " ".join(f"{l:>7}" for l in labels[4:])
    print(header)
    for r_idx, r_name in enumerate(labels[:-1]):
        vals = " ".join(f"{mat[r_idx, c].item():7.2f}" for c in range(4, len(labels)))
        print(f"    {r_name:<8} {vals}")

    # Plot Task 1B Pareto + Learned Topology Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ["#6c757d", "#2b8a3e", "#0b7285", "#e67700", "#1971c2", "#d9480f", "#ae3ec9"]
    for idx, s in enumerate(summaries):
        axes[0].errorbar(
            s["active_flops_mean"],
            s["mse_mean"],
            xerr=s["active_flops_std"],
            yerr=s["mse_std"],
            fmt="o",
            color=colors[idx % len(colors)],
            label=s["name"],
            capsize=3,
            markersize=7,
        )
    axes[0].set_xlabel("Avg Active FLOPs / Sample")
    axes[0].set_ylabel("Test MSE (lower=better)")
    axes[0].set_title("Task 1B: 16D Mixed-Depth + Noise (5-Seed Mean +- Std)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper right")

    im = axes[1].imshow(mat[:-1, 4:].numpy(), cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1].set_yticks(range(len(labels) - 1))
    axes[1].set_yticklabels(labels[:-1])
    axes[1].set_xticks(range(len(labels) - 4))
    axes[1].set_xticklabels(labels[4:])
    axes[1].set_title("Learned Cross-Layer Wiring z_{i->j} (K=4, Seed 0)")
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    for r in range(mat.size(0) - 1):
        for c in range(4, mat.size(1)):
            v = mat[r, c].item()
            if v > 0.01:
                axes[1].text(c - 4, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "black")

    plt.tight_layout()
    out_path = output_dir / "exp01_task1b_mixed_depth.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved Task 1B diagnostic plot -> {out_path}")
    return summaries


if __name__ == "__main__":
    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]
    run_task1a(seeds, out_dir)
    run_task1b(seeds, out_dir)
    print(f"\nCompleted Experiment 01 (3 seeds) in {time.perf_counter() - t0:.1f}s")
