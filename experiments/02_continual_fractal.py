"""
Experiment 02B: Continual / Incremental Learning via Fractal Subdivision (NO Task ID at Test Time)
==================================================================================================
Tests whether Non-Destructive Fractal Subdivision with Frozen Coarse Scales + Novelty-Gated Zoom
solves catastrophic forgetting without Task IDs at test time—evaluated apples-to-apples against
strong continual learning baselines across 3 random seeds:

  Baselines:
    - ResNetMLP (Sequential Fine-Tune)          [0% replay]
    - ResNetMLP + EWC (Empirical Fisher)        [0% replay]
    - ResNetMLP + Replay                        [tiny replay buffer]
    - ResNetMLP + EWC + Replay                  [tiny replay buffer]
    - ResNetMLP (Joint Multi-Task Oracle)       [upper bound]

  WireNet:
    - Fractal WireNet (Zero-Replay Novelty Zoom)    [0% replay, d = 0 -> 1 -> 2 -> 3]
    - Fractal WireNet + Tiny Replay                 [same tiny replay buffer]

Benchmarks:
  2A: 4-Task Multi-Regime Continual Classification (16D -> 4 classes, conflicting rules across domains)
  2B: Real Handwritten Digits (64D sklearn load_digits, 10 classes, 4 sequential domains:
      Upright -> 90-deg Rotated -> 180-deg Flipped -> Contrast-Inverted)
"""

from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

from wirenet import (
    EWCRegularizer,
    ReplayBuffer,
    ResNetMLP,
    WireDAG,
    count_total_parameters,
)


# =====================================================================
# Benchmark 2A: 4-Task Multi-Regime Continual Classification (16D -> 4)
# =====================================================================
def make_benchmark_2a(n_train: int = 1200, n_test: int = 400, seed: int = 42):
    """
    4 sequential domains in R^16, 4 classes, NO task ID at test time.
    Each task occupies a distinct domain shift with shared + task-specific subspaces
    and conflicting nonlinear decision boundaries (so sequential fine-tuning forgets heavily).
    """
    gen = torch.Generator().manual_seed(seed)
    N = n_train + n_test

    # Domain centers separated in R^16
    centers = [
        torch.tensor([+2.0, +2.0, 0.0, 0.0] + [0.0] * 12),
        torch.tensor([-2.0, +2.0, +1.5, 0.0] + [0.0] * 12),
        torch.tensor([-2.0, -2.0, 0.0, +1.5] + [0.0] * 12),
        torch.tensor([+2.0, -2.0, -1.5, -1.5] + [0.0] * 12),
    ]
    # Shared projection directions + task-specific rule flips/rotations
    u1 = torch.randn(16, generator=gen)
    u1 = u1 / u1.norm()
    u2 = torch.randn(16, generator=gen)
    u2 = u2 - (u2 @ u1) * u1
    u2 = u2 / u2.norm()
    u3 = torch.randn(16, generator=gen)
    u3 = u3 / u3.norm()

    tasks = []
    for t in range(4):
        z = torch.randn(N, 16, generator=gen) * 0.85
        X = z + centers[t].unsqueeze(0)
        p1 = z @ u1
        p2 = z @ u2
        p3 = z @ u3

        # Distinct conflicting nonlinear boundaries per task
        if t == 0:
            b0 = (p1 * p2 + 0.3 * p3 > 0.0).long()
            b1 = (p1 ** 2 - p2 ** 2 + 0.4 * p1 > 0.0).long()
        elif t == 1:
            b0 = (-p1 * p2 + 0.4 * p3 > 0.0).long()
            b1 = (p2 - 0.8 * p1 + 0.3 * torch.sin(2.0 * p3) > 0.0).long()
        elif t == 2:
            b0 = (torch.sin(2.0 * p1) + p2 * p3 > 0.0).long()
            b1 = (-p1 ** 2 + p2 ** 2 - 0.5 * p3 > 0.0).long()
        else:
            b0 = (p1 + p2 - 0.7 * p3 ** 2 + 0.4 > 0.0).long()
            b1 = (p1 * p3 - p2 + 0.25 > 0.0).long()

        y = b0 * 2 + b1
        tasks.append((f"Regime {t}", X[:n_train], y[:n_train], X[n_train:], y[n_train:]))
    return tasks


# =====================================================================
# Benchmark 2B: Real Handwritten Digits (64D, 10 Classes, 4 Domains)
# =====================================================================
def make_benchmark_2b(seed: int = 42):
    """
    Real 8x8 handwritten digits (sklearn load_digits, 1,797 images, 10 classes).
    4 sequential domains (NO task ID at test time):
      T0: Upright digits
      T1: 90-degree rotated digits
      T2: 180-degree rotated digits
      T3: Contrast-inverted digits (1 - x)
    """
    digits = load_digits()
    imgs = digits.images.astype(np.float32) / 16.0  # (1797, 8, 8) in [0, 1]
    labels = digits.target.astype(np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(imgs))
    split = int(0.75 * len(imgs))
    tr_idx, te_idx = perm[:split], perm[split:]

    def make_domain(transform_fn):
        tr_x = np.stack([transform_fn(imgs[i]) for i in tr_idx]).reshape(-1, 64)
        te_x = np.stack([transform_fn(imgs[i]) for i in te_idx]).reshape(-1, 64)
        # Center around 0 while keeping domain differences intact
        tr_x = (tr_x - 0.5) * 2.0
        te_x = (te_x - 0.5) * 2.0
        return (
            torch.tensor(tr_x, dtype=torch.float32),
            torch.tensor(labels[tr_idx], dtype=torch.long),
            torch.tensor(te_x, dtype=torch.float32),
            torch.tensor(labels[te_idx], dtype=torch.long),
        )

    return [
        ("Upright", *make_domain(lambda im: im)),
        ("Rot-90", *make_domain(lambda im: np.rot90(im, k=1))),
        ("Rot-180", *make_domain(lambda im: np.rot90(im, k=2))),
        ("Inverted", *make_domain(lambda im: 1.0 - im)),
    ]


# =====================================================================
# Evaluation & Training Loops
# =====================================================================
@torch.no_grad()
def eval_tasks(model: nn.Module, tasks: list[tuple], upto: int | None = None) -> tuple[list[float], list[float]]:
    model.eval()
    limit = len(tasks) if upto is None else upto
    accs, flops = [], []
    is_dag = isinstance(model, WireDAG)
    for t in range(limit):
        _, _, _, X_te, y_te = tasks[t]
        if is_dag:
            logits, stats = model(X_te, return_stats=True)
            flops.append(stats.active_flops)
        else:
            logits = model(X_te)
            flops.append(model.flops_per_sample())  # type: ignore[operator]
        acc = (logits.argmax(dim=-1) == y_te).float().mean().item() * 100.0
        accs.append(acc)
    return accs, flops


def train_resnet_continual(
    tasks: list[tuple],
    in_dim: int,
    num_classes: int,
    width: int,
    num_blocks: int,
    use_ewc: bool = False,
    ewc_lam: float = 500.0,
    replay_per_task: int = 0,
    joint_oracle: bool = False,
    epochs_per_task: int = 60,
    batch_size: int = 256,
    lr: float = 5e-3,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResNetMLP(in_dim=in_dim, out_dim=num_classes, width=width, num_blocks=num_blocks)

    if joint_oracle:
        X_all = torch.cat([t[1] for t in tasks], dim=0)
        y_all = torch.cat([t[2] for t in tasks], dim=0)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task * 2)
        for _ in range(epochs_per_task * 2):
            model.train()
            perm = torch.randperm(X_all.size(0))
            for s in range(0, X_all.size(0), batch_size):
                idx = perm[s : s + batch_size]
                opt.zero_grad()
                loss = F.cross_entropy(model(X_all[idx]), y_all[idx])
                loss.backward()
                opt.step()
            sched.step()
        final_accs, final_flops = eval_tasks(model, tasks)
        return {
            "final_accs": final_accs,
            "avg_acc": float(np.mean(final_accs)),
            "forgetting": 0.0,
            "params": count_total_parameters(model),
            "flops_per_task": final_flops,
        }

    ewc = EWCRegularizer(lam=ewc_lam) if use_ewc else None
    replay = ReplayBuffer(samples_per_task=replay_per_task) if replay_per_task > 0 else None
    acc_matrix = np.zeros((len(tasks), len(tasks)))

    for t_idx, (_, X_tr, y_tr, _, _) in enumerate(tasks):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)
        for _ in range(epochs_per_task):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0), batch_size):
                idx = perm[s : s + batch_size]
                bx, by = X_tr[idx], y_tr[idx]
                opt.zero_grad()
                loss = F.cross_entropy(model(bx), by)
                if replay is not None and replay.has_data():
                    rx, ry = replay.sample(min(batch_size, 64))
                    loss = loss + F.cross_entropy(model(rx), ry)
                if ewc is not None and t_idx > 0:
                    loss = loss + ewc.penalty(model)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        if ewc is not None:
            ewc.consolidate(model, X_tr, y_tr)
        if replay is not None:
            replay.add_task(X_tr, y_tr, seed=seed * 100 + t_idx)

        accs_so_far, _ = eval_tasks(model, tasks, upto=t_idx + 1)
        for j, a in enumerate(accs_so_far):
            acc_matrix[t_idx, j] = a

    final_accs, final_flops = eval_tasks(model, tasks)
    # Standard continual learning forgetting metric: mean over previous tasks of (max_j - final_j)
    forgetting = float(np.mean([acc_matrix[:-1, j].max() - acc_matrix[-1, j] for j in range(len(tasks) - 1)]))
    return {
        "final_accs": final_accs,
        "avg_acc": float(np.mean(final_accs)),
        "forgetting": forgetting,
        "params": count_total_parameters(model),
        "flops_per_task": final_flops,
    }


def train_wirenet_continual(
    tasks: list[tuple],
    in_dim: int,
    num_classes: int,
    state_dim: int,
    node_hidden: int,
    child_nodes: int = 3,
    child_state_dim: int | None = None,
    child_hidden_dim: int | None = None,
    use_novelty_envelope: bool = True,
    num_prototypes: int = 12,
    lo_quantile: float = 0.85,
    margin_scale: float = 1.6,
    replay_per_task: int = 0,
    epochs_per_task: int = 60,
    batch_size: int = 256,
    lr: float = 8e-3,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = WireDAG(
        in_dim=in_dim,
        out_dim=num_classes,
        num_nodes=2,
        state_dim=state_dim,
        node_hidden=node_hidden,
        num_input_ports=1,
        agg_mode="sum",
        use_dynamic_routing=True,
        child_nodes=2,
        child_state_dim=child_state_dim if child_state_dim is not None else state_dim,
        child_hidden_dim=child_hidden_dim if child_hidden_dim is not None else node_hidden,
        fractal_readout=True,
    )
    model.set_gate_noise(0.0)

    replay = ReplayBuffer(samples_per_task=replay_per_task) if replay_per_task > 0 else None
    acc_matrix = np.zeros((len(tasks), len(tasks)))
    captured: dict[str, torch.Tensor] | None = None
    subdiv_history: list[str] = []

    for t_idx, (_, X_tr, y_tr, _, _) in enumerate(tasks):
        if t_idx == 0:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
        else:
            # Freeze all previous scales and subdivide the active frontier leaf (d -> d+1)
            sub_name, trainable_params = model.expand_frontier_for_new_task(
                captured_activations=captured,
                use_novelty_envelope=use_novelty_envelope,
                use_learned_zoom_gate=(replay_per_task > 0),
                num_prototypes=num_prototypes,
                lo_quantile=lo_quantile,
                margin_scale=margin_scale,
                zoom_warmup_epochs=0,
                target_index=-1,
            )
            subdiv_history.append(sub_name)
            model.set_gate_noise(0.0)

        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task)

        for _ in range(epochs_per_task):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0), batch_size):
                idx = perm[s : s + batch_size]
                bx, by = X_tr[idx], y_tr[idx]
                opt.zero_grad()
                loss = F.cross_entropy(model(bx), by)
                if replay is not None and replay.has_data():
                    rx, ry = replay.sample(min(batch_size, 64))
                    # Replay teaches the new zoom_gate to stay closed on overlapping old samples
                    loss = loss + 1.5 * F.cross_entropy(model(rx), ry)
                if loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, 2.0)
                    opt.step()
            sched.step()

        # Capture frontier leaf activations on Task t_idx BEFORE freezing for next task
        if t_idx + 1 < len(tasks):
            captured = model.capture_frontier_activations(X_tr)
        if replay is not None:
            replay.add_task(X_tr, y_tr, seed=seed * 100 + t_idx)

        accs_so_far, _ = eval_tasks(model, tasks, upto=t_idx + 1)
        for j, a in enumerate(accs_so_far):
            acc_matrix[t_idx, j] = a

    final_accs, final_flops = eval_tasks(model, tasks)
    forgetting = float(np.mean([acc_matrix[:-1, j].max() - acc_matrix[-1, j] for j in range(len(tasks) - 1)]))
    return {
        "final_accs": final_accs,
        "avg_acc": float(np.mean(final_accs)),
        "forgetting": forgetting,
        "params": count_total_parameters(model),
        "flops_per_task": final_flops,
        "max_depth": model.max_depth(),
        "subdiv_history": subdiv_history,
    }


def summarize_continual(name: str, runs: list[dict], replay_label: str) -> dict:
    avg_accs = np.array([r["avg_acc"] for r in runs])
    forgets = np.array([r["forgetting"] for r in runs])
    per_task = np.mean([r["final_accs"] for r in runs], axis=0)
    flops_task = np.mean([r["flops_per_task"] for r in runs], axis=0)
    params = int(np.mean([r["params"] for r in runs]))
    t_str = " / ".join(f"{a:4.1f}" for a in per_task)
    f_str = f"{flops_task[0]:.0f}->{flops_task[-1]:.0f}" if abs(flops_task[0] - flops_task[-1]) > 10 else f"{flops_task.mean():.0f}"
    print(
        f"  {name:<34} | {replay_label:<6} | Params: {params:6d} | "
        f"AvgAcc: {avg_accs.mean():5.2f} +- {avg_accs.std():4.2f}% | "
        f"Forget: {forgets.mean():5.2f}% | PerTask: [{t_str}] | FLOPs: {f_str}"
    )
    return {
        "name": name,
        "replay": replay_label,
        "params": params,
        "avg_acc_mean": float(avg_accs.mean()),
        "avg_acc_std": float(avg_accs.std()),
        "forget_mean": float(forgets.mean()),
        "forget_std": float(forgets.std()),
        "per_task": per_task.tolist(),
        "flops_per_task": flops_task.tolist(),
    }


def run_benchmark(
    title: str,
    tasks: list[tuple],
    in_dim: int,
    num_classes: int,
    resnet_width: int,
    resnet_blocks: int,
    wire_state: int,
    wire_hidden: int,
    replay_per_task: int,
    replay_pct_str: str,
    ewc_lam: float,
    epochs_per_task: int,
    num_prototypes: int,
    lo_quantile: float,
    seeds: list[int],
) -> list[dict]:
    print("\n" + "=" * 124)
    print(title)
    print("=" * 124)

    configs = [
        (
            "ResNetMLP (Seq Fine-Tune)",
            "0%",
            lambda s: train_resnet_continual(
                tasks, in_dim, num_classes, resnet_width, resnet_blocks,
                epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            "ResNetMLP + EWC",
            "0%",
            lambda s: train_resnet_continual(
                tasks, in_dim, num_classes, resnet_width, resnet_blocks,
                use_ewc=True, ewc_lam=ewc_lam, epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            "Fractal WireNet (Novelty Zoom)",
            "0%",
            lambda s: train_wirenet_continual(
                tasks, in_dim, num_classes, wire_state, wire_hidden,
                use_novelty_envelope=True, num_prototypes=num_prototypes,
                lo_quantile=lo_quantile, replay_per_task=0,
                epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            f"ResNetMLP + Replay ({replay_pct_str})",
            replay_pct_str,
            lambda s: train_resnet_continual(
                tasks, in_dim, num_classes, resnet_width, resnet_blocks,
                replay_per_task=replay_per_task, epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            f"ResNetMLP + EWC + Replay ({replay_pct_str})",
            replay_pct_str,
            lambda s: train_resnet_continual(
                tasks, in_dim, num_classes, resnet_width, resnet_blocks,
                use_ewc=True, ewc_lam=ewc_lam, replay_per_task=replay_per_task,
                epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            f"Fractal WireNet + Replay ({replay_pct_str})",
            replay_pct_str,
            lambda s: train_wirenet_continual(
                tasks, in_dim, num_classes, wire_state, wire_hidden,
                use_novelty_envelope=True, num_prototypes=num_prototypes,
                lo_quantile=lo_quantile, replay_per_task=replay_per_task,
                epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
        (
            "ResNetMLP (Joint Oracle Ceiling)",
            "100%",
            lambda s: train_resnet_continual(
                tasks, in_dim, num_classes, resnet_width, resnet_blocks,
                joint_oracle=True, epochs_per_task=epochs_per_task, seed=s,
            ),
        ),
    ]

    results = []
    for name, rlabel, fn in configs:
        runs = [fn(s) for s in seeds]
        results.append(summarize_continual(name, runs, rlabel))
    return results


def plot_continual_results(res_2a: list[dict], res_2b: list[dict], output_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=160)

    for row, (title, res, task_labels) in enumerate([
        ("Benchmark 2A: 4-Regime Continual 16D (No Task ID)", res_2a, ["T0", "T1", "T2", "T3"]),
        ("Benchmark 2B: Real Digits 64D — 4 Domains (No Task ID)", res_2b, ["Upright", "Rot-90", "Rot-180", "Invert"]),
    ]):
        # Left panel: Average Accuracy vs Forgetting bar comparison
        ax = axes[row, 0]
        names = [r["name"] for r in res]
        accs = [r["avg_acc_mean"] for r in res]
        stds = [r["avg_acc_std"] for r in res]
        colors = ["#868e96", "#495057", "#d9480f", "#1971c2", "#3b5bdb", "#e8590c", "#2b8a3e"]
        y_pos = np.arange(len(names))
        bars = ax.barh(y_pos, accs, xerr=stds, color=colors, alpha=0.9, capsize=3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Final Average Accuracy Across All 4 Tasks (%)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, 108)
        ax.grid(axis="x", alpha=0.3)
        for bar, r in zip(bars, res):
            ax.text(
                min(104, r["avg_acc_mean"] + r["avg_acc_std"] + 1.2),
                bar.get_y() + bar.get_height() / 2,
                f"{r['avg_acc_mean']:.1f}% (F={r['forget_mean']:.1f}%)",
                va="center",
                fontsize=7.8,
            )

        # Right panel: Per-task accuracy retention curves for key methods
        ax2 = axes[row, 1]
        x_idx = np.arange(4)
        key_indices = [0, 1, 2, 3, 5, 6]
        styles = [
            ("--o", "#868e96"),
            ("--s", "#495057"),
            ("-D", "#d9480f"),
            (":^", "#1971c2"),
            ("-*", "#e8590c"),
            ("-.", "#2b8a3e"),
        ]
        for idx, (st, col) in zip(key_indices, styles):
            r = res[idx]
            ax2.plot(x_idx, r["per_task"], st, color=col, linewidth=2.0, markersize=6, label=r["name"])
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels(task_labels)
        ax2.set_ylabel("Final Test Accuracy (%)")
        ax2.set_ylim(0, 105)
        ax2.set_title("Per-Task Retention After All 4 Tasks", fontsize=10.5, fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=7.5, loc="lower left")

    plt.tight_layout()
    out_path = output_dir / "exp02_continual_fractal.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved Experiment 02B continual learning plot -> {out_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]

    tasks_2a = make_benchmark_2a(n_train=1200, n_test=400, seed=42)
    res_2a = run_benchmark(
        title="BENCHMARK 2A: 4-Regime Continual 16D Classification (4 Classes, NO Task ID, 3 Seeds)",
        tasks=tasks_2a,
        in_dim=16,
        num_classes=4,
        resnet_width=64,
        resnet_blocks=2,
        wire_state=20,
        wire_hidden=24,
        replay_per_task=24,
        replay_pct_str="2%",
        ewc_lam=800.0,
        epochs_per_task=45,
        num_prototypes=10,
        lo_quantile=0.88,
        seeds=seeds,
    )

    tasks_2b = make_benchmark_2b(seed=42)
    res_2b = run_benchmark(
        title="BENCHMARK 2B: Real Handwritten Digits (64D, 10 Classes, 4 Domains, NO Task ID, 3 Seeds)",
        tasks=tasks_2b,
        in_dim=64,
        num_classes=10,
        resnet_width=96,
        resnet_blocks=2,
        wire_state=28,
        wire_hidden=32,
        replay_per_task=40,
        replay_pct_str="3%",
        ewc_lam=1200.0,
        epochs_per_task=45,
        num_prototypes=15,
        lo_quantile=0.88,
        seeds=seeds,
    )

    plot_continual_results(res_2a, res_2b, out_dir)
    print(f"Completed Experiment 02B (3 seeds) in {time.perf_counter() - t0:.1f}s")
