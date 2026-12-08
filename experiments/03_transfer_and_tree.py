"""
Experiment 03: Forward-Transfer Ablation & O(log T) Fractal Tree Scaling (Real 64D Digits)
==========================================================================================
Answers the two core reviewer questions after Experiment 02B (3 seeds, NO Task ID at test time):

  Benchmark 3A — Few-Shot Forward-Transfer Ablation (Real 64D Digits, 4 Domains):
    Task 0 (Upright): full 1,347 samples
    Task 1 (Noisy Upright): few-shot 60 samples (~6/class!)
    Task 2 (Shifted Upright): few-shot 60 samples (~6/class!)
    Task 3 (Contrast-Inverted): few-shot 60 samples (~6/class!)
    Compares:
      - ResNetMLP + EWC (0% replay)
      - ResNetMLP + EWC + Replay (3%)
      - Independent Prototype Ensemble (0% replay — SAME NoveltyEnvelope routing, ZERO fractal reuse)
      - Fractal Tree (Residual Logits Only, no parent feature skip)
      - Fractal Tree (Full: Residual Logits + Frozen Parent Features a_{parent} + raw_x)

  Benchmark 3B — 8-Task Continual Scaling (Real 64D Digits, 8 Sequential Domains, 0% Replay):
    T0: Upright | T1: Rot-90 | T2: Rot-180 | T3: Rot-270
    T4: Inverted | T5: Inverted-Rot-90 | T6: Horiz-Flip | T7: Noisy-Upright
    Compares:
      - ResNetMLP (Seq) / ResNetMLP + EWC / ResNetMLP + EWC + Replay (3%)
      - Independent Prototype Ensemble (8 standalone MLPs)
      - Fractal WireNet Linear Chain (max_children=1, depth 0..7 -> O(T) active FLOPs)
      - Fractal WireNet Binary Tree (max_children=2, depth <= 3 -> O(log2 T) active FLOPs)
      - ResNetMLP (Joint 8-Task Oracle Ceiling)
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
    FractalTreeWireNet,
    IndependentPrototypeEnsemble,
    ReplayBuffer,
    ResNetMLP,
    count_total_parameters,
)


# =====================================================================
# Real 64D Handwritten Digits Domain Generators
# =====================================================================
def _load_split_digits(seed: int = 42):
    digits = load_digits()
    imgs = digits.images.astype(np.float32) / 16.0  # (1797, 8, 8) in [0, 1]
    labels = digits.target.astype(np.int64)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(imgs))
    split = int(0.75 * len(imgs))
    return imgs[perm[:split]], labels[perm[:split]], imgs[perm[split:]], labels[perm[split:]]


def _to_tensors(tr_imgs, tr_y, te_imgs, te_y):
    tr_x = (tr_imgs.reshape(-1, 64) - 0.5) * 2.0
    te_x = (te_imgs.reshape(-1, 64) - 0.5) * 2.0
    return (
        torch.tensor(tr_x, dtype=torch.float32),
        torch.tensor(tr_y, dtype=torch.long),
        torch.tensor(te_x, dtype=torch.float32),
        torch.tensor(te_y, dtype=torch.long),
    )


def _stratified_subsample(X: torch.Tensor, y: torch.Tensor, per_class: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    chosen = []
    y_np = y.numpy()
    for c in range(10):
        idx = np.where(y_np == c)[0]
        k = min(per_class, len(idx))
        chosen.append(rng.choice(idx, size=k, replace=False))
    sel = np.concatenate(chosen)
    rng.shuffle(sel)
    return X[sel], y[sel]


def make_benchmark_3a_fewshot(fewshot_per_class: int = 6, seed: int = 42):
    """
    Task 0 (Upright): full 1,347 training samples
    Tasks 1-3: few-shot (only 60 training samples = 6 per class!) on related domain shifts:
      T1: Heavy Gaussian Noise + Slight Dimming
      T2: 1-Pixel Spatial Shift (right+down) + Low-Level Background Bias
      T3: Inverted Contrast (1 - x)
    """
    tr_im, tr_y, te_im, te_y = _load_split_digits(seed=seed)
    rng = np.random.default_rng(seed + 10)

    def add_noise(arr):
        return np.clip(arr * 0.85 + rng.normal(0.0, 0.22, size=arr.shape).astype(np.float32) + 0.15, 0.0, 1.0)

    def shift_img(arr):
        return np.clip(np.roll(np.roll(arr, shift=1, axis=1), shift=1, axis=2) * 0.9 + 0.12, 0.0, 1.0)

    t0 = _to_tensors(tr_im, tr_y, te_im, te_y)
    t1_full = _to_tensors(add_noise(tr_im), tr_y, add_noise(te_im), te_y)
    t2_full = _to_tensors(shift_img(tr_im), tr_y, shift_img(te_im), te_y)
    t3_full = _to_tensors(1.0 - tr_im, tr_y, 1.0 - te_im, te_y)

    tasks = [("Upright(Full)", *t0)]
    for idx, (label, tup) in enumerate([
        ("Noisy(60)", t1_full),
        ("Shift(60)", t2_full),
        ("Invert(60)", t3_full),
    ], start=1):
        sub_x, sub_y = _stratified_subsample(tup[0], tup[1], per_class=fewshot_per_class, seed=seed + idx * 17)
        tasks.append((label, sub_x, sub_y, tup[2], tup[3]))
    return tasks


def make_benchmark_3b_8tasks(seed: int = 42):
    """
    8 sequential real 64D digit domains (NO task ID at test time):
      T0: Upright | T1: Rot-90 | T2: Rot-180 | T3: Rot-270
      T4: Inverted | T5: Inv-Rot-90 | T6: Horiz-Flip | T7: Noisy-Shift
    """
    tr_im, tr_y, te_im, te_y = _load_split_digits(seed=seed)
    rng = np.random.default_rng(seed + 99)

    def tf(arr, fn):
        return np.stack([fn(im) for im in arr])

    noisy_tr = np.clip(np.roll(tr_im, 1, axis=2) + rng.normal(0.0, 0.22, tr_im.shape).astype(np.float32) + 0.18, 0.0, 1.0)
    noisy_te = np.clip(np.roll(te_im, 1, axis=2) + rng.normal(0.0, 0.22, te_im.shape).astype(np.float32) + 0.18, 0.0, 1.0)

    specs = [
        ("Upright", tr_im, te_im),
        ("Rot-90", tf(tr_im, lambda im: np.rot90(im, 1)), tf(te_im, lambda im: np.rot90(im, 1))),
        ("Rot-180", tf(tr_im, lambda im: np.rot90(im, 2)), tf(te_im, lambda im: np.rot90(im, 2))),
        ("Rot-270", tf(tr_im, lambda im: np.rot90(im, 3)), tf(te_im, lambda im: np.rot90(im, 3))),
        ("Invert", 1.0 - tr_im, 1.0 - te_im),
        ("Inv-R90", tf(1.0 - tr_im, lambda im: np.rot90(im, 1)), tf(1.0 - te_im, lambda im: np.rot90(im, 1))),
        ("H-Flip", tf(tr_im, lambda im: np.fliplr(im)), tf(te_im, lambda im: np.fliplr(im))),
        ("NoisySh", noisy_tr, noisy_te),
    ]
    return [(name, *_to_tensors(a, tr_y, b, te_y)) for name, a, b in specs]


# =====================================================================
# Training & Evaluation Runners
# =====================================================================
@torch.no_grad()
def eval_all(model: nn.Module, tasks: list[tuple], upto: int | None = None) -> tuple[list[float], list[float], list[float]]:
    model.eval()
    limit = len(tasks) if upto is None else upto
    accs, flops, depths = [], [], []
    for t in range(limit):
        _, _, _, X_te, y_te = tasks[t]
        if isinstance(model, FractalTreeWireNet):
            logits, stats = model(X_te, return_stats=True)
            flops.append(stats.active_flops)
            depths.append(stats.avg_depth_visited)
        elif isinstance(model, IndependentPrototypeEnsemble):
            logits, fl = model(X_te, return_flops=True)
            flops.append(fl)
            depths.append(0.0)
        else:
            logits = model(X_te)
            flops.append(model.flops_per_sample())  # type: ignore[operator]
            depths.append(0.0)
        acc = (logits.argmax(dim=-1) == y_te).float().mean().item() * 100.0
        accs.append(acc)
    return accs, flops, depths


def run_resnet(
    tasks: list[tuple],
    width: int,
    use_ewc: bool = False,
    ewc_lam: float = 1200.0,
    replay_per_task: int = 0,
    joint_oracle: bool = False,
    epochs_per_task: int = 45,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResNetMLP(64, 10, width=width, num_blocks=2)

    if joint_oracle:
        X_all = torch.cat([t[1] for t in tasks], dim=0)
        y_all = torch.cat([t[2] for t in tasks], dim=0)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_per_task * 2)
        for _ in range(epochs_per_task * 2):
            model.train()
            perm = torch.randperm(X_all.size(0))
            for s in range(0, X_all.size(0), 256):
                idx = perm[s : s + 256]
                opt.zero_grad()
                F.cross_entropy(model(X_all[idx]), y_all[idx]).backward()
                opt.step()
            sched.step()
        accs, flops, depths = eval_all(model, tasks)
        return dict(final_accs=accs, avg_acc=float(np.mean(accs)), forgetting=0.0,
                    params=count_total_parameters(model), avg_flops=float(np.mean(flops)),
                    flops_per_task=flops, avg_depth=0.0, max_depth=0)

    ewc = EWCRegularizer(lam=ewc_lam) if use_ewc else None
    replay = ReplayBuffer(samples_per_task=replay_per_task) if replay_per_task > 0 else None
    acc_mat = np.zeros((len(tasks), len(tasks)))

    for t_idx, (_, X_tr, y_tr, _, _) in enumerate(tasks):
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
        ep = epochs_per_task if X_tr.size(0) >= 200 else epochs_per_task * 2
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
        bs = min(256, max(16, X_tr.size(0)))
        for _ in range(ep):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0), bs):
                idx = perm[s : s + bs]
                opt.zero_grad()
                loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
                if replay is not None and replay.has_data():
                    rx, ry = replay.sample(64)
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
        a_so_far, _, _ = eval_all(model, tasks, upto=t_idx + 1)
        for j, a in enumerate(a_so_far):
            acc_mat[t_idx, j] = a

    accs, flops, _ = eval_all(model, tasks)
    forgetting = float(np.mean([acc_mat[:-1, j].max() - acc_mat[-1, j] for j in range(len(tasks) - 1)]))
    return dict(final_accs=accs, avg_acc=float(np.mean(accs)), forgetting=forgetting,
                params=count_total_parameters(model), avg_flops=float(np.mean(flops)),
                flops_per_task=flops, avg_depth=0.0, max_depth=0)


def run_independent_ensemble(
    tasks: list[tuple],
    hidden_dim: int = 56,
    num_prototypes: int = 12,
    epochs_per_task: int = 45,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IndependentPrototypeEnsemble(64, 10, hidden_dim=hidden_dim)
    acc_mat = np.zeros((len(tasks), len(tasks)))

    for t_idx, (_, X_tr, y_tr, _, _) in enumerate(tasks):
        params = model.spawn_expert()
        opt = torch.optim.AdamW(params, lr=6e-3, weight_decay=2e-4)
        ep = epochs_per_task if X_tr.size(0) >= 200 else epochs_per_task * 2
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
        bs = min(256, max(16, X_tr.size(0)))
        for _ in range(ep):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0), bs):
                idx = perm[s : s + bs]
                opt.zero_grad()
                loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
                loss.backward()
                opt.step()
            sched.step()
        model.finish_current_expert(X_tr, num_prototypes=min(num_prototypes, max(4, X_tr.size(0) // 5)))
        a_so_far, _, _ = eval_all(model, tasks, upto=t_idx + 1)
        for j, a in enumerate(a_so_far):
            acc_mat[t_idx, j] = a

    accs, flops, _ = eval_all(model, tasks)
    forgetting = float(np.mean([acc_mat[:-1, j].max() - acc_mat[-1, j] for j in range(len(tasks) - 1)]))
    return dict(final_accs=accs, avg_acc=float(np.mean(accs)), forgetting=forgetting,
                params=count_total_parameters(model), avg_flops=float(np.mean(flops)),
                flops_per_task=flops, avg_depth=0.0, max_depth=0)


def run_fractal_tree(
    tasks: list[tuple],
    state_dim: int = 24,
    node_hidden: int = 28,
    max_children: int = 2,
    use_parent_features: bool = True,
    use_residual_logits: bool = True,
    num_prototypes: int = 12,
    lo_quantile: float = 0.88,
    epochs_per_task: int = 45,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FractalTreeWireNet(
        in_dim=64,
        out_dim=10,
        num_dag_nodes=2,
        state_dim=state_dim,
        node_hidden=node_hidden,
        max_children=max_children,
        use_parent_features=use_parent_features,
        use_residual_logits=use_residual_logits,
    )
    acc_mat = np.zeros((len(tasks), len(tasks)))
    tree_edges: list[str] = []

    for t_idx, (_, X_tr, y_tr, _, _) in enumerate(tasks):
        if t_idx == 0:
            trainable = [p for p in model.parameters() if p.requires_grad]
        else:
            edge_desc, trainable = model.spawn_child_for_new_task(X_tr, task_id=t_idx)
            tree_edges.append(edge_desc)

        opt = torch.optim.AdamW(trainable, lr=7e-3, weight_decay=2e-4)
        ep = epochs_per_task if X_tr.size(0) >= 200 else epochs_per_task * 2
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep)
        bs = min(256, max(16, X_tr.size(0)))

        for _ in range(ep):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0), bs):
                idx = perm[s : s + bs]
                opt.zero_grad()
                loss = F.cross_entropy(model(X_tr[idx]), y_tr[idx])
                if loss.requires_grad:
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable, 2.0)
                    opt.step()
            sched.step()

        model.finish_current_task(
            X_tr,
            num_prototypes=min(num_prototypes, max(4, X_tr.size(0) // 5)),
            lo_quantile=lo_quantile,
        )
        a_so_far, _, _ = eval_all(model, tasks, upto=t_idx + 1)
        for j, a in enumerate(a_so_far):
            acc_mat[t_idx, j] = a

    accs, flops, depths = eval_all(model, tasks)
    forgetting = float(np.mean([acc_mat[:-1, j].max() - acc_mat[-1, j] for j in range(len(tasks) - 1)]))
    return dict(
        final_accs=accs,
        avg_acc=float(np.mean(accs)),
        forgetting=forgetting,
        params=count_total_parameters(model),
        avg_flops=float(np.mean(flops)),
        flops_per_task=flops,
        avg_depth=float(np.mean(depths)),
        max_depth=model.root.max_depth(),
        tree_edges=tree_edges,
    )


def summarize(name: str, runs: list[dict], show_fewshot: bool = False) -> dict:
    avg_accs = np.array([r["avg_acc"] for r in runs])
    forgets = np.array([r["forgetting"] for r in runs])
    flops = np.array([r["avg_flops"] for r in runs])
    per_task = np.mean([r["final_accs"] for r in runs], axis=0)
    params = int(np.mean([r["params"] for r in runs]))
    max_d = int(runs[0]["max_depth"])
    avg_d = float(np.mean([r["avg_depth"] for r in runs]))

    extra = ""
    if show_fewshot:
        fs_mean = float(np.mean(per_task[1:]))
        t_str = " / ".join(f"{a:4.1f}" for a in per_task)
        extra = f" | FewShot(T1-3): {fs_mean:5.2f}% | [{t_str}]"
    else:
        t_str = " / ".join(f"{a:4.1f}" for a in per_task)
        extra = f" | MaxD:{max_d} AvgD:{avg_d:.1f} | [{t_str}]"

    print(
        f"  {name:<36} | Params:{params:6d} | AvgFLOPs:{flops.mean():7.0f} | "
        f"AvgAcc:{avg_accs.mean():5.2f} +- {avg_accs.std():4.2f}% | Forget:{forgets.mean():5.2f}%{extra}"
    )
    return dict(
        name=name,
        params=params,
        avg_flops=float(flops.mean()),
        avg_acc_mean=float(avg_accs.mean()),
        avg_acc_std=float(avg_accs.std()),
        forget_mean=float(forgets.mean()),
        per_task=per_task.tolist(),
        flops_per_task=np.mean([r["flops_per_task"] for r in runs], axis=0).tolist(),
        fewshot_mean=float(np.mean(per_task[1:])),
        max_depth=max_d,
        avg_depth=avg_d,
        runs=runs,
    )


def run_benchmark_3a(seeds: list[int]):
    print("\n" + "=" * 136)
    print("BENCHMARK 3A: Few-Shot Forward-Transfer Ablation (Real 64D Digits: T0=1,347 Full -> T1/T2/T3=60 Samples Each, NO Task ID)")
    print("=" * 136)
    tasks = make_benchmark_3a_fewshot(fewshot_per_class=6, seed=42)

    configs = [
        ("ResNetMLP + EWC (0% Replay)", lambda s: run_resnet(tasks, width=84, use_ewc=True, ewc_lam=1200.0, seed=s)),
        ("ResNetMLP + EWC + Replay (3%)", lambda s: run_resnet(tasks, width=84, use_ewc=True, ewc_lam=1200.0, replay_per_task=30, seed=s)),
        ("Independent Proto-Gated Ensemble", lambda s: run_independent_ensemble(tasks, hidden_dim=64, num_prototypes=12, seed=s)),
        ("Fractal Tree (ResLogit Only)", lambda s: run_fractal_tree(tasks, state_dim=26, node_hidden=30, max_children=2, use_parent_features=False, use_residual_logits=True, num_prototypes=12, seed=s)),
        ("Fractal Tree (Full: Res+ParentFeat)", lambda s: run_fractal_tree(tasks, state_dim=26, node_hidden=30, max_children=2, use_parent_features=True, use_residual_logits=True, num_prototypes=12, seed=s)),
    ]
    return [summarize(name, [fn(s) for s in seeds], show_fewshot=True) for name, fn in configs]


def run_benchmark_3b(seeds: list[int]):
    print("\n" + "=" * 136)
    print("BENCHMARK 3B: 8-Task Continual Scaling (Real 64D Digits, 8 Domains, NO Task ID) — Binary Tree O(log T) vs Linear Chain O(T)")
    print("=" * 136)
    tasks = make_benchmark_3b_8tasks(seed=42)

    configs = [
        ("ResNetMLP (Seq Fine-Tune)", lambda s: run_resnet(tasks, width=116, seed=s)),
        ("ResNetMLP + EWC (0% Replay)", lambda s: run_resnet(tasks, width=116, use_ewc=True, ewc_lam=1200.0, seed=s)),
        ("ResNetMLP + EWC + Replay (3%)", lambda s: run_resnet(tasks, width=116, use_ewc=True, ewc_lam=1200.0, replay_per_task=40, seed=s)),
        ("Independent Proto-Gated Ensemble", lambda s: run_independent_ensemble(tasks, hidden_dim=64, num_prototypes=14, seed=s)),
        ("Fractal WireNet — Linear Chain", lambda s: run_fractal_tree(tasks, state_dim=24, node_hidden=28, max_children=1, use_parent_features=True, use_residual_logits=True, num_prototypes=14, seed=s)),
        ("Fractal WireNet — Binary Tree", lambda s: run_fractal_tree(tasks, state_dim=24, node_hidden=28, max_children=2, use_parent_features=True, use_residual_logits=True, num_prototypes=14, seed=s)),
        ("ResNetMLP (Joint 8-Task Oracle)", lambda s: run_resnet(tasks, width=116, joint_oracle=True, seed=s)),
    ]
    results = [summarize(name, [fn(s) for s in seeds], show_fewshot=False) for name, fn in configs]

    # Print learned similarity-guided binary tree structure for seed 0
    tree_res = next(r for r in results if "Binary Tree" in r["name"])
    print(f"\n  [Seed 0 Binary Fractal Tree] Similarity-guided attachments: {tree_res['runs'][0]['tree_edges']}")
    return results


def plot_exp03(res_3a: list[dict], res_3b: list[dict], out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=160)

    # Top-Left: Benchmark 3A Few-Shot Forward Transfer (T1-T3 Few-Shot Mean vs Overall Avg)
    ax = axes[0, 0]
    names = [r["name"] for r in res_3a]
    y_pos = np.arange(len(names))
    w = 0.36
    ax.barh(y_pos - w / 2, [r["avg_acc_mean"] for r in res_3a], height=w, color="#1971c2", label="All 4 Tasks Avg (%)")
    ax.barh(y_pos + w / 2, [r["fewshot_mean"] for r in res_3a], height=w, color="#d9480f", label="Few-Shot Tasks T1–T3 (60 samples)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Test Accuracy (%)")
    ax.set_title("Benchmark 3A: Few-Shot Forward-Transfer Ablation", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")
    for idx, r in enumerate(res_3a):
        ax.text(r["fewshot_mean"] + 1.0, idx + w / 2, f"{r['fewshot_mean']:.1f}%", va="center", fontsize=7.8, color="#c92a2a", fontweight="bold")

    # Top-Right: Per-Task Breakdown for 3A
    ax = axes[0, 1]
    t_labels = ["Upright\n(Full)", "Noisy\n(60)", "Shift\n(60)", "Invert\n(60)"]
    x_idx = np.arange(4)
    styles = [("--s", "#495057"), (":^", "#1971c2"), ("--o", "#7950f2"), ("-D", "#f08c00"), ("-*", "#d9480f")]
    for r, (st, col) in zip(res_3a, styles):
        ax.plot(x_idx, r["per_task"], st, color=col, lw=2.0, markersize=6, label=r["name"])
    ax.set_xticks(x_idx)
    ax.set_xticklabels(t_labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("3A Per-Task Accuracy (Fractal Reuse vs. Independent Ensemble)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="lower left")

    # Bottom-Left: Benchmark 3B 8-Task Accuracy vs Avg Active FLOPs Pareto
    ax = axes[1, 0]
    cols_3b = ["#868e96", "#495057", "#1971c2", "#7950f2", "#f08c00", "#d9480f", "#2b8a3e"]
    for r, col in zip(res_3b, cols_3b):
        ax.errorbar(
            r["avg_flops"] / 1000.0,
            r["avg_acc_mean"],
            yerr=r["avg_acc_std"],
            fmt="o",
            color=col,
            markersize=8,
            capsize=3,
            label=f"{r['name']} ({r['avg_acc_mean']:.1f}%)",
        )
    ax.set_xlabel("Average Active FLOPs / Sample (Thousands)")
    ax.set_ylabel("8-Task Average Accuracy (%)")
    ax.set_title("Benchmark 3B: 8-Task Scaling (Active FLOPs vs. Accuracy)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3, loc="lower right")

    # Bottom-Right: Active FLOPs per Task (Linear Chain O(T) vs Binary Tree O(log T))
    ax = axes[1, 1]
    t8_labels = ["T0\nUp", "T1\nR90", "T2\nR180", "T3\nR270", "T4\nInv", "T5\nIR90", "T6\nFlip", "T7\nNoisy"]
    x8 = np.arange(8)
    chain_r = next(r for r in res_3b if "Linear Chain" in r["name"])
    tree_r = next(r for r in res_3b if "Binary Tree" in r["name"])
    ens_r = next(r for r in res_3b if "Independent" in r["name"])
    res_r = next(r for r in res_3b if "EWC + Replay" in r["name"])
    ax.plot(x8, np.array(chain_r["flops_per_task"]) / 1000.0, "-s", color="#f08c00", lw=2.2, label="Linear Chain O(T)")
    ax.plot(x8, np.array(tree_r["flops_per_task"]) / 1000.0, "-*", color="#d9480f", lw=2.5, markersize=8, label="Binary Fractal Tree O(log T)")
    ax.plot(x8, np.array(ens_r["flops_per_task"]) / 1000.0, "--o", color="#7950f2", lw=1.8, label="Independent Ensemble")
    ax.plot(x8, np.array(res_r["flops_per_task"]) / 1000.0, ":^", color="#1971c2", lw=1.8, label="ResNetMLP (Uniform)")
    ax.set_xticks(x8)
    ax.set_xticklabels(t8_labels, fontsize=8)
    ax.set_ylabel("Active FLOPs / Sample (Thousands)")
    ax.set_title("3B Compute Scaling Across 8 Sequential Tasks", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    out_path = out_dir / "exp03_transfer_and_tree.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved Experiment 03 plot -> {out_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]
    res_3a = run_benchmark_3a(seeds)
    res_3b = run_benchmark_3b(seeds)
    plot_exp03(res_3a, res_3b, out_dir)
    print(f"Completed Experiment 03 (3 seeds) in {time.perf_counter() - t0:.1f}s")
