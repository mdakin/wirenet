"""
Experiment 04: Task-Free Self-Growing ProtoTreeNet & 16-Domain Scaling (Real 64D Digits)
========================================================================================
Tests the decoupled architecture (`ProtoTreeNet`: Shared Frozen Backbone + Tiny LoRA Leaf Adapters
+ Balanced Binary Prototype Routing Tree + Task-Free Online Drift Detection) on real 64D
handwritten digits across 3 random seeds:

  Benchmark 4A — Task-Free 8-Domain Stream + Silent Revisit Test (ZERO Task Boundaries, ZERO Task IDs):
    Streams 8 sequential real digit domains continuously with NO task boundary labels, PLUS a
    silent mid-stream revisit to Domain 0 (Upright) after Domain 3 to verify zero forgetting
    and zero duplicate leaf creation:
      Stream: T0 -> T1 -> T2 -> T3 -> [Revisit T0!] -> T4 -> T5 -> T6 -> T7
    Compares:
      - ResNetMLP (Online Stream, 0% Replay)                  [Task-Free]
      - ResNetMLP + Task-Free Reservoir Replay (3%)           [Task-Free]
      - ProtoTreeNet (Task-Free, Binary Tree beam=1, r=6)     [Task-Free, 0% Replay]
      - ProtoTreeNet (Task-Free, Binary Tree beam=2, r=6)     [Task-Free, 0% Replay]
      - Independent Full-MLP Ensemble + Flat Scan             [Oracle Task Boundaries Reference]

  Benchmark 4B — 16-Domain Scaling (All 16 Dihedral x Contrast Symmetries of Real 64D Digits):
    Streams all 16 mathematically distinct domains (8 D4 symmetries x {Normal, Inverted})
    completely task-free and compares Total Parameters, Routing FLOPs (O(log T) vs O(T)),
    Average Accuracy, and Forgetting against Independent Full-MLP Ensemble + Flat Scan.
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
    IndependentPrototypeEnsemble,
    ProtoTreeNet,
    ResNetMLP,
    count_total_parameters,
)


# =====================================================================
# Real 64D Digits: 16 Distinct Dihedral (D4) x Contrast Domains
# =====================================================================
def make_16_dihedral_digit_domains(seed: int = 42):
    """
    Creates 16 distinct domains of real 8x8 handwritten digits (sklearn load_digits):
      8 Dihedral group D4 symmetries (4 rotations + 4 horizontal-flipped rotations)
      x 2 contrast polarities (Normal, Inverted 1 - x).
    """
    digits = load_digits()
    imgs = digits.images.astype(np.float32) / 16.0  # (1797, 8, 8)
    labels = digits.target.astype(np.int64)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(imgs))
    split = int(0.75 * len(imgs))
    tr_im, tr_y = imgs[perm[:split]], labels[perm[:split]]
    te_im, te_y = imgs[perm[split:]], labels[perm[split:]]

    def tf(arr, fn):
        return np.stack([fn(im) for im in arr])

    def pack(a, b):
        return (
            torch.tensor((a.reshape(-1, 64) - 0.5) * 2.0, dtype=torch.float32),
            torch.tensor(tr_y, dtype=torch.long),
            torch.tensor((b.reshape(-1, 64) - 0.5) * 2.0, dtype=torch.float32),
            torch.tensor(te_y, dtype=torch.long),
        )

    d4_ops = [
        ("R0", lambda im: im),
        ("R90", lambda im: np.rot90(im, 1)),
        ("R180", lambda im: np.rot90(im, 2)),
        ("R270", lambda im: np.rot90(im, 3)),
        ("FH", lambda im: np.fliplr(im)),
        ("FH-R90", lambda im: np.rot90(np.fliplr(im), 1)),
        ("FH-R180", lambda im: np.rot90(np.fliplr(im), 2)),
        ("FH-R270", lambda im: np.rot90(np.fliplr(im), 3)),
    ]

    domains = []
    # Interleave Normal & Inverted slightly so adjacent stream tasks have rich contrast/rotation variety
    for k in range(4):
        name, fn = d4_ops[k]
        domains.append((f"N-{name}", *pack(tf(tr_im, fn), tf(te_im, fn))))
    for k in range(4):
        name, fn = d4_ops[k]
        domains.append((f"I-{name}", *pack(1.0 - tf(tr_im, fn), 1.0 - tf(te_im, fn))))
    for k in range(4, 8):
        name, fn = d4_ops[k]
        domains.append((f"N-{name}", *pack(tf(tr_im, fn), tf(te_im, fn))))
    for k in range(4, 8):
        name, fn = d4_ops[k]
        domains.append((f"I-{name}", *pack(1.0 - tf(tr_im, fn), 1.0 - tf(te_im, fn))))
    return domains


def build_task_free_stream(
    domains: list[tuple],
    epochs_per_segment: int = 5,
    batch_size: int = 64,
    revisit_after_idx: int | None = None,
    revisit_epochs: int = 2,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """
    Concatenates domains into ONE continuous stream of `(bx, by)` batches with ZERO task IDs
    or boundary metadata. Optionally inserts a silent revisit to Domain 0 mid-stream!
    """
    gen = torch.Generator().manual_seed(seed)
    stream: list[tuple[torch.Tensor, torch.Tensor]] = []

    def append_domain(X_tr: torch.Tensor, y_tr: torch.Tensor, n_ep: int):
        N = X_tr.size(0)
        for _ in range(n_ep):
            perm = torch.randperm(N, generator=gen)
            for s in range(0, N - batch_size + 1, batch_size):
                idx = perm[s : s + batch_size]
                stream.append((X_tr[idx], y_tr[idx]))

    for idx, (_, X_tr, y_tr, _, _) in enumerate(domains):
        append_domain(X_tr, y_tr, epochs_per_segment)
        if revisit_after_idx is not None and idx == revisit_after_idx:
            # Silent mid-stream revisit to Domain 0!
            append_domain(domains[0][1], domains[0][2], revisit_epochs)

    return stream


# =====================================================================
# Task-Free Reservoir Replay Baseline (True Task-Free Online Learning)
# =====================================================================
class TaskFreeReservoir:
    """Algorithm R reservoir sampling over a continuous unlabeled-boundary stream."""

    def __init__(self, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.x_buf: torch.Tensor | None = None
        self.y_buf: torch.Tensor | None = None
        self.count: int = 0
        self.seen: int = 0

    def observe(self, bx: torch.Tensor, by: torch.Tensor):
        B = bx.size(0)
        if self.x_buf is None:
            self.x_buf = torch.empty((self.capacity, bx.size(1)), dtype=bx.dtype)
            self.y_buf = torch.empty((self.capacity,), dtype=by.dtype)
        for i in range(B):
            self.seen += 1
            if self.count < self.capacity:
                self.x_buf[self.count] = bx[i]
                self.y_buf[self.count] = by[i]
                self.count += 1
            else:
                j = int(self.rng.integers(0, self.seen))
                if j < self.capacity:
                    self.x_buf[j] = bx[i]
                    self.y_buf[j] = by[i]

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.x_buf is None or self.y_buf is None or self.count == 0:
            return None
        k = min(batch_size, self.count)
        idx = torch.randint(0, self.count, (k,))
        return self.x_buf[idx], self.y_buf[idx]


# =====================================================================
# Evaluation & Runners
# =====================================================================
@torch.no_grad()
def eval_domains(model: nn.Module, domains: list[tuple], beam_width: int | None = None):
    model.eval()
    accs, r_flops, n_flops, tot_flops = [], [], [], []
    for _, _, _, X_te, y_te in domains:
        if isinstance(model, ProtoTreeNet):
            logits, stats = model(X_te, return_stats=True, beam_width=beam_width)
            r_flops.append(stats.routing_flops)
            n_flops.append(stats.neural_flops)
            tot_flops.append(stats.total_flops)
        elif isinstance(model, IndependentPrototypeEnsemble):
            logits, tf = model(X_te, return_flops=True)
            ef = model._expert_flops()
            r_flops.append(tf - ef)
            n_flops.append(ef)
            tot_flops.append(tf)
        else:
            logits = model(X_te)
            fl = model.flops_per_sample()  # type: ignore[operator]
            r_flops.append(0.0)
            n_flops.append(fl)
            tot_flops.append(fl)
        accs.append((logits.argmax(dim=-1) == y_te).float().mean().item() * 100.0)
    return accs, float(np.mean(r_flops)), float(np.mean(n_flops)), float(np.mean(tot_flops))


def run_resnet_stream(
    domains: list[tuple],
    stream: list[tuple[torch.Tensor, torch.Tensor]],
    width: int = 116,
    reservoir_capacity: int = 0,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResNetMLP(64, 10, width=width, num_blocks=2)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    res = TaskFreeReservoir(reservoir_capacity, seed=seed) if reservoir_capacity > 0 else None

    for bx, by in stream:
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(bx), by)
        if res is not None:
            samp = res.sample(64)
            if samp is not None:
                loss = loss + F.cross_entropy(model(samp[0]), samp[1])
            res.observe(bx, by)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    accs, rf, nf, tf = eval_domains(model, domains)
    return dict(
        avg_acc=float(np.mean(accs)),
        per_domain=accs,
        params=count_total_parameters(model),
        routing_flops=rf,
        neural_flops=nf,
        total_flops=tf,
        leaves=1,
        height=0,
        revisits=0,
    )


def run_prototree_stream(
    domains: list[tuple],
    stream: list[tuple[torch.Tensor, torch.Tensor]],
    width: int = 96,
    lora_rank: int = 6,
    num_prototypes: int = 10,
    summary_k: int = 3,
    beam_width: int = 2,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ProtoTreeNet(
        in_dim=64,
        out_dim=10,
        width=width,
        lora_rank=lora_rank,
        num_prototypes=num_prototypes,
        lo_quantile=0.88,
        summary_k=summary_k,
        beam_width=beam_width,
        lr=7e-3,
        backbone_warmup_batches=35,
        min_leaf_batches=30,
        drift_loss_ratio=2.0,
        drift_loss_abs=0.65,
        drift_patience=3,
        revisit_loss_thresh=1.0,
        revisit_novelty_thresh=0.45,
        max_leaves=len(domains) + 8,
    )

    for bx, by in stream:
        model.observe_batch(bx, by)
    model.freeze_active_leaf()

    accs, rf, nf, tf = eval_domains(model, domains, beam_width=beam_width)
    return dict(
        avg_acc=float(np.mean(accs)),
        per_domain=accs,
        params=count_total_parameters(model),
        routing_flops=rf,
        neural_flops=nf,
        total_flops=tf,
        leaves=len(model.leaves),
        height=model.router.height,
        revisits=model.revisit_batches,
        model=model,
    )


def run_oracle_independent_ensemble(
    domains: list[tuple],
    hidden_dim: int = 64,
    num_prototypes: int = 10,
    epochs_per_domain: int = 5,
    batch_size: int = 64,
    seed: int = 0,
) -> dict:
    """Upper-bound reference: Independent full MLPs with ORACLE task boundaries & O(T) flat scan."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = IndependentPrototypeEnsemble(64, 10, hidden_dim=hidden_dim)
    for _, X_tr, y_tr, _, _ in domains:
        params = model.spawn_expert()
        opt = torch.optim.AdamW(params, lr=6e-3, weight_decay=2e-4)
        for _ in range(epochs_per_domain):
            model.train()
            perm = torch.randperm(X_tr.size(0))
            for s in range(0, X_tr.size(0) - batch_size + 1, batch_size):
                idx = perm[s : s + batch_size]
                opt.zero_grad()
                F.cross_entropy(model(X_tr[idx]), y_tr[idx]).backward()
                opt.step()
        model.finish_current_expert(X_tr, num_prototypes=num_prototypes)

    accs, rf, nf, tf = eval_domains(model, domains)
    return dict(
        avg_acc=float(np.mean(accs)),
        per_domain=accs,
        params=count_total_parameters(model),
        routing_flops=rf,
        neural_flops=nf,
        total_flops=tf,
        leaves=len(domains),
        height=0,
        revisits=0,
    )


def summarize(name: str, runs: list[dict], boundary_tag: str) -> dict:
    accs = np.array([r["avg_acc"] for r in runs])
    params = int(np.mean([r["params"] for r in runs]))
    rf = float(np.mean([r["routing_flops"] for r in runs]))
    nf = float(np.mean([r["neural_flops"] for r in runs]))
    tf = float(np.mean([r["total_flops"] for r in runs]))
    leaves = float(np.mean([r["leaves"] for r in runs]))
    height = int(round(np.mean([r["height"] for r in runs])))
    revisits = float(np.mean([r["revisits"] for r in runs]))
    per_d = np.mean([r["per_domain"] for r in runs], axis=0)

    print(
        f"  {name:<38} | {boundary_tag:<9} | Params:{params:6d} | "
        f"RouteFLOP:{rf:6.0f} TotFLOP:{tf:7.0f} | "
        f"AvgAcc:{accs.mean():5.2f} +- {accs.std():4.2f}% | "
        f"Leaves:{leaves:4.1f} (H={height}) Rev:{revisits:4.0f}"
    )
    return dict(
        name=name,
        boundary_tag=boundary_tag,
        params=params,
        routing_flops=rf,
        neural_flops=nf,
        total_flops=tf,
        avg_acc_mean=float(accs.mean()),
        avg_acc_std=float(accs.std()),
        leaves=leaves,
        height=height,
        revisits=revisits,
        per_domain=per_d.tolist(),
    )


def run_benchmark_4a(all_domains: list[tuple], seeds: list[int]):
    print("\n" + "=" * 136)
    print("BENCHMARK 4A: Task-Free 8-Domain Real Digits Stream + Silent Mid-Stream Revisit to Domain 0 (NO Task Boundaries, NO Task IDs)")
    print("=" * 136)
    domains = all_domains[:8]

    def run_for_seeds(fn):
        out = []
        for s in seeds:
            stream = build_task_free_stream(
                domains, epochs_per_segment=6, batch_size=64, revisit_after_idx=3, revisit_epochs=2, seed=s
            )
            out.append(fn(stream, s))
        return out

    res = [
        summarize(
            "ResNetMLP (Online, 0% Replay)",
            run_for_seeds(lambda st, s: run_resnet_stream(domains, st, width=108, reservoir_capacity=0, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ResNetMLP + Reservoir Replay (3%)",
            run_for_seeds(lambda st, s: run_resnet_stream(domains, st, width=108, reservoir_capacity=320, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ProtoTreeNet (LoRA r=6, Tree beam=1)",
            run_for_seeds(lambda st, s: run_prototree_stream(domains, st, width=96, lora_rank=6, num_prototypes=10, summary_k=2, beam_width=1, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ProtoTreeNet (LoRA r=6, Tree beam=2)",
            run_for_seeds(lambda st, s: run_prototree_stream(domains, st, width=96, lora_rank=6, num_prototypes=10, summary_k=2, beam_width=2, seed=s)),
            "Task-Free",
        ),
        summarize(
            "Independent Full-MLPs + Flat Scan",
            [run_oracle_independent_ensemble(domains, hidden_dim=64, num_prototypes=10, epochs_per_domain=6, seed=s) for s in seeds],
            "OracleBnd",
        ),
    ]
    return res


def run_benchmark_4b(all_domains: list[tuple], seeds: list[int]):
    print("\n" + "=" * 136)
    print("BENCHMARK 4B: 16-Domain Scaling (All 16 Dihedral x Contrast Digit Domains) — Params & O(log T) vs O(T) Routing")
    print("=" * 136)

    def run_for_seeds(fn):
        out = []
        for s in seeds:
            stream = build_task_free_stream(
                all_domains, epochs_per_segment=6, batch_size=64, revisit_after_idx=None, seed=s
            )
            out.append(fn(stream, s))
        return out

    res = [
        summarize(
            "ResNetMLP (Online, 0% Replay)",
            run_for_seeds(lambda st, s: run_resnet_stream(all_domains, st, width=128, reservoir_capacity=0, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ResNetMLP + Reservoir Replay (3%)",
            run_for_seeds(lambda st, s: run_resnet_stream(all_domains, st, width=128, reservoir_capacity=640, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ProtoTreeNet (LoRA r=6, Tree beam=1)",
            run_for_seeds(lambda st, s: run_prototree_stream(all_domains, st, width=96, lora_rank=6, num_prototypes=10, summary_k=2, beam_width=1, seed=s)),
            "Task-Free",
        ),
        summarize(
            "ProtoTreeNet (LoRA r=6, Tree beam=2)",
            run_for_seeds(lambda st, s: run_prototree_stream(all_domains, st, width=96, lora_rank=6, num_prototypes=10, summary_k=2, beam_width=2, seed=s)),
            "Task-Free",
        ),
        summarize(
            "Independent Full-MLPs + Flat Scan",
            [run_oracle_independent_ensemble(all_domains, hidden_dim=64, num_prototypes=10, epochs_per_domain=6, seed=s) for s in seeds],
            "OracleBnd",
        ),
    ]
    return res


def plot_exp04(res_4a: list[dict], res_4b: list[dict], out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), dpi=160)

    # Panel 1: 8-Domain & 16-Domain Accuracy Comparison
    ax = axes[0]
    labels = [r["name"].replace("ProtoTreeNet ", "ProtoTree\n").replace("Independent Full-MLPs + Flat Scan", "Indep. MLPs\n(Oracle Bnd)") for r in res_4a]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, [r["avg_acc_mean"] for r in res_4a], yerr=[r["avg_acc_std"] for r in res_4a],
           width=w, color="#1971c2", capsize=3, label="4A: 8 Domains (+ Revisit)")
    ax.bar(x + w / 2, [r["avg_acc_mean"] for r in res_4b], yerr=[r["avg_acc_std"] for r in res_4b],
           width=w, color="#d9480f", capsize=3, label="4B: 16 Domains")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=15, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Final Avg Test Accuracy (%)")
    ax.set_title("Task-Free Accuracy (NO Boundaries, NO Task IDs)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for i in range(len(labels)):
        ax.text(i - w / 2, res_4a[i]["avg_acc_mean"] + 2.0, f"{res_4a[i]['avg_acc_mean']:.1f}", ha="center", fontsize=7.2, color="#1864ab")
        ax.text(i + w / 2, res_4b[i]["avg_acc_mean"] + 2.0, f"{res_4b[i]['avg_acc_mean']:.1f}", ha="center", fontsize=7.2, color="#c92a2a")

    # Panel 2: Parameter Scaling (8 vs 16 Domains — LoRA Leaves vs Independent Full MLPs)
    ax = axes[1]
    pt_b1_8, pt_b1_16 = res_4a[2]["params"] / 1000, res_4b[2]["params"] / 1000
    ind_8, ind_16 = res_4a[4]["params"] / 1000, res_4b[4]["params"] / 1000
    ax.plot([8, 16], [ind_8, ind_16], "-s", color="#7950f2", lw=2.4, markersize=8, label="Independent Full MLPs (O(T) full)")
    ax.plot([8, 16], [pt_b1_8, pt_b1_16], "-*", color="#d9480f", lw=2.6, markersize=10, label="ProtoTreeNet (Frozen Backbone + LoRA r=6)")
    ax.set_xticks([8, 16])
    ax.set_xlabel("Number of Sequential Domains (T)")
    ax.set_ylabel("Total Parameters (Thousands)")
    ax.set_title("Parameter Scaling: Shared Backbone + LoRA vs Full MLPs", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2)
    ax.annotate(f"{ind_16/pt_b1_16:.2f}x smaller!", xy=(16, pt_b1_16), xytext=(12.2, pt_b1_16 - 18),
                fontsize=8.8, fontweight="bold", color="#d9480f",
                arrowprops=dict(arrowstyle="->", color="#d9480f", lw=1.6))

    # Panel 3: Routing FLOPs Scaling (O(log T) Binary Tree vs O(T) Flat Scan)
    ax = axes[2]
    r_ind_8, r_ind_16 = res_4a[4]["routing_flops"] / 1000, res_4b[4]["routing_flops"] / 1000
    r_b1_8, r_b1_16 = res_4a[2]["routing_flops"] / 1000, res_4b[2]["routing_flops"] / 1000
    r_b2_8, r_b2_16 = res_4a[3]["routing_flops"] / 1000, res_4b[3]["routing_flops"] / 1000
    ax.plot([8, 16], [r_ind_8, r_ind_16], "-s", color="#7950f2", lw=2.4, markersize=8, label="Flat Scan O(T)")
    ax.plot([8, 16], [r_b2_8, r_b2_16], "-D", color="#f08c00", lw=2.2, markersize=7, label="Binary ProtoTree (beam=2) O(log T)")
    ax.plot([8, 16], [r_b1_8, r_b1_16], "-*", color="#2b8a3e", lw=2.6, markersize=10, label="Binary ProtoTree (beam=1) O(log T)")
    ax.set_xticks([8, 16])
    ax.set_xlabel("Number of Sequential Domains (T)")
    ax.set_ylabel("Routing FLOPs / Sample (Thousands)")
    ax.set_title("Routing Compute: O(log T) Tree vs O(T) Flat Scan", fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0)
    ax.annotate(f"{r_ind_16/r_b1_16:.1f}x faster routing!", xy=(16, r_b1_16), xytext=(11.2, r_b1_16 + 7),
                fontsize=8.6, fontweight="bold", color="#2b8a3e",
                arrowprops=dict(arrowstyle="->", color="#2b8a3e", lw=1.6))

    plt.tight_layout()
    out_path = out_dir / "exp04_task_free_prototree.png"
    plt.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"\nSaved Experiment 04 plot -> {out_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]
    all_domains = make_16_dihedral_digit_domains(seed=42)
    res_4a = run_benchmark_4a(all_domains, seeds)
    res_4b = run_benchmark_4b(all_domains, seeds)
    plot_exp04(res_4a, res_4b, out_dir)
    print(f"Completed Experiment 04 (3 seeds) in {time.perf_counter() - t0:.1f}s")
