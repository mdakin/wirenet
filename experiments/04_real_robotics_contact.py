"""
Experiment 04 (Phase 2): Real Hardware ContactNets Cube-Tossing & MuJoCo Hopper-v5 MPPI Control
===============================================================================================
Validates Manifold-Localized Neural AMR (`NeuralAMRNet`) on real physical hardware motion-capture
measurements (with genuine sensor differentiation noise) and closed-loop MuJoCo locomotion control:

  Benchmark 4A — Real Hardware ContactNets 3D Cube-Tossing Dataset (Pfrommer et al., CoRL 2020):
    570 physical tosses of a 10.48 cm rigid cube onto a hard floor recorded via 148 Hz Vicon motion
    capture at UPenn DAIR Lab (`59,383` real hardware transitions: `94.0%` noisy smooth ballistic
    flight/rest bulk + `6.0%` violent 3D corner/edge/face impacts).
    Maps SE(3)-augmented 16D state `[z, R(q)_9, v_3, omega_3] -> 6D [Delta v_3, Delta omega_3]` under
    a 24%-budget pool-based active mocap frame selection protocol (`9,000` frames = `5,000` uniform +
    `4,000` active out of `~37,500` unlabelled training frames, 0 impact labels!), evaluated on `120`
    unseen physical test tosses:
      - Unsupervised Hardware Impact Enrichment %
      - 1-Step Impact MSE (`||Delta v|| > 3.0`) & Noisy Smooth Flight/Rest MSE
      - 45-Step (0.30s) Closed-Loop 3D Hardware Rollout Position Error (cm) & Rotation Error (deg)

  Benchmark 4B — MuJoCo `Hopper-v5` World-Model Learning + Closed-Loop MPPI Control (`14D -> 11D`):
    Learns `Hopper-v5` hybrid aerial/stance dynamics under a strict `10,000`-transition simulator
    budget (`6,000` uniform + `4,000` active, 0 contact labels!), then plugs each learned world model
    directly into a closed-loop Model-Predictive Path Integral (MPPI) planner (`B = 256` candidate
    rollouts x `H = 16` horizon steps = `4,096` forward calls per control tick) inside the true
    MuJoCo physics engine—measuring Foot-Contact MSE, True Episodic Return, and Real MPPI Hz!
"""

from __future__ import annotations

import argparse
import glob
import importlib
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.set_flush_denormal(True)

from wirenet import (  # noqa: E402
    DeepEnsembleResNet,
    FlatMoE,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    ResNetMLP,
    count_parameters,
    update_amr_cosine_lr,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
_exp02 = importlib.import_module("02_physical_stiffness")
compute_mis_balance_weights = _exp02.compute_mis_balance_weights

BLOCK_HALF_WIDTH_CM = 5.24  # 0.0524 m per ContactNets README
CONTACTNETS_DT = 0.006756756756756757  # 148 Hz Vicon capture


# =====================================================================
# Benchmark 4A Utilities: ContactNets Real Hardware 3D Cube-Tossing
# =====================================================================
def _ensure_contactnets_cache() -> Path:
    cache_dir = Path.home() / ".cache" / "contact-nets"
    toss_dir = cache_dir / "data" / "tosses_processed"
    if not toss_dir.exists():
        cache_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth=1", "https://github.com/DAIRLab/contact-nets.git", str(cache_dir)],
            check=True,
        )
    return toss_dir


def _quat_to_rotmat_flat(q: torch.Tensor) -> torch.Tensor:
    """Converts `(..., 4)` unit quaternions `[w, x, y, z]` to `(..., 9)` flattened rotation matrices."""
    q_norm = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q_norm[..., 0], q_norm[..., 1], q_norm[..., 2], q_norm[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        [
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy),
        ],
        dim=-1,
    )


def _encode_block3d_16d(state_13d: torch.Tensor) -> torch.Tensor:
    """
    SE(3)-respecting translation-invariant 16D state representation (matching ContactNets DeepStateAugment3D
    without horizontal table coordinates x, y): `[z (1), R(q) (9), v (3), omega_body (3)]`.
    """
    z = state_13d[..., 2:3]
    rot9 = _quat_to_rotmat_flat(state_13d[..., 3:7])
    vels = state_13d[..., 7:13]
    return torch.cat([z, rot9, vels], dim=-1)


def _integrate_block3d_step(state_13d: torch.Tensor, delta_v6: torch.Tensor, dt: float = CONTACTNETS_DT) -> torch.Tensor:
    """Exact ContactNets semi-implicit Euler 3D rigid-body step (`pos` + body-frame `quat` update)."""
    pos = state_13d[..., 0:3]
    q = state_13d[..., 3:7]
    vel = state_13d[..., 7:10] + delta_v6[..., 0:3]
    om = state_13d[..., 10:13] + delta_v6[..., 3:6]

    pos_next = pos + dt * vel
    w1, x1, y1, z1 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ox, oy, oz = om[..., 0], om[..., 1], om[..., 2]
    dq = torch.stack(
        [
            -x1 * ox - y1 * oy - z1 * oz,
            w1 * ox + y1 * oz - z1 * oy,
            w1 * oy - x1 * oz + z1 * ox,
            w1 * oz + x1 * oy - y1 * ox,
        ],
        dim=-1,
    )
    q_next = q + (0.5 * dt) * dq
    q_next = q_next / q_next.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.cat([pos_next, q_next, vel, om], dim=-1)


def _geodesic_quat_angle_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Geodesic SO(3) angle in degrees between unit quaternions `q1` and `q2` (`q ~ -q` invariant)."""
    q1n = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    q2n = q2 / q2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    dot = (q1n * q2n).sum(dim=-1).abs().clamp(0.0, 1.0 - 1e-7)
    return 2.0 * torch.acos(dot) * (180.0 / math.pi)


def load_contactnets_hardware_dataset(
    n_train_tosses: int = 360,
    n_val_tosses: int = 90,
    rollout_horizon: int = 45,
    seed: int = 42,
) -> dict[str, Any]:
    toss_dir = _ensure_contactnets_cache()
    files = sorted(
        glob.glob(str(toss_dir / "*.pt")),
        key=lambda p: int(Path(p).stem),
    )
    trajs = [torch.load(f, weights_only=True).squeeze(0)[:, :13].float() for f in files]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(trajs)).tolist()
    tr_trajs = [trajs[i] for i in perm[:n_train_tosses]]
    te_trajs = [trajs[i] for i in perm[n_train_tosses + n_val_tosses :]]

    def flatten_transitions(t_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s_list, dv_list = [], []
        for tr in t_list:
            s_list.append(tr[:-1])
            dv_list.append(tr[1:, 7:13] - tr[:-1, 7:13])
        S = torch.cat(s_list, dim=0)
        DV = torch.cat(dv_list, dim=0)
        X = _encode_block3d_16d(S)
        impact_m = DV.norm(dim=-1) > 3.0
        return X, DV, impact_m

    X_pool_raw, dv_pool, impact_pool = flatten_transitions(tr_trajs)
    X_te_raw, dv_te, impact_te = flatten_transitions(te_trajs)

    # Shuffle training pool once deterministically so [:5000] is an unbiased uniform sample across all 360 train tosses
    gen = torch.Generator().manual_seed(seed)
    p_idx = torch.randperm(X_pool_raw.size(0), generator=gen)
    X_pool_raw = X_pool_raw[p_idx]
    dv_pool = dv_pool[p_idx]
    impact_pool = impact_pool[p_idx]

    # Standardize 16D inputs strictly from Phase-1 uniform slice ([:5000]) so zero future pool info leaks
    x_mean = X_pool_raw[:5000].mean(dim=0, keepdim=True)
    x_std = X_pool_raw[:5000].std(dim=0, keepdim=True).clamp_min(1e-3)
    X_pool = (X_pool_raw - x_mean) / x_std
    X_te = (X_te_raw - x_mean) / x_std

    y_mean_5k = dv_pool[:5000].mean(dim=0, keepdim=True)
    y_std_5k = dv_pool[:5000].std(dim=0, keepdim=True).clamp_min(1e-3)

    # Extract 45-step (0.30s) closed-loop drop-and-bounce test windows starting in pre-impact flight
    roll_windows = []
    for tr in te_trajs:
        if tr.size(0) >= rollout_horizon + 1:
            roll_windows.append(tr[: rollout_horizon + 1])
    roll_true = torch.stack(roll_windows, dim=0)  # (N_ep, H+1, 13)

    return {
        "X_pool": X_pool,
        "dv_pool": dv_pool,
        "impact_pool": impact_pool,
        "X_te": X_te,
        "dv_te": dv_te,
        "impact_te": impact_te,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean_5k": y_mean_5k,
        "y_std_5k": y_std_5k,
        "roll_true": roll_true,
    }


def _train_pool_method_4a(
    mode: str,
    builder,
    data: dict[str, Any],
    n_budget: int = 9000,
    n_phase1: int = 5000,
    epochs: int = 85,
    batch_size: int = 512,
    lr: float = 7.5e-3,
    pre_buf: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    seed: int = 0,
) -> tuple[nn.Module, float, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_pool: torch.Tensor = data["X_pool"]
    dv_pool: torch.Tensor = data["dv_pool"]
    impact_pool: torch.Tensor = data["impact_pool"]

    is_full_oracle = mode == "dense_full_pool"
    is_active = mode in ("amr_active", "ensemble_active", "dense_prebuf")

    if is_full_oracle:
        fit_mean = dv_pool.mean(dim=0, keepdim=True)
        fit_std = dv_pool.std(dim=0, keepdim=True).clamp_min(1e-3)
        X_curr = X_pool
        y_curr = (dv_pool - fit_mean) / fit_std
    elif is_active:
        fit_mean = data["y_mean_5k"]
        fit_std = data["y_std_5k"]
        X_curr = X_pool[:n_phase1]
        y_curr = (dv_pool[:n_phase1] - fit_mean) / fit_std
    else:
        fit_mean = dv_pool[:n_budget].mean(dim=0, keepdim=True)
        fit_std = dv_pool[:n_budget].std(dim=0, keepdim=True).clamp_min(1e-3)
        X_curr = X_pool[:n_budget]
        y_curr = (dv_pool[:n_budget] - fit_mean) / fit_std

    w_curr: torch.Tensor | None = None
    model = builder()
    if mode == "ensemble_active":
        assert isinstance(model, DeepEnsembleResNet)
        opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=8e-4) for m in model.members]
    else:
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=8e-4)]
    for opt in opts:
        for g in opt.param_groups:
            g["initial_lr"] = lr
            g["birth_epoch"] = 1

    min_split = 20
    query_ep = min_split + 14
    queried = not is_active
    hit_rate = float(impact_pool[:n_budget].float().mean().item()) if not is_active else 0.0
    collected_buf = (X_curr, y_curr, torch.ones(X_curr.size(0)))

    # Unlabelled remaining mocap pool `X_pool[n_phase1:]` (~32,500 real hardware frames!)
    X_rem_pool = X_pool[n_phase1:]
    dv_rem_pool = dv_pool[n_phase1:]
    imp_rem_pool = impact_pool[n_phase1:]
    n_need = n_budget - n_phase1

    for ep in range(1, epochs + 1):
        if mode in ("amr_static", "amr_active"):
            assert isinstance(model, NeuralAMRNet)
            model.maybe_subdivide(ep, opts[0], lr=lr, min_epochs_before_split=min_split)

        if not queried and ep >= query_ep:
            if mode == "amr_active":
                assert isinstance(model, NeuralAMRNet)
                if model.num_refinement_levels >= 1:
                    model.eval()
                    with torch.no_grad():
                        d_cand = model.inspect_gates(X_rem_pool)["active_depth"]
                        d_unif = model.inspect_gates(X_curr)["active_depth"]
                        assert isinstance(d_cand, torch.Tensor) and isinstance(d_unif, torch.Tensor)
                        open_c = d_cand >= 1
                        unif_om = d_unif >= 1
                        p_base = float(open_c.float().mean().item())
                        open_idx = torch.where(open_c)[0]
                        if open_idx.numel() >= n_need:
                            # Permute open_idx deterministically so we sample uniformly across the active level-set
                            q_gen = torch.Generator().manual_seed(seed * 777 + 13)
                            perm_o = open_idx[torch.randperm(open_idx.numel(), generator=q_gen)[:n_need]]
                            sel = perm_o
                            n_open_act = n_need
                            act_om = torch.ones(n_need, dtype=torch.bool)
                        else:
                            n_open_act = int(open_idx.numel())
                            n_sh = n_need - n_open_act
                            c_idx = torch.where(~open_c)[0][:n_sh]
                            sel = torch.cat([open_idx, c_idx], dim=0)
                            act_om = torch.cat(
                                [torch.ones(n_open_act, dtype=torch.bool), torch.zeros(c_idx.numel(), dtype=torch.bool)],
                                dim=0,
                            )
                        X_act = X_rem_pool[sel]
                        y_act = (dv_rem_pool[sel] - fit_mean) / fit_std
                        w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_open_act)
                        hit_rate = float(imp_rem_pool[sel].float().mean().item())
                        X_curr = torch.cat([X_curr, X_act], dim=0)
                        y_curr = torch.cat([y_curr, y_act], dim=0)
                        collected_buf = (X_curr.detach().clone(), y_curr.detach().clone(), w_curr.detach().clone())
                        queried = True
            elif mode == "ensemble_active":
                assert isinstance(model, DeepEnsembleResNet)
                model.eval()
                with torch.no_grad():
                    _, c_var = model.predict_with_uncertainty(X_rem_pool)
                    _, u_var = model.predict_with_uncertainty(X_curr)
                    top_v, sel = torch.topk(c_var, k=n_need, largest=True)
                    tau_v = float(top_v[-1].item())
                    p_base = float((c_var >= tau_v).float().mean().item())
                    w_curr = compute_mis_balance_weights(u_var >= tau_v, torch.ones(n_need, dtype=torch.bool), p_base, n_need)
                    hit_rate = float(imp_rem_pool[sel].float().mean().item())
                    X_act = X_rem_pool[sel]
                    y_act = (dv_rem_pool[sel] - fit_mean) / fit_std
                    X_curr = torch.cat([X_curr, X_act], dim=0)
                    y_curr = torch.cat([y_curr, y_act], dim=0)
                    collected_buf = (X_curr.detach().clone(), y_curr.detach().clone(), w_curr.detach().clone())
                    queried = True
            elif mode == "dense_prebuf":
                assert pre_buf is not None
                X_curr, y_curr, w_curr = pre_buf
                queried = True

            if queried:
                for opt in opts:
                    for g in opt.param_groups:
                        g["birth_epoch"] = ep

        for opt in opts:
            update_amr_cosine_lr(opt, ep, epochs)

        model.train()
        n_c = X_curr.size(0)
        if mode == "ensemble_active":
            assert isinstance(model, DeepEnsembleResNet)
            for member, opt in zip(model.members, opts):
                perm = torch.randperm(n_c)
                for st in range(0, n_c, batch_size):
                    idx = perm[st : st + batch_size]
                    bx, by = X_curr[idx], y_curr[idx]
                    bw = w_curr[idx] if w_curr is not None else None
                    opt.zero_grad()
                    err = ((member(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                    opt.step()
        else:
            perm = torch.randperm(n_c)
            opt = opts[0]
            for st in range(0, n_c, batch_size):
                idx = perm[st : st + batch_size]
                bx, by = X_curr[idx], y_curr[idx]
                bw = w_curr[idx] if w_curr is not None else None
                opt.zero_grad()
                if mode in ("amr_static", "amr_active"):
                    assert isinstance(model, NeuralAMRNet)
                    loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                    loss.backward()
                    model.update_conflict_stats()
                    model.clip_gradients(2.0)
                elif mode == "moe":
                    pred, lb = model(bx)
                    err = ((pred - by) ** 2).mean(dim=-1)
                    mse_t = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss = mse_t + 1e-2 * lb
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                else:
                    err = ((model(bx) - by) ** 2).mean(dim=-1)
                    loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()

        if mode in ("amr_static", "amr_active"):
            assert isinstance(model, NeuralAMRNet)
            model.step_epoch()

    model.eval()
    return model, hit_rate, collected_buf, fit_mean, fit_std


@torch.no_grad()
def _eval_hardware_contactnets(
    mode: str,
    model: nn.Module,
    data: dict[str, Any],
    fit_mean: torch.Tensor,
    fit_std: torch.Tensor,
) -> dict[str, Any]:
    X_te: torch.Tensor = data["X_te"]
    dv_te: torch.Tensor = data["dv_te"]
    imp_te: torch.Tensor = data["impact_te"]
    ref_std: torch.Tensor = data["y_std_5k"]

    if isinstance(model, NeuralAMRNet):
        pred_n, st = model(X_te, return_stats=True)
        aflops = st.active_flops
        zrates = st.level_zoom_rates
    elif isinstance(model, FlatMoE):
        pred_n, _ = model(X_te)
        aflops = model.active_flops_per_sample()
        zrates = []
    else:
        pred_n = model(X_te)
        aflops = float(model.flops_per_sample())  # type: ignore[operator]
        zrates = []

    pred_dv = pred_n * fit_std + fit_mean
    sq_err = (((pred_dv - dv_te) / ref_std) ** 2).mean(dim=-1)

    # 45-step (0.30s) closed-loop 3D rigid-body rollout across 120 held-out physical hardware tosses!
    roll_true: torch.Tensor = data["roll_true"]
    s_curr = roll_true[:, 0].clone()
    x_mean: torch.Tensor = data["x_mean"]
    x_std: torch.Tensor = data["x_std"]
    pos_errs_cm = []
    ang_errs_deg = []

    for t in range(roll_true.size(1) - 1):
        feat_norm = (_encode_block3d_16d(s_curr) - x_mean) / x_std
        if isinstance(model, FlatMoE):
            step_n, _ = model(feat_norm)
        else:
            step_n = model(feat_norm)
        step_dv = step_n * fit_std + fit_mean
        s_curr = _integrate_block3d_step(s_curr, step_dv)

        gt_t = roll_true[:, t + 1]
        pos_err_cm = (s_curr[:, 0:3] - gt_t[:, 0:3]).norm(dim=-1).mean().item() * BLOCK_HALF_WIDTH_CM
        ang_err_deg = _geodesic_quat_angle_deg(s_curr[:, 3:7], gt_t[:, 3:7]).mean().item()
        pos_errs_cm.append(pos_err_cm)
        ang_errs_deg.append(ang_err_deg)

    return {
        "params": count_parameters(model),
        "active_flops": aflops,
        "mse_all": float(sq_err.mean().item()),
        "mse_impact": float(sq_err[imp_te].mean().item()),
        "mse_smooth": float(sq_err[~imp_te].mean().item()),
        "roll_pos_cm": float(np.mean(pos_errs_cm)),
        "roll_ang_deg": float(np.mean(ang_errs_deg)),
        "zoom_rates": zrates,
    }


def run_benchmark_4a(seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    print("\n" + "=" * 148, flush=True)
    print("BENCHMARK 4A: Real Physical Hardware ContactNets 3D Cube-Tossing (570 Vicon Tosses, 9K Active Frame Budget = 24% of Pool, 0 Impact Labels!)", flush=True)
    print("=" * 148, flush=True)
    data = load_contactnets_hardware_dataset(seed=42)
    imp_pct = float(data["impact_te"].float().mean().item() * 100.0)
    print(
        f"  Hardware Pool: {data['X_pool'].size(0):,} Vicon frames (360 tosses) | Held-Out Test: {data['X_te'].size(0):,} frames "
        f"(120 unseen tosses; Stiff 3D Impacts: {imp_pct:.1f}%, Noisy Flight/Rest: {100.0 - imp_pct:.1f}%)",
        flush=True,
    )

    def make_amr_4a() -> NeuralAMRNet:
        return NeuralAMRNet(16, 6, coarse_width=32, refine_width=34, refine_blocks=2, child_weight_decay=4e-4, max_levels=2)

    specs: list[tuple[str, str, Any]] = [
        ("ResNetMLP (Small, Uniform 9K)", "dense", lambda: ResNetMLP(16, 6, width=32, num_blocks=2)),
        ("ResNetMLP (Med, Uniform 9K)", "dense", lambda: ResNetMLP(16, 6, width=54, num_blocks=2)),
        ("ResNetMLP (Large, Uniform 9K)", "dense", lambda: ResNetMLP(16, 6, width=76, num_blocks=2)),
        ("MultiScaleFourierMLP (Uniform 9K)", "dense", lambda: MultiScaleFourierMLP(16, 6, width=54, num_blocks=2)),
        ("FlatMoE (6x36, top-2, Uniform 9K)", "moe", lambda: FlatMoE(16, 6, num_experts=6, top_k=2, expert_hidden=36)),
        ("DeepEnsemble (5x Med, Active 5K+4K)", "ensemble_active", lambda: DeepEnsembleResNet(16, 6, num_members=5, width=54, num_blocks=2)),
        ("NeuralAMR (Static Uniform 9K)", "amr_static", make_amr_4a),
        ("NeuralAMR (Active Gate, 5K+4K)", "amr_active", make_amr_4a),
        ("ResNetMLP (Large) + ActiveAMR Data", "dense_prebuf", lambda: ResNetMLP(16, 6, width=76, num_blocks=2)),
        ("ResNetMLP (Large, Full 37.8K Pool)", "dense_full_pool", lambda: ResNetMLP(16, 6, width=76, num_blocks=2)),
    ]

    amr_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    amr_hits: dict[int, float] = {}
    summaries: list[dict[str, Any]] = []

    for name, mode, builder in specs:
        runs: list[dict[str, Any]] = []
        ep_count = 60 if mode == "dense_full_pool" else 85
        for seed in seeds:
            pre_b = amr_bufs.get(seed) if mode == "dense_prebuf" else None
            m, hit, buf, f_mean, f_std = _train_pool_method_4a(
                mode, builder, data, epochs=ep_count, pre_buf=pre_b, seed=seed
            )
            if mode == "amr_active":
                amr_bufs[seed] = buf
                amr_hits[seed] = hit
            elif mode == "dense_prebuf":
                hit = amr_hits.get(seed, 0.0)

            ev = _eval_hardware_contactnets(mode, m, data, f_mean, f_std)
            ev["model"] = m
            ev["fit_mean"] = f_mean
            ev["fit_std"] = f_std
            ev["hit_rate"] = hit
            runs.append(ev)

        af = float(np.mean([r["active_flops"] for r in runs]))
        m_all = float(np.mean([r["mse_all"] for r in runs]))
        m_imp = float(np.mean([r["mse_impact"] for r in runs]))
        m_sm = float(np.mean([r["mse_smooth"] for r in runs]))
        p_cm = float(np.mean([r["roll_pos_cm"] for r in runs]))
        p_std = float(np.std([r["roll_pos_cm"] for r in runs]))
        a_deg = float(np.mean([r["roll_ang_deg"] for r in runs]))
        hit_m = float(np.mean([r["hit_rate"] * 100.0 for r in runs]))
        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = [f"d{d+1}:{np.mean([r['zoom_rates'][d]*100 for r in runs if len(r['zoom_rates'])>d]):4.1f}%" for d in range(max_L)]
            z_str = f" | [{', '.join(zm)}]"

        print(
            f"  {name:<36} | Enrich:{hit_m:4.1f}% | FLOPs:{af:7.0f} | "
            f"All:{m_all:.4f} (Impact:{m_imp:.4f}, Smooth:{m_sm:.5f}) | "
            f"45-Step Pos:{p_cm:.2f}+-{p_std:.2f}cm, Rot:{a_deg:.1f}deg{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "mode": mode,
                "enrich_pct": hit_m,
                "active_flops": af,
                "mse_all": m_all,
                "mse_impact": m_imp,
                "mse_smooth": m_sm,
                "roll_pos_cm": p_cm,
                "roll_pos_std": p_std,
                "roll_ang_deg": a_deg,
                "runs": runs,
            }
        )

    _plot_benchmark_4a(summaries, data, out_dir)
    return summaries


def _plot_benchmark_4a(summaries: list[dict[str, Any]], data: dict[str, Any], out_dir: Path) -> None:
    amr_run = next(s for s in summaries if s["mode"] == "amr_active")["runs"][0]
    res_run = next(s for s in summaries if s["name"] == "ResNetMLP (Med, Uniform 9K)")["runs"][0]
    amr_m: NeuralAMRNet = amr_run["model"]
    res_m: nn.Module = res_run["model"]

    # Pick a held-out real hardware toss with clear multi-bounce aerial -> impact -> rebound trajectory
    roll_true: torch.Tensor = data["roll_true"]
    best_ep = 0
    best_imp = -1.0
    for i in range(min(40, roll_true.size(0))):
        dv_i = (roll_true[i, 1:, 7:13] - roll_true[i, :-1, 7:13]).norm(dim=-1)
        score = float((dv_i > 3.5).float().sum().item()) + 0.2 * float(roll_true[i, 0, 2].item())
        if score > best_imp:
            best_imp = score
            best_ep = i

    s_a = roll_true[best_ep : best_ep + 1, 0].clone()
    s_r = roll_true[best_ep : best_ep + 1, 0].clone()
    z_a_hist = [float(s_a[0, 2].item()) * BLOCK_HALF_WIDTH_CM]
    z_r_hist = [float(s_r[0, 2].item()) * BLOCK_HALF_WIDTH_CM]
    d_hist = []
    x_mean, x_std = data["x_mean"], data["x_std"]

    with torch.no_grad():
        for t in range(roll_true.size(1) - 1):
            fa = (_encode_block3d_16d(s_a) - x_mean) / x_std
            d_t = amr_m.inspect_gates(fa)["active_depth"]
            assert isinstance(d_t, torch.Tensor)
            d_hist.append(int(d_t.item()))
            pa = amr_m(fa) * amr_run["fit_std"] + amr_run["fit_mean"]
            s_a = _integrate_block3d_step(s_a, pa)
            z_a_hist.append(float(s_a[0, 2].item()) * BLOCK_HALF_WIDTH_CM)

            fr = (_encode_block3d_16d(s_r) - x_mean) / x_std
            pr = res_m(fr) * res_run["fit_std"] + res_run["fit_mean"]
            s_r = _integrate_block3d_step(s_r, pr)
            z_r_hist.append(float(s_r[0, 2].item()) * BLOCK_HALF_WIDTH_CM)

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 4.8), dpi=160)
    ts_ms = np.arange(len(z_a_hist)) * (CONTACTNETS_DT * 1000.0)
    z_gt_cm = roll_true[best_ep, :, 2].numpy() * BLOCK_HALF_WIDTH_CM
    axes[0].plot(ts_ms, z_gt_cm, "k-o", markersize=3.2, lw=2.1, label="Real Vicon Hardware z(t)")
    axes[0].plot(ts_ms, z_r_hist, "--", color="#495057", lw=1.7, label="ResNetMLP (Med, 9K)")
    axes[0].plot(ts_ms, z_a_hist, "-", color="#c92a2a", lw=2.0, label="NeuralAMR (Active 9K)")
    for t_i, d_v in enumerate(d_hist):
        if d_v >= 1:
            axes[0].axvspan(
                t_i * CONTACTNETS_DT * 1000.0,
                (t_i + 1) * CONTACTNETS_DT * 1000.0,
                color="#ffa94d" if d_v == 1 else "#ff6b6b",
                alpha=0.28,
            )
    axes[0].set_title(f"1. Real Vicon Cube Toss Rollout (Toss #{best_ep}, Shaded = AMR Zoom)", fontweight="bold", fontsize=9.5)
    axes[0].set_xlabel("Hardware Time (ms, 148 Hz Vicon)")
    axes[0].set_ylabel("Cube CoM Height z(t) (cm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7.8)

    # Panel 2: Inference FLOPs vs Stiff Hardware 3D Impact MSE
    ax = axes[1]
    res_curve = [s for s in summaries if s["name"].startswith("ResNetMLP (") and "Uniform 9K" in s["name"]]
    ax.plot([s["active_flops"] for s in res_curve], [s["mse_impact"] for s in res_curve], "--o", color="#495057", lw=1.8, label="ResNetMLP (9K Uniform)")
    styles = {
        "MultiScaleFourierMLP (Uniform 9K)": ("s", "#e67700"),
        "FlatMoE (6x36, top-2, Uniform 9K)": ("^", "#d9480f"),
        "DeepEnsemble (5x Med, Active 5K+4K)": ("v", "#1971c2"),
        "NeuralAMR (Static Uniform 9K)": ("P", "#ae3ec9"),
        "NeuralAMR (Active Gate, 5K+4K)": ("*", "#c92a2a"),
        "ResNetMLP (Large) + ActiveAMR Data": ("X", "#0b7285"),
        "ResNetMLP (Large, Full 37.8K Pool)": ("D", "#2b8a3e"),
    }
    for sm in summaries:
        if sm["name"] in styles:
            mk, col = styles[sm["name"]]
            ax.plot(
                sm["active_flops"],
                sm["mse_impact"],
                marker=mk,
                color=col,
                markersize=13.0 if mk == "*" else 8.0,
                linestyle="None",
                label=sm["name"],
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Inference Active FLOPs / Frame (log scale)")
    ax.set_ylabel("Real Hardware 3D Impact MSE (log scale)")
    ax.set_title("2. Active FLOPs vs. Real Hardware 3D Impact Error", fontweight="bold", fontsize=9.6)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.8)

    # Panel 3: 45-Step Closed-Loop 3D Position Error (cm) Across 120 Real Hardware Tosses
    ax2 = axes[2]
    plot_rows = [s for s in summaries if s["mode"] != "moe"]
    short = [
        s["name"]
        .replace("ResNetMLP (Small, Uniform 9K)", "ResNet-S\n(Unif 9K)")
        .replace("ResNetMLP (Med, Uniform 9K)", "ResNet-M\n(Unif 9K)")
        .replace("ResNetMLP (Large, Uniform 9K)", "ResNet-L\n(Unif 9K)")
        .replace("MultiScaleFourierMLP (Uniform 9K)", "Fourier\n(Unif 9K)")
        .replace("DeepEnsemble (5x Med, Active 5K+4K)", "5x Ens\n(Act 9K)")
        .replace("NeuralAMR (Static Uniform 9K)", "AMR\n(Static 9K)")
        .replace("NeuralAMR (Active Gate, 5K+4K)", "AMR\n(Active 9K)")
        .replace("ResNetMLP (Large) + ActiveAMR Data", "ResNet-L\n(+AMR 9K)")
        .replace("ResNetMLP (Large, Full 37.8K Pool)", "Oracle\n(All 38K)")
        for s in plot_rows
    ]
    cols = ["#868e96", "#495057", "#343a40", "#e67700", "#1971c2", "#ae3ec9", "#c92a2a", "#0b7285", "#2b8a3e"]
    xp = np.arange(len(plot_rows))
    ax2.bar(xp, [s["roll_pos_cm"] for s in plot_rows], yerr=[s["roll_pos_std"] for s in plot_rows], color=cols, capsize=3, width=0.58)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(short, fontsize=6.8)
    ax2.set_ylabel("45-Step Closed-Loop 3D Position Error (cm, lower = better)")
    ax2.set_title("3. Real Hardware Closed-Loop Rollout Drift (120 Tosses)", fontweight="bold", fontsize=9.6)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = out_dir / "exp04a_contactnets_real_hardware.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"  Saved Real Hardware ContactNets plot -> {out_p}", flush=True)


# =====================================================================
# Benchmark 4B: MuJoCo Hopper-v5 World-Model Learning + MPPI Control
# =====================================================================
def _sample_hopper_candidates(n_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples unlabelled 14D `(state_11d, action_3d)` Hopper-v5 locomotion candidates (0 simulator steps!)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(1.04, 1.92, size=(n_samples, 1))
    pitch = rng.uniform(-0.22, 0.22, size=(n_samples, 1))
    thigh = rng.uniform(-0.65, 0.15, size=(n_samples, 1))
    leg = rng.uniform(-0.90, 0.05, size=(n_samples, 1))
    foot = rng.uniform(-0.45, 0.45, size=(n_samples, 1))
    vx = rng.uniform(-0.3, 3.2, size=(n_samples, 1))
    vz = rng.uniform(-2.6, 2.6, size=(n_samples, 1))
    qd_rest = rng.uniform(-3.0, 3.0, size=(n_samples, 4))
    states = np.concatenate([z, pitch, thigh, leg, foot, vx, vz, qd_rest], axis=-1).astype(np.float32)
    actions = rng.uniform(-1.0, 1.0, size=(n_samples, 3)).astype(np.float32)
    return states, actions


def _query_mujoco_hopper_transitions(
    uenv: Any,
    states_11d: np.ndarray,
    actions_3d: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executes the real MuJoCo Hopper-v5 physics engine ONLY on the selected `(s, a)` pairs."""
    n = states_11d.shape[0]
    deltas = np.empty((n, 11), dtype=np.float32)
    contacts = np.empty(n, dtype=bool)
    qpos = np.zeros(6, dtype=np.float64)
    qvel = np.zeros(6, dtype=np.float64)

    for i in range(n):
        s = states_11d[i]
        qpos[0] = 0.0
        qpos[1:6] = s[:5]
        qvel[:] = s[5:11]
        uenv.set_state(qpos, qvel)
        obs_next, _, _, _, _ = uenv.step(actions_3d[i])
        deltas[i] = obs_next.astype(np.float32) - s
        contacts[i] = uenv.data.ncon > 0

    X = torch.from_numpy(np.concatenate([states_11d, actions_3d], axis=-1))
    Y = torch.from_numpy(deltas)
    C = torch.from_numpy(contacts)
    return X, Y, C


def make_hopper_v5_dataset(
    n_train: int = 10000,
    n_phase1: int = 6000,
    n_test: int = 2500,
    seed: int = 42,
) -> dict[str, Any]:
    env = gym.make("Hopper-v5")
    env.reset(seed=seed)
    uenv = env.unwrapped

    s_all, a_all = _sample_hopper_candidates(n_train + n_test, seed=seed)
    X_all, delta_all, c_all = _query_mujoco_hopper_transitions(uenv, s_all, a_all)
    env.close()

    X_tr, delta_tr, c_tr = X_all[:n_train], delta_all[:n_train], c_all[:n_train]
    X_te, delta_te, c_te = X_all[n_train:], delta_all[n_train:], c_all[n_train:]

    x_mean = X_tr[:n_phase1, :11].mean(dim=0, keepdim=True)
    x_std = X_tr[:n_phase1, :11].std(dim=0, keepdim=True).clamp_min(1e-3)
    ref_mean = delta_tr[:n_phase1].mean(dim=0, keepdim=True)
    ref_std = delta_tr[:n_phase1].std(dim=0, keepdim=True).clamp_min(1e-3)

    return {
        "X_tr": X_tr,
        "delta_tr": delta_tr,
        "c_tr": c_tr,
        "X_te": X_te,
        "delta_te": delta_te,
        "c_te": c_te,
        "x_mean": x_mean,
        "x_std": x_std,
        "ref_mean": ref_mean,
        "ref_std": ref_std,
        "n_phase1": n_phase1,
    }


def _norm_hopper_sa(X_raw: torch.Tensor, x_mean: torch.Tensor, x_std: torch.Tensor) -> torch.Tensor:
    s_norm = (X_raw[..., :11] - x_mean) / x_std
    return torch.cat([s_norm, X_raw[..., 11:14]], dim=-1)


@torch.no_grad()
def evaluate_mppi_hopper_control(
    model: nn.Module,
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    fit_mean: torch.Tensor,
    fit_std: torch.Tensor,
    n_episodes: int = 2,
    max_steps: int = 75,
    n_candidates: int = 384,
    horizon: int = 12,
    seed: int = 100,
) -> tuple[float, float]:
    """
    Runs closed-loop MPPI planning (`n_candidates = 384` trajectories x `horizon = 12` steps = `4,608`
    world-model calls per control tick!) inside the REAL MuJoCo `Hopper-v5` physics simulator.
    Returns `(mean_episodic_return, mppi_control_hz)`.
    """
    env = gym.make("Hopper-v5")
    model.eval()
    returns = []
    total_ticks = 0
    total_plan_s = 0.0
    gen = torch.Generator().manual_seed(seed)

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s_curr = torch.tensor(obs, dtype=torch.float32)
        mean_plan = torch.zeros(horizon, 3, dtype=torch.float32)
        ep_ret = 0.0

        for _ in range(max_steps):
            t_p0 = time.perf_counter()
            noise = torch.randn(n_candidates, horizon, 3, generator=gen) * 0.45
            acts = (mean_plan.unsqueeze(0) + noise).clamp(-1.0, 1.0)
            acts[0] = mean_plan

            s_im = s_curr.unsqueeze(0).expand(n_candidates, 11).clone()
            cum_rew = torch.zeros(n_candidates, dtype=torch.float32)
            alive = torch.ones(n_candidates, dtype=torch.float32)

            for h in range(horizon):
                a_h = acts[:, h]
                inp = torch.cat([(s_im - x_mean) / x_std, a_h], dim=-1)
                d_pred = model(inp) * fit_std + fit_mean
                s_next = s_im + d_pred

                z_h = s_next[:, 0]
                pitch_h = s_next[:, 1]
                vx_h = 0.5 * (s_im[:, 5] + s_next[:, 5])
                healthy = ((z_h > 0.75) & (pitch_h.abs() < 0.20)).float()
                alive = alive * healthy

                posture_pen = 2.0 * F.relu(1.05 - z_h) + 4.0 * F.relu(pitch_h.abs() - 0.14)
                ctrl_pen = 1e-3 * (a_h * a_h).sum(dim=-1)
                step_r = alive * (vx_h + 1.0) - posture_pen - ctrl_pen
                cum_rew = cum_rew + (0.98 ** h) * step_r
                s_im = s_next

            weights = torch.softmax((cum_rew - cum_rew.max()) / 0.40, dim=0)
            mean_plan = (weights.view(-1, 1, 1) * acts).sum(dim=0)
            action_exec = mean_plan[0].numpy()
            mean_plan = torch.cat([mean_plan[1:], torch.zeros(1, 3)], dim=0)

            total_plan_s += time.perf_counter() - t_p0
            total_ticks += 1

            obs_next, rew, term, trunc, _ = env.step(action_exec)
            ep_ret += float(rew)
            if term or trunc:
                break
            s_curr = torch.tensor(obs_next, dtype=torch.float32)

        returns.append(ep_ret)

    env.close()
    hz = float(total_ticks / max(total_plan_s, 1e-6))
    return float(np.mean(returns)), hz


def run_benchmark_4b(seeds: list[int], out_dir: Path) -> list[dict[str, Any]]:
    print("\n" + "=" * 148, flush=True)
    print("BENCHMARK 4B: MuJoCo Hopper-v5 World-Model Learning (10K Sim Budget = 6K+4K) + Closed-Loop MPPI Control (384x12 Rollouts/Tick)", flush=True)
    print("=" * 148, flush=True)
    data = make_hopper_v5_dataset(seed=42)
    n_phase1: int = data["n_phase1"]
    X_tr_raw, delta_tr = data["X_tr"], data["delta_tr"]
    X_te_raw, delta_te, c_te = data["X_te"], data["delta_te"], data["c_te"]
    x_mean, x_std = data["x_mean"], data["x_std"]
    ref_mean, ref_std = data["ref_mean"], data["ref_std"]

    X_tr = _norm_hopper_sa(X_tr_raw, x_mean, x_std)
    X_te = _norm_hopper_sa(X_te_raw, x_mean, x_std)
    mean_10k = delta_tr.mean(dim=0, keepdim=True)
    std_10k = delta_tr.std(dim=0, keepdim=True).clamp_min(1e-3)

    print(
        f"  MuJoCo Budget: 10,000 Hopper-v5 steps (14D->11D); tested on 2,500 unseen states "
        f"(Foot Contact ncon>0: {c_te.float().mean().item()*100:.1f}%, Aerial: {(~c_te).float().mean().item()*100:.1f}%)",
        flush=True,
    )

    def make_amr_4b() -> NeuralAMRNet:
        return NeuralAMRNet(14, 11, coarse_width=48, refine_width=56, refine_blocks=2, child_weight_decay=4e-4, max_levels=2)

    specs: list[tuple[str, str, Any]] = [
        ("ResNetMLP (Small, Uniform 10K)", "dense", lambda: ResNetMLP(14, 11, width=48, num_blocks=2)),
        ("ResNetMLP (Med, Uniform 10K)", "dense", lambda: ResNetMLP(14, 11, width=84, num_blocks=2)),
        ("ResNetMLP (Large, Uniform 10K)", "dense", lambda: ResNetMLP(14, 11, width=128, num_blocks=2)),
        ("MultiScaleFourierMLP (Uniform 10K)", "dense", lambda: MultiScaleFourierMLP(14, 11, width=84, num_blocks=2)),
        ("DeepEnsemble (5x Med, Active 6K+4K)", "ensemble_active", lambda: DeepEnsembleResNet(14, 11, num_members=5, width=72, num_blocks=2)),
        ("NeuralAMR (Static Uniform 10K)", "amr_static", make_amr_4b),
        ("NeuralAMR (Active Gate, 6K+4K)", "amr_active", make_amr_4b),
        ("ResNetMLP (Large) + ActiveAMR Data", "dense_prebuf", lambda: ResNetMLP(14, 11, width=128, num_blocks=2)),
    ]

    amr_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    amr_hits: dict[int, float] = {}
    summaries: list[dict[str, Any]] = []

    for name, mode, builder in specs:
        runs: list[dict[str, Any]] = []
        is_active = mode in ("amr_active", "ensemble_active", "dense_prebuf")
        fit_mean = ref_mean if is_active else mean_10k
        fit_std = ref_std if is_active else std_10k

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            model = builder()
            lr = 6.5e-3
            epochs = 65
            batch_size = 512
            min_split = 15
            query_ep = min_split + 10
            n_need = X_tr.size(0) - n_phase1

            if mode == "ensemble_active":
                assert isinstance(model, DeepEnsembleResNet)
                opts = [torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4) for m in model.members]
            else:
                opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)]
            for opt in opts:
                for g in opt.param_groups:
                    g["initial_lr"] = lr
                    g["birth_epoch"] = 1

            X_curr = X_tr[:n_phase1] if is_active else X_tr
            y_curr = ((delta_tr[:n_phase1] if is_active else delta_tr) - fit_mean) / fit_std
            w_curr: torch.Tensor | None = None
            queried = not is_active
            hit_rate = float(data["c_tr"].float().mean().item()) if not is_active else 0.0

            for ep in range(1, epochs + 1):
                if mode in ("amr_static", "amr_active"):
                    assert isinstance(model, NeuralAMRNet)
                    model.maybe_subdivide(ep, opts[0], lr=lr, min_epochs_before_split=min_split)

                if not queried and ep >= query_ep:
                    if mode in ("amr_active", "ensemble_active"):
                        s_cand, a_cand = _sample_hopper_candidates(32000, seed=seed * 1000 + 555)
                        X_cand_raw = torch.from_numpy(np.concatenate([s_cand, a_cand], axis=-1))
                        X_cand = _norm_hopper_sa(X_cand_raw, x_mean, x_std)
                        model.eval()
                        with torch.no_grad():
                            if mode == "amr_active":
                                assert isinstance(model, NeuralAMRNet)
                                if model.num_refinement_levels == 0:
                                    model.subdivide(optimizer=opts[0], lr=lr, birth_epoch=ep)
                                dc = model.inspect_gates(X_cand)["active_depth"]
                                du = model.inspect_gates(X_curr)["active_depth"]
                                assert isinstance(dc, torch.Tensor) and isinstance(du, torch.Tensor)
                                open_c = dc >= 1
                                unif_om = du >= 1
                                p_base = float(open_c.float().mean().item())
                                o_idx = torch.where(open_c)[0]
                                if o_idx.numel() >= n_need:
                                    sel_np = o_idx[:n_need].numpy()
                                    n_open_act = n_need
                                    act_om = torch.ones(n_need, dtype=torch.bool)
                                else:
                                    n_open_act = int(o_idx.numel())
                                    c_idx = torch.where(~open_c)[0][: n_need - n_open_act]
                                    sel_np = torch.cat([o_idx, c_idx], dim=0).numpy()
                                    act_om = torch.cat(
                                        [torch.ones(n_open_act, dtype=torch.bool), torch.zeros(c_idx.numel(), dtype=torch.bool)],
                                        dim=0,
                                    )
                                w_curr = compute_mis_balance_weights(unif_om, act_om, p_base, n_open_act)
                            else:
                                assert isinstance(model, DeepEnsembleResNet)
                                _, cv = model.predict_with_uncertainty(X_cand)
                                _, uv = model.predict_with_uncertainty(X_curr)
                                tv, sel_t = torch.topk(cv, k=n_need, largest=True)
                                tau_v = float(tv[-1].item())
                                p_base = float((cv >= tau_v).float().mean().item())
                                sel_np = sel_t.numpy()
                                w_curr = compute_mis_balance_weights(uv >= tau_v, torch.ones(n_need, dtype=torch.bool), p_base, n_need)

                        q_env = gym.make("Hopper-v5")
                        q_env.reset(seed=seed)
                        X_act_raw, d_act, c_act = _query_mujoco_hopper_transitions(q_env.unwrapped, s_cand[sel_np], a_cand[sel_np])
                        q_env.close()

                        X_act = _norm_hopper_sa(X_act_raw, x_mean, x_std)
                        y_act = (d_act - fit_mean) / fit_std
                        hit_rate = float(c_act.float().mean().item())
                        X_curr = torch.cat([X_curr, X_act], dim=0)
                        y_curr = torch.cat([y_curr, y_act], dim=0)
                        if mode == "amr_active":
                            assert w_curr is not None
                            amr_bufs[seed] = (X_curr.detach().clone(), y_curr.detach().clone(), w_curr.detach().clone())
                            amr_hits[seed] = hit_rate
                        queried = True
                    elif mode == "dense_prebuf":
                        X_curr, y_curr, w_curr = amr_bufs[seed]
                        hit_rate = amr_hits[seed]
                        queried = True

                    if queried:
                        for opt in opts:
                            for g in opt.param_groups:
                                g["birth_epoch"] = ep

                for opt in opts:
                    update_amr_cosine_lr(opt, ep, epochs)

                model.train()
                nc = X_curr.size(0)
                if mode == "ensemble_active":
                    assert isinstance(model, DeepEnsembleResNet)
                    for member, opt in zip(model.members, opts):
                        perm = torch.randperm(nc)
                        for st in range(0, nc, batch_size):
                            idx = perm[st : st + batch_size]
                            bx, by = X_curr[idx], y_curr[idx]
                            bw = w_curr[idx] if w_curr is not None else None
                            opt.zero_grad()
                            err = ((member(bx) - by) ** 2).mean(dim=-1)
                            loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                            loss.backward()
                            nn.utils.clip_grad_norm_(member.parameters(), 2.0)
                            opt.step()
                else:
                    perm = torch.randperm(nc)
                    opt = opts[0]
                    for st in range(0, nc, batch_size):
                        idx = perm[st : st + batch_size]
                        bx, by = X_curr[idx], y_curr[idx]
                        bw = w_curr[idx] if w_curr is not None else None
                        opt.zero_grad()
                        if mode in ("amr_static", "amr_active"):
                            assert isinstance(model, NeuralAMRNet)
                            loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                            loss.backward()
                            model.update_conflict_stats()
                            model.clip_gradients(2.0)
                        else:
                            err = ((model(bx) - by) ** 2).mean(dim=-1)
                            loss = (bw * err).sum() / (bw.sum() + 1e-8) if bw is not None else err.mean()
                            loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()

                if mode in ("amr_static", "amr_active"):
                    assert isinstance(model, NeuralAMRNet)
                    model.step_epoch()

            model.eval()
            with torch.no_grad():
                if isinstance(model, NeuralAMRNet):
                    pred_n, st_amr = model(X_te, return_stats=True)
                    aflops = st_amr.active_flops
                    zrates = st_amr.level_zoom_rates
                else:
                    pred_n = model(X_te)
                    aflops = float(model.flops_per_sample())  # type: ignore[operator]
                    zrates = []
                pred_d = pred_n * fit_std + fit_mean
                sq_e = (((pred_d - delta_te) / ref_std) ** 2).mean(dim=-1)

            mppi_ret, mppi_hz = evaluate_mppi_hopper_control(
                model, x_mean, x_std, fit_mean, fit_std, seed=200 + seed * 10
            )
            runs.append(
                {
                    "model": model,
                    "active_flops": aflops,
                    "mse_all": float(sq_e.mean().item()),
                    "mse_contact": float(sq_e[c_te].mean().item()),
                    "mse_aerial": float(sq_e[~c_te].mean().item()),
                    "mppi_return": mppi_ret,
                    "mppi_hz": mppi_hz,
                    "hit_rate": hit_rate,
                    "zoom_rates": zrates,
                }
            )

        af = float(np.mean([r["active_flops"] for r in runs]))
        ma = float(np.mean([r["mse_all"] for r in runs]))
        mc = float(np.mean([r["mse_contact"] for r in runs]))
        mf = float(np.mean([r["mse_aerial"] for r in runs]))
        ret = float(np.mean([r["mppi_return"] for r in runs]))
        ret_std = float(np.std([r["mppi_return"] for r in runs]))
        hz = float(np.mean([r["mppi_hz"] for r in runs]))
        hit_m = float(np.mean([r["hit_rate"] * 100.0 for r in runs]))
        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = [f"d{d+1}:{np.mean([r['zoom_rates'][d]*100 for r in runs if len(r['zoom_rates'])>d]):4.1f}%" for d in range(max_L)]
            z_str = f" | [{', '.join(zm)}]"

        print(
            f"  {name:<36} | Enrich:{hit_m:4.1f}% | FLOPs:{af:7.0f} | "
            f"All:{ma:.4f} (Contact:{mc:.4f}, Aerial:{mf:.5f}) | "
            f"MPPI Return:{ret:6.1f}+-{ret_std:4.1f} @ {hz:5.1f} Hz{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "mode": mode,
                "enrich_pct": hit_m,
                "active_flops": af,
                "mse_all": ma,
                "mse_contact": mc,
                "mse_aerial": mf,
                "mppi_return": ret,
                "mppi_return_std": ret_std,
                "mppi_hz": hz,
                "runs": runs,
            }
        )

    _plot_benchmark_4b(summaries, out_dir)
    return summaries


def _plot_benchmark_4b(summaries: list[dict[str, Any]], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.8, 4.8), dpi=160)

    styles = {
        "ResNetMLP (Small, Uniform 10K)": ("o", "#868e96"),
        "ResNetMLP (Med, Uniform 10K)": ("o", "#495057"),
        "ResNetMLP (Large, Uniform 10K)": ("o", "#212529"),
        "MultiScaleFourierMLP (Uniform 10K)": ("s", "#e67700"),
        "DeepEnsemble (5x Med, Active 6K+4K)": ("v", "#1971c2"),
        "NeuralAMR (Static Uniform 10K)": ("P", "#ae3ec9"),
        "NeuralAMR (Active Gate, 6K+4K)": ("*", "#c92a2a"),
        "ResNetMLP (Large) + ActiveAMR Data": ("X", "#0b7285"),
    }

    # Panel 1: Inference FLOPs vs Hopper-v5 Foot-Contact MSE
    ax = axes[0]
    res_c = [s for s in summaries if "ResNetMLP (" in s["name"] and "Uniform 10K" in s["name"]]
    ax.plot([s["active_flops"] for s in res_c], [s["mse_contact"] for s in res_c], "--", color="#495057", lw=1.6)
    for sm in summaries:
        mk, col = styles[sm["name"]]
        ax.plot(
            sm["active_flops"],
            sm["mse_contact"],
            marker=mk,
            color=col,
            markersize=13.0 if mk == "*" else 8.5,
            linestyle="None",
            label=sm["name"],
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Inference Active FLOPs / Step (log scale)")
    ax.set_ylabel("MuJoCo Foot-Contact MSE (log scale)")
    ax.set_title("1. Hopper-v5 Foot-Contact Prediction Pareto", fontweight="bold", fontsize=9.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6.9)

    # Panel 2: Real Onboard CPU MPPI Control Frequency (Hz) vs True MuJoCo Episodic Return
    ax1 = axes[1]
    for sm in summaries:
        mk, col = styles[sm["name"]]
        ax1.errorbar(
            sm["mppi_hz"],
            sm["mppi_return"],
            yerr=sm["mppi_return_std"],
            fmt=mk,
            color=col,
            markersize=13.0 if mk == "*" else 8.5,
            capsize=3,
            label=sm["name"],
        )
    ax1.set_xlabel("Real MPPI Planning Frequency (Hz, 384×12 Rollouts/Tick — higher = faster)")
    ax1.set_ylabel("True MuJoCo Hopper-v5 Episodic Return (higher = better)")
    ax1.set_title("2. Real MPPI Control Hz vs. Hopping Return", fontweight="bold", fontsize=9.8)
    ax1.grid(True, alpha=0.3)

    # Panel 3: Foot-Contact Enrichment (%)
    ax2 = axes[2]
    e_rows = [
        ("Uniform\nSampling", next(s["enrich_pct"] for s in summaries if s["mode"] == "amr_static"), "#868e96"),
        ("5x PETS\nEnsemble Var", next(s["enrich_pct"] for s in summaries if s["mode"] == "ensemble_active"), "#1971c2"),
        ("NeuralAMR\nGate (Single!)", next(s["enrich_pct"] for s in summaries if s["mode"] == "amr_active"), "#c92a2a"),
    ]
    xp = np.arange(len(e_rows))
    bars = ax2.bar(xp, [r[1] for r in e_rows], color=[r[2] for r in e_rows], width=0.52)
    ax2.set_xticks(xp)
    ax2.set_xticklabels([r[0] for r in e_rows], fontsize=8.8)
    ax2.set_ylabel("MuJoCo Foot-Contact Hit Rate in 4K Active Calls (%)")
    ax2.set_title("3. Hopper-v5 Unsupervised Contact Discovery", fontweight="bold", fontsize=9.8)
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", alpha=0.3)
    for b, r in zip(bars, e_rows):
        ax2.text(b.get_x() + b.get_width() / 2, r[1] + 2.0, f"{r[1]:.1f}%", ha="center", fontweight="bold", fontsize=8.8)

    plt.tight_layout()
    out_p = out_dir / "exp04b_mujoco_hopper_mppi.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"  Saved MuJoCo Hopper-v5 MPPI plot -> {out_p}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=["all", "4a", "4b"], default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    if args.bench in ("all", "4a"):
        run_benchmark_4a(args.seeds, out_dir)
    if args.bench in ("all", "4b"):
        run_benchmark_4b(args.seeds, out_dir)
    print(f"\nCompleted Experiment 04 ({args.bench}, seeds={args.seeds}) in {time.perf_counter() - t0:.1f}s", flush=True)
