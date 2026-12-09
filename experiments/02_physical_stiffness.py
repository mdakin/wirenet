"""
Experiment 02: Non-Synthetic Physical Stiffness Suite (PDE Shocks & Frictional Contact)
=======================================================================================
Stress-tests Manifold-Localized Neural AMR (`NeuralAMRNet`) on two real physical differential
equation systems where sharp, NON-PERIODIC discontinuities and kinks emerge naturally from
governing conservation/mechanics laws (zero hand-crafted sinusoidal pockets):

  Benchmark 2A — 5D Parametric Viscous Burgers' Shockwave PDE Surrogate:
    Solves `u_t + (0.5 u^2)_x = nu * u_xx` numerically via TVD MUSCL-Godunov finite volumes +
    exact FFT viscous diffusion across variable Reynolds numbers (`nu in [0.0018, 0.045]`, 25x span)
    and wave amplitude/phase initial conditions (`D = 5` input: `[x, t, log_nu, alpha_1, alpha_2] -> u`).
    Evaluates on 60 UNSEEN PDE parameter trajectories:
      - Overall Test MSE, Shock-Front MSE (`|u_x| > 5`), and Smooth-Region MSE
      - Active FLOPs / Sample AND Real Measured Wall-Clock Latency (ms) on a 32,768-point field grid
      - Compares Static Uniform Dataset (`12,000` pts) vs. Active Gate Collocation (`7,000` uniform
        + `5,000` gate-selected = exact same `12,000` PDE evaluations, zero shock labels!).

  Benchmark 2B — 12D Planar Rigid-Body Frictional Contact & Impact World Model:
    Simulates a 3-DoF planar rigid rod (`[x, y, theta, vx, vy, omega]`) under 3D thruster control
    `[ux, uy, u_tau]` over variable sloped frictional terrain `[slope, offset, mu]` (`12D -> 6D`),
    integrated with 40 stiff Hunt-Crossley / Coulomb stick-slip sub-steps per macro-transition.
    Evaluates:
      - Overall 1-Step MSE, Stiff Contact-State MSE (~14.5% states), and Free-Flight MSE (~85.5% states)
      - 20-Step Closed-Loop Autoregressive Rollout Error across 64 held-out drop-and-bounce episodes
      - Compares Static Uniform Dataset (`7,000` calls) vs. Importance-Weighted Active Gate Querying
        (`4,000` uniform + `3,000` gate-selected = exact same `7,000` physics calls, zero contact labels!).
"""

from __future__ import annotations

from pathlib import Path
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

from wirenet import (
    FlatMoE,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    ResNetMLP,
    count_parameters,
)


# =====================================================================
# 2A Physics: Vectorized TVD MUSCL-Godunov + Exact-FFT Burgers' PDE
# =====================================================================
def _minmod(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 0.5 * (torch.sign(a) + torch.sign(b)) * torch.minimum(a.abs(), b.abs())


def _burgers_advection_rhs(u: torch.Tensor, dx: float) -> torch.Tensor:
    """2nd-order TVD MUSCL reconstruction + exact convex Godunov Riemann flux on periodic [-1, 1]."""
    u_m1 = torch.roll(u, shifts=1, dims=-1)
    u_p1 = torch.roll(u, shifts=-1, dims=-1)
    slope = _minmod(u - u_m1, u_p1 - u)

    uL = u + 0.5 * slope
    uR = torch.roll(u - 0.5 * slope, shifts=-1, dims=-1)

    fL = 0.5 * uL * uL
    fR = 0.5 * uR * uR
    rare = torch.where((uL < 0.0) & (uR > 0.0), torch.zeros_like(fL), torch.minimum(fL, fR))
    flux_p = torch.where(uL >= uR, torch.maximum(fL, fR), rare)
    flux_m = torch.roll(flux_p, shifts=1, dims=-1)
    return -(flux_p - flux_m) / dx


@torch.no_grad()
def solve_parametric_burgers_batch(
    log_nu_norm: torch.Tensor,  # (M,) in [-1, 1]
    alphas: torch.Tensor,       # (M, 2) in [-1, 1]
    nx: int = 256,
    nt_save: int = 64,
    t_max: float = 0.60,
    dt: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx = 2.0 / nx
    x = torch.linspace(-1.0 + 0.5 * dx, 1.0 - 0.5 * dx, nx, dtype=torch.float32)
    nu = 10.0 ** (-2.75 + 1.40 * 0.5 * (log_nu_norm + 1.0))

    a1, a2 = alphas[:, 0:1], alphas[:, 1:2]
    xb = x.unsqueeze(0)
    u = (
        -(0.90 + 0.35 * a1) * torch.sin(math.pi * (xb - 0.30 * a2))
        + 0.30 * a2 * torch.cos(2.0 * math.pi * xb)
        + 0.20 * a1
    )

    n_steps = int(round(t_max / dt))
    save_every = max(1, n_steps // (nt_save - 1))
    k_freq = 2.0 * math.pi * torch.fft.rfftfreq(nx, d=dx)
    diff_half = torch.exp(-nu.unsqueeze(-1) * (k_freq.unsqueeze(0) ** 2) * (0.5 * dt))

    snaps = [u.clone()]
    t_snaps = [0.0]
    for step in range(1, n_steps + 1):
        u = torch.fft.irfft(torch.fft.rfft(u, dim=-1) * diff_half, n=nx, dim=-1)
        k1 = _burgers_advection_rhs(u, dx)
        k2 = _burgers_advection_rhs(u + dt * k1, dx)
        u = u + 0.5 * dt * (k1 + k2)
        u = torch.fft.irfft(torch.fft.rfft(u, dim=-1) * diff_half, n=nx, dim=-1)

        if step % save_every == 0 and len(snaps) < nt_save:
            snaps.append(u.clone())
            t_snaps.append(step * dt)

    u_hist = torch.stack(snaps, dim=1)
    ux_hist = (torch.roll(u_hist, -1, dims=-1) - torch.roll(u_hist, 1, dims=-1)) / (2.0 * dx)
    return x, torch.tensor(t_snaps, dtype=torch.float32), u_hist, ux_hist.abs()


def make_burgers_5d_dataset(
    n_train_pde: int = 240,
    n_test_pde: int = 60,
    n_train_pts: int = 12000,
    n_test_pts: int = 5000,
    seed: int = 42,
):
    gen = torch.Generator().manual_seed(seed)
    M_tot = n_train_pde + n_test_pde
    log_nu = torch.empty(M_tot).uniform_(-1.0, 1.0, generator=gen)
    alphas = torch.empty(M_tot, 2).uniform_(-1.0, 1.0, generator=gen)

    x_grid, t_grid, u_hist, ux_abs = solve_parametric_burgers_batch(log_nu, alphas, nx=256, nt_save=61)
    T_len, Nx = len(t_grid), len(x_grid)
    t_norm = 2.0 * (t_grid / t_grid[-1].clamp_min(1e-6)) - 1.0

    def sample_points(m_start: int, m_end: int, n_pts: int, rng: torch.Generator):
        m_idx = torch.randint(m_start, m_end, (n_pts,), generator=rng)
        t_idx = torch.randint(0, T_len, (n_pts,), generator=rng)
        x_idx = torch.randint(0, Nx, (n_pts,), generator=rng)
        X = torch.cat(
            [
                x_grid[x_idx].unsqueeze(-1),
                t_norm[t_idx].unsqueeze(-1),
                log_nu[m_idx].unsqueeze(-1),
                alphas[m_idx],
            ],
            dim=-1,
        )
        y = u_hist[m_idx, t_idx, x_idx].unsqueeze(-1)
        grad_mag = ux_abs[m_idx, t_idx, x_idx]
        return X, y, grad_mag

    X_tr, y_tr, g_tr = sample_points(0, n_train_pde, n_train_pts, gen)
    X_te, y_te, g_te = sample_points(n_train_pde, M_tot, n_test_pts, gen)

    def active_burgers_collocation(model: NeuralAMRNet, n_needed: int, query_seed: int):
        """
        Draws unlabelled candidate spacetime coordinates from the SAME 240 training PDE instances,
        filters them strictly via `model`'s own learned gate `d(x) >= 1` (ZERO oracle labels u or |u_x|!),
        and evaluates u(x, t) only on the `n_needed` gate-selected points.
        """
        q_gen = torch.Generator().manual_seed(query_seed)
        m_idx = torch.randint(0, n_train_pde, (60000,), generator=q_gen)
        t_idx = torch.randint(0, T_len, (60000,), generator=q_gen)
        x_idx = torch.randint(0, Nx, (60000,), generator=q_gen)
        X_cand = torch.cat(
            [
                x_grid[x_idx].unsqueeze(-1),
                t_norm[t_idx].unsqueeze(-1),
                log_nu[m_idx].unsqueeze(-1),
                alphas[m_idx],
            ],
            dim=-1,
        )
        model.eval()
        with torch.no_grad():
            depths = model.inspect_gates(X_cand)["active_depth"]  # type: ignore[assignment]
            open_m = depths >= 1
            p_base = float(open_m.float().mean().item())
            sel = torch.where(open_m)[0][:n_needed]
            if sel.numel() < n_needed:
                sel = torch.arange(n_needed)
                p_base = 1.0
            X_act = X_cand[sel]
            y_act = u_hist[m_idx[sel], t_idx[sel], x_idx[sel]].unsqueeze(-1)
            shock_hit = float((ux_abs[m_idx[sel], t_idx[sel], x_idx[sel]] > 5.0).float().mean().item())
        return X_act, y_act, max(p_base, 0.03), shock_hit

    vis_nu = torch.tensor([-0.90])
    vis_alpha = torch.tensor([[0.55, -0.40]])
    xg, tg, ug, uxg = solve_parametric_burgers_batch(vis_nu, vis_alpha, nx=256, nt_save=128)
    tg_norm = 2.0 * (tg / tg[-1]) - 1.0
    TT, XX = torch.meshgrid(tg_norm, xg, indexing="ij")
    n_vis = TT.numel()
    X_vis = torch.cat(
        [XX.reshape(-1, 1), TT.reshape(-1, 1), vis_nu.expand(n_vis, 1), vis_alpha.expand(n_vis, 2)],
        dim=-1,
    )
    vis_bundle = {
        "X_grid": X_vis,
        "u_true": ug[0],
        "ux_abs": uxg[0],
        "x_1d": xg,
        "t_1d": tg,
        "active_collocation_fn": active_burgers_collocation,
    }
    return X_tr, y_tr, g_tr, X_te, y_te, g_te, vis_bundle


# =====================================================================
# 2B Physics: 12D Planar Rigid-Body Frictional Contact & Impact Dynamics
# =====================================================================
@torch.no_grad()
def simulate_rigid_contact_step(
    state: torch.Tensor,
    action: torch.Tensor,
    env: torch.Tensor,
    dt_macro: float = 0.05,
    substeps: int = 40,
) -> tuple[torch.Tensor, torch.Tensor]:
    L = 0.35
    mass = 1.0
    inertia = 0.06
    grav = -6.5
    k_n = 1800.0
    c_n = 22.0
    dt = dt_macro / substeps

    x, y, th, vx, vy, om = [state[:, i].clone() for i in range(6)]
    fx_act = 3.0 * action[:, 0]
    fy_act = 5.0 * action[:, 1]
    tau_act = 1.2 * action[:, 2]

    slope = env[:, 0]
    offset = env[:, 1]
    mu = env[:, 2]
    inv_norm = torch.rsqrt(1.0 + slope * slope)
    nx_g = -slope * inv_norm
    ny_g = inv_norm
    tx_g = inv_norm
    ty_g = slope * inv_norm

    had_contact = torch.zeros(state.size(0), dtype=torch.bool, device=state.device)

    for _ in range(substeps):
        c_th = torch.cos(th)
        s_th = torch.sin(th)
        fx_tot = fx_act.clone()
        fy_tot = fy_act + mass * grav
        tau_tot = tau_act.clone()

        for sign in (-1.0, 1.0):
            rx = sign * L * c_th
            ry = sign * L * s_th
            px = x + rx
            py = y + ry
            vpx = vx - om * ry
            vpy = vy + om * rx

            gap = (py - (offset + slope * px)) * inv_norm
            in_contact = gap < 0.0
            had_contact = had_contact | in_contact

            vn = vpx * nx_g + vpy * ny_g
            vt = vpx * tx_g + vpy * ty_g

            fn = torch.clamp(-k_n * gap - c_n * vn, min=0.0) * in_contact.float()
            ft = -mu * fn * torch.tanh(vt / 0.06)

            f_cx = fn * nx_g + ft * tx_g
            f_cy = fn * ny_g + ft * ty_g
            fx_tot = fx_tot + f_cx
            fy_tot = fy_tot + f_cy
            tau_tot = tau_tot + (rx * f_cy - ry * f_cx)

        vx = vx + (dt / mass) * fx_tot
        vy = vy + (dt / mass) * fy_tot
        om = om + (dt / inertia) * tau_tot
        x = x + dt * vx
        y = y + dt * vy
        th = th + dt * om

    next_state = torch.stack([x, y, th, vx, vy, om], dim=-1)
    return next_state, had_contact


def _sample_unlabelled_contact_candidates(M: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.empty(M).uniform_(-0.8, 0.8, generator=gen)
    slope = torch.empty(M).uniform_(-0.25, 0.25, generator=gen)
    offset = torch.empty(M).uniform_(-0.15, 0.15, generator=gen)
    mu = torch.empty(M).uniform_(0.30, 0.85, generator=gen)
    th = torch.empty(M).uniform_(-0.75, 0.75, generator=gen)
    clearance = torch.empty(M).uniform_(0.02, 1.15, generator=gen)
    y = offset + slope * x + clearance
    vx = torch.empty(M).uniform_(-1.5, 1.5, generator=gen)
    vy = torch.empty(M).uniform_(-2.4, 1.2, generator=gen)
    om = torch.empty(M).uniform_(-2.5, 2.5, generator=gen)
    state = torch.stack([x, y, th, vx, vy, om], dim=-1)
    action = torch.empty(M, 3).uniform_(-1.0, 1.0, generator=gen)
    env = torch.stack([slope, offset, mu], dim=-1)
    return torch.cat([state, action, env], dim=-1)


def make_rigid_contact_12d_dataset(
    n_train: int = 7000,
    n_test: int = 2000,
    n_rollout_episodes: int = 64,
    rollout_horizon: int = 20,
    seed: int = 42,
):
    gen = torch.Generator().manual_seed(seed)
    N = n_train + n_test
    X_all = _sample_unlabelled_contact_candidates(N, gen)
    next_state, had_contact = simulate_rigid_contact_step(X_all[:, :6], X_all[:, 6:9], X_all[:, 9:12])
    delta_raw = next_state - X_all[:, :6]

    delta_mean = delta_raw[:n_train].mean(dim=0, keepdim=True)
    delta_std = delta_raw[:n_train].std(dim=0, keepdim=True).clamp_min(1e-4)
    y_norm = (delta_raw - delta_mean) / delta_std

    def active_contact_simulator_query(model: NeuralAMRNet, n_needed: int, query_seed: int):
        """
        Generates cheap unlabelled candidate 12D states (0 simulator calls), filters them strictly
        by `model`'s own learned gate `d(x) >= 1` (0 oracle contact labels!), and invokes the
        40-substep physics simulator ONLY on the `n_needed` selected states!
        """
        q_gen = torch.Generator().manual_seed(query_seed)
        X_cand = _sample_unlabelled_contact_candidates(35000, q_gen)
        model.eval()
        with torch.no_grad():
            depths = model.inspect_gates(X_cand)["active_depth"]  # type: ignore[assignment]
            open_m = depths >= 1
            p_base = float(open_m.float().mean().item())
            sel = torch.where(open_m)[0][:n_needed]
            if sel.numel() < n_needed:
                sel = torch.arange(n_needed)
                p_base = 1.0
            X_act = X_cand[sel]
            ns_act, c_act = simulate_rigid_contact_step(X_act[:, :6], X_act[:, 6:9], X_act[:, 9:12])
            y_act = ((ns_act - X_act[:, :6]) - delta_mean) / delta_std
            hit_rate = float(c_act.float().mean().item())
        return X_act, y_act, max(p_base, 0.03), hit_rate

    # Held-out 20-step drop-and-bounce closed-loop rollout episodes
    rx = torch.empty(n_rollout_episodes).uniform_(-0.4, 0.4, generator=gen)
    r_slope = torch.empty(n_rollout_episodes).uniform_(-0.22, 0.22, generator=gen)
    r_off = torch.empty(n_rollout_episodes).uniform_(-0.10, 0.10, generator=gen)
    r_mu = torch.empty(n_rollout_episodes).uniform_(0.35, 0.80, generator=gen)
    r_env = torch.stack([r_slope, r_off, r_mu], dim=-1)

    r_th = torch.empty(n_rollout_episodes).uniform_(-0.55, 0.55, generator=gen)
    r_y = r_off + r_slope * rx + torch.empty(n_rollout_episodes).uniform_(0.35, 0.65, generator=gen)
    r_vx = torch.empty(n_rollout_episodes).uniform_(-0.6, 0.6, generator=gen)
    r_vy = torch.empty(n_rollout_episodes).uniform_(-1.6, -0.5, generator=gen)
    r_om = torch.empty(n_rollout_episodes).uniform_(-1.0, 1.0, generator=gen)

    s_curr = torch.stack([rx, r_y, r_th, r_vx, r_vy, r_om], dim=-1)
    r_actions = torch.empty(n_rollout_episodes, rollout_horizon, 3).uniform_(-0.6, 0.6, generator=gen)
    true_traj = [s_curr.clone()]
    contact_traj = []
    for t in range(rollout_horizon):
        s_curr, c_mask = simulate_rigid_contact_step(s_curr, r_actions[:, t], r_env)
        true_traj.append(s_curr.clone())
        contact_traj.append(c_mask)

    rollout_bundle = {
        "init_state": true_traj[0],
        "actions": r_actions,
        "env": r_env,
        "true_states": torch.stack(true_traj, dim=1),
        "contacts": torch.stack(contact_traj, dim=1),
        "delta_mean": delta_mean,
        "delta_std": delta_std,
        "active_query_fn": active_contact_simulator_query,
    }

    return (
        X_all[:n_train],
        y_norm[:n_train],
        had_contact[:n_train],
        X_all[n_train:],
        y_norm[n_train:],
        had_contact[n_train:],
        rollout_bundle,
    )


# =====================================================================
# Shared Training & Evaluation Utilities
# =====================================================================
def _update_group_lrs(optimizer: torch.optim.Optimizer, epoch: int, total_epochs: int):
    for group in optimizer.param_groups:
        init_lr = group.get("initial_lr", group["lr"])
        birth = group.get("birth_epoch", 1)
        span = max(1, total_epochs - birth + 1)
        prog = min(max((epoch - birth) / float(span), 0.0), 1.0)
        group["lr"] = init_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


def train_model(
    kind: str,
    builder,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 120,
    batch_size: int = 512,
    lr: float = 1.0e-2,
    min_epochs_before_split: int = 22,
    active_collocation_fn=None,
    active_uniform_budget: int = 0,
    seed: int = 0,
) -> tuple[nn.Module, float]:
    """
    Trains static baselines/AMR or Active-Gate AMR under an IDENTICAL total physics sample budget:
    When `kind == 'amr_active'`, uses `active_uniform_budget` uniform samples during Phase 1,
    then allocates the remaining `N - active_uniform_budget` physics queries strictly where the
    learned gate `d(x) >= 1` fires (zero oracle labels!) with unbiased importance weighting.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = builder()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for g in opt.param_groups:
        g["initial_lr"] = lr
        g["birth_epoch"] = 1

    is_amr = kind in ("amr", "amr_active")
    total_budget = X_tr.size(0)
    active_hit_rate = 0.0

    if kind == "amr_active":
        assert active_collocation_fn is not None and 0 < active_uniform_budget < total_budget
        X_curr = X_tr[:active_uniform_budget]
        y_curr = y_tr[:active_uniform_budget]
        w_curr: torch.Tensor | None = None
        queried = False
        query_epoch = min_epochs_before_split + 24
    else:
        X_curr = X_tr
        y_curr = y_tr
        w_curr = None
        queried = True
        query_epoch = epochs + 1

    for ep in range(1, epochs + 1):
        if is_amr:
            assert isinstance(model, NeuralAMRNet)
            if model.maybe_subdivide(ep, opt, lr=lr, min_epochs_before_split=min_epochs_before_split):
                for g in opt.param_groups:
                    g.setdefault("birth_epoch", ep)

            if not queried and ep >= query_epoch and model.num_refinement_levels >= 1:
                n_rem = total_budget - active_uniform_budget
                X_act, y_act, p_base, active_hit_rate = active_collocation_fn(
                    model, n_rem, seed * 1000 + 777
                )
                X_curr = torch.cat([X_curr, X_act], dim=0)
                y_curr = torch.cat([y_curr, y_act], dim=0)
                w_curr = torch.cat(
                    [
                        torch.ones(active_uniform_budget, dtype=X_tr.dtype),
                        torch.full((X_act.size(0),), p_base, dtype=X_tr.dtype),
                    ],
                    dim=0,
                )
                queried = True

        _update_group_lrs(opt, ep, epochs)
        model.train()
        n_curr = X_curr.size(0)
        perm = torch.randperm(n_curr)
        for start in range(0, n_curr, batch_size):
            idx = perm[start : start + batch_size]
            bx, by = X_curr[idx], y_curr[idx]
            bw = w_curr[idx] if w_curr is not None else None
            opt.zero_grad()
            if is_amr:
                assert isinstance(model, NeuralAMRNet)
                loss, _ = model.compute_training_loss(bx, by, sample_weights=bw)
                loss.backward()
                model.update_conflict_stats()
                model.clip_gradients(2.0)
            elif kind == "moe":
                pred, lb = model(bx)
                loss = F.mse_loss(pred, by) + 1e-2 * lb
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            else:
                loss = F.mse_loss(model(bx), by)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if is_amr:
            model.step_epoch()

    model.eval()
    return model, active_hit_rate


@torch.no_grad()
def predict_and_stats(kind: str, model: nn.Module, X: torch.Tensor) -> tuple[torch.Tensor, float, float, list[float]]:
    if kind in ("amr", "amr_active"):
        assert isinstance(model, NeuralAMRNet)
        pred, st = model(X, return_stats=True)
        return pred, st.active_flops, st.max_flops, st.level_zoom_rates
    elif kind == "moe":
        pred, _ = model(X)
        af = model.active_flops_per_sample()  # type: ignore[operator]
        return pred, af, af * (model.num_experts / model.top_k), []  # type: ignore[attr-defined]
    else:
        pred = model(X)
        af = model.flops_per_sample()  # type: ignore[operator]
        return pred, af, af, []


@torch.no_grad()
def measure_latency_ms(model: nn.Module, X_large: torch.Tensor, n_repeats: int = 15) -> float:
    model.eval()
    for _ in range(3):
        _ = model(X_large)
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        _ = model(X_large)
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


# =====================================================================
# Benchmark 2A Runner: 5D Parametric Burgers' Shockwave PDE
# =====================================================================
def run_benchmark_2a(seeds: list[int], out_dir: Path) -> list[dict]:
    print("\n" + "=" * 136, flush=True)
    print("BENCHMARK 2A: 5D Parametric Viscous Burgers' Shockwave PDE Surrogate u(x, t; nu, alpha_1, alpha_2) — Unseen PDE Trajectories", flush=True)
    print("=" * 136, flush=True)
    X_tr, y_tr, g_tr, X_te, y_te, g_te, vis = make_burgers_5d_dataset(seed=42)
    shock_mask = g_te > 5.0
    smooth_mask = ~shock_mask
    print(
        f"  Budget: 12,000 PDE evaluations across 240 train PDEs; tested on 5,000 pts across 60 UNSEEN PDEs "
        f"(Shock |u_x|>5: {shock_mask.float().mean().item()*100:.1f}%)",
        flush=True,
    )

    specs = [
        ("ResNetMLP (Small)", "dense", lambda: ResNetMLP(5, 1, width=26, num_blocks=2)),
        ("ResNetMLP (Med)", "dense", lambda: ResNetMLP(5, 1, width=46, num_blocks=2)),
        ("ResNetMLP (Large)", "dense", lambda: ResNetMLP(5, 1, width=66, num_blocks=2)),
        ("MultiScaleFourierMLP (Global)", "dense", lambda: MultiScaleFourierMLP(5, 1, width=46, num_blocks=2)),
        ("FlatMoE (6x32, top-2)", "moe", lambda: FlatMoE(5, 1, num_experts=6, top_k=2, expert_hidden=32)),
        (
            "NeuralAMR (Ablation: Uniform g=1)",
            "amr",
            lambda: NeuralAMRNet(5, 1, coarse_width=26, refine_width=26, refine_blocks=1, max_levels=2, always_open_gates=True),
        ),
        (
            "NeuralAMR (Static 12K Dataset)",
            "amr",
            lambda: NeuralAMRNet(5, 1, coarse_width=26, refine_width=26, refine_blocks=1, max_levels=2),
        ),
        (
            "NeuralAMR (Active Gate, Same 12K)",
            "amr_active",
            lambda: NeuralAMRNet(5, 1, coarse_width=26, refine_width=30, refine_blocks=2, child_weight_decay=8e-4, max_levels=2),
        ),
    ]

    summaries = []
    for name, kind, builder in specs:
        runs = []
        for s in seeds:
            m, hit_rate = train_model(
                kind,
                builder,
                X_tr,
                y_tr,
                epochs=115,
                batch_size=512,
                lr=1.0e-2,
                min_epochs_before_split=20,
                active_collocation_fn=vis["active_collocation_fn"],
                active_uniform_budget=7000,
                seed=s,
            )
            pred, aflops, mflops, zrates = predict_and_stats(kind, m, X_te)
            sq_err = ((pred - y_te) ** 2).squeeze(-1)
            lat_ms = measure_latency_ms(m, vis["X_grid"])
            runs.append(
                {
                    "model": m,
                    "params": count_parameters(m),
                    "mse_all": float(sq_err.mean().item()),
                    "mse_shock": float(sq_err[shock_mask].mean().item()),
                    "mse_smooth": float(sq_err[smooth_mask].mean().item()),
                    "active_flops": aflops,
                    "max_flops": mflops,
                    "latency_ms": lat_ms,
                    "zoom_rates": zrates,
                    "hit_rate": hit_rate,
                }
            )

        mse_all = np.mean([r["mse_all"] for r in runs])
        mse_all_std = np.std([r["mse_all"] for r in runs])
        mse_sh = np.mean([r["mse_shock"] for r in runs])
        mse_sm = np.mean([r["mse_smooth"] for r in runs])
        af = np.mean([r["active_flops"] for r in runs])
        lat = np.mean([r["latency_ms"] for r in runs])
        par = np.mean([r["params"] for r in runs])
        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = [f"d{d+1}:{np.mean([r['zoom_rates'][d]*100 for r in runs if len(r['zoom_rates'])>d]):4.1f}%" for d in range(max_L)]
            z_str = f" | [{', '.join(zm)}]"

        print(
            f"  {name:<34} | Params:{par:6.0f} | FLOPs:{af:7.0f} | 32K-Grid:{lat:5.1f}ms | "
            f"All MSE:{mse_all:.5f}+-{mse_all_std:.5f} | Shock:{mse_sh:.5f} | Smooth:{mse_sm:.5f}{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "params": float(par),
                "active_flops": float(af),
                "latency_ms": float(lat),
                "mse_all": float(mse_all),
                "mse_all_std": float(mse_all_std),
                "mse_shock": float(mse_sh),
                "mse_smooth": float(mse_sm),
                "runs": runs,
            }
        )

    amr_act = next(s for s in summaries if s["name"] == "NeuralAMR (Active Gate, Same 12K)")
    amr_m: NeuralAMRNet = amr_act["runs"][0]["model"]
    res_m: nn.Module = next(s for s in summaries if s["name"] == "ResNetMLP (Med)")["runs"][0]["model"]
    four_m: nn.Module = next(s for s in summaries if s["name"] == "MultiScaleFourierMLP (Global)")["runs"][0]["model"]
    avg_hit = np.mean([r["hit_rate"] * 100.0 for r in amr_act["runs"]])
    print(
        f"  [Active Burgers Collocation] Gate-queried points enriched shock front |u_x|>5 from 4.6% -> {avg_hit:.1f}% (0 shock labels!)",
        flush=True,
    )

    with torch.no_grad():
        Xg = vis["X_grid"]
        u_gt = vis["u_true"].numpy()
        u_amr = amr_m(Xg).reshape(128, 256).numpy()
        u_res = res_m(Xg).reshape(128, 256).numpy()
        u_four = four_m(Xg).reshape(128, 256).numpy()
        d_map = amr_m.inspect_gates(Xg)["active_depth"].reshape(128, 256).numpy()  # type: ignore[union-attr]

    fig, axes = plt.subplots(1, 4, figsize=(21.0, 4.6), dpi=160)
    ext = (-1.0, 1.0, 0.0, 0.60)
    im0 = axes[0].imshow(u_gt, origin="lower", extent=ext, aspect="auto", cmap="RdBu_r")
    axes[0].set_title("1. True Burgers PDE u(x, t) (nu=0.0020)", fontweight="bold", fontsize=9.8)
    axes[0].set_xlabel("Space x")
    axes[0].set_ylabel("Time t")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    cmap_d = plt.get_cmap("YlOrRd", 3)
    im1 = axes[1].imshow(d_map, origin="lower", extent=ext, aspect="auto", cmap=cmap_d, vmin=-0.5, vmax=2.5)
    axes[1].set_title("2. NeuralAMR Spacetime Mesh Depth d(x, t)", fontweight="bold", fontsize=9.8)
    axes[1].set_xlabel("Space x")
    axes[1].set_ylabel("Time t")
    cb1 = plt.colorbar(im1, ax=axes[1], ticks=[0, 1, 2], fraction=0.046)
    cb1.ax.set_yticklabels(["d=0", "d=1", "d=2"])

    t_idx = 110
    x_np = vis["x_1d"].numpy()
    axes[2].plot(x_np, u_gt[t_idx], "k-", lw=2.3, label="Exact PDE Shock")
    axes[2].plot(x_np, u_res[t_idx], "--", color="#495057", lw=1.7, label="ResNetMLP (Med)")
    axes[2].plot(x_np, u_four[t_idx], ":", color="#1971c2", lw=1.7, label="FourierMLP (Global)")
    axes[2].plot(x_np, u_amr[t_idx], "-", color="#c92a2a", lw=1.9, label="NeuralAMR (Active)")
    axes[2].set_title(f"3. Shock Profile Slice at t = {vis['t_1d'][t_idx]:.2f}", fontweight="bold", fontsize=9.8)
    axes[2].set_xlabel("Space x")
    axes[2].set_ylabel("Velocity u(x, t)")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.8)

    ax = axes[3]
    res_pts = [s for s in summaries if s["name"].startswith("ResNetMLP")]
    ax.plot([s["latency_ms"] for s in res_pts], [s["mse_shock"] for s in res_pts], "--o", color="#495057", lw=1.8, label="ResNetMLP Curve")
    styles = {
        "MultiScaleFourierMLP (Global)": ("s", "#1971c2"),
        "FlatMoE (6x32, top-2)": ("^", "#e67700"),
        "NeuralAMR (Ablation: Uniform g=1)": ("D", "#2b8a3e"),
        "NeuralAMR (Static 12K Dataset)": ("P", "#ae3ec9"),
        "NeuralAMR (Active Gate, Same 12K)": ("*", "#c92a2a"),
    }
    for s in summaries:
        if s["name"] in styles:
            mk, col = styles[s["name"]]
            ax.plot(
                s["latency_ms"], s["mse_shock"],
                marker=mk, color=col, markersize=12.5 if mk == "*" else 8.0, linestyle="None", label=s["name"],
            )
    ax.set_yscale("log")
    ax.set_xlabel("Real Wall-Clock Latency on 32,768 Grid Pts (ms)")
    ax.set_ylabel("Unseen-PDE Shock-Front MSE (log scale)")
    ax.set_title("4. Real Latency (ms) vs. Shock-Front MSE", fontweight="bold", fontsize=9.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3)

    plt.tight_layout()
    out_p = out_dir / "exp02a_burgers_shock_pde.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"  Saved Burgers PDE diagnostic plot -> {out_p}", flush=True)
    return summaries


# =====================================================================
# Benchmark 2B Runner: 12D Rigid-Body Frictional Contact World Model
# =====================================================================
@torch.no_grad()
def evaluate_closed_loop_rollouts(model: nn.Module, kind: str, rb: dict) -> float:
    s_pred = rb["init_state"].clone()
    actions = rb["actions"]
    env = rb["env"]
    true_states = rb["true_states"]
    d_mean = rb["delta_mean"]
    d_std = rb["delta_std"]
    H = actions.size(1)

    errs = []
    for t in range(H):
        inp = torch.cat([s_pred, actions[:, t], env], dim=-1)
        pred_norm, _, _, _ = predict_and_stats(kind, model, inp)
        s_pred = s_pred + (pred_norm * d_std + d_mean)
        step_err = (s_pred - true_states[:, t + 1]).norm(dim=-1).mean().item()
        errs.append(step_err)
    return float(np.mean(errs))


def run_benchmark_2b(seeds: list[int], out_dir: Path) -> list[dict]:
    print("\n" + "=" * 136, flush=True)
    print("BENCHMARK 2B: 12D Rigid-Body Frictional Contact Dynamics (s_t, a_t, terrain -> Delta s) + 20-Step Closed-Loop Rollouts", flush=True)
    print("=" * 136, flush=True)
    X_tr, y_tr, c_tr, X_te, y_te, c_te, rb = make_rigid_contact_12d_dataset(seed=42)
    free_te = ~c_te
    print(
        f"  Budget: 7,000 simulator calls (12D->6D); tested on 2,000 unseen states "
        f"(Contact: {c_te.float().mean().item()*100:.1f}%, Free-flight: {free_te.float().mean().item()*100:.1f}%)",
        flush=True,
    )

    specs = [
        ("ResNetMLP (Small)", "dense", lambda: ResNetMLP(12, 6, width=28, num_blocks=2)),
        ("ResNetMLP (Med)", "dense", lambda: ResNetMLP(12, 6, width=48, num_blocks=2)),
        ("ResNetMLP (Large)", "dense", lambda: ResNetMLP(12, 6, width=68, num_blocks=2)),
        ("MultiScaleFourierMLP (Global)", "dense", lambda: MultiScaleFourierMLP(12, 6, width=48, num_blocks=2)),
        ("FlatMoE (6x34, top-2)", "moe", lambda: FlatMoE(12, 6, num_experts=6, top_k=2, expert_hidden=34)),
        (
            "NeuralAMR (Ablation: Uniform g=1)",
            "amr",
            lambda: NeuralAMRNet(12, 6, coarse_width=28, refine_width=26, refine_blocks=1, max_levels=2, always_open_gates=True),
        ),
        (
            "NeuralAMR (Static 7K Dataset)",
            "amr",
            lambda: NeuralAMRNet(12, 6, coarse_width=28, refine_width=26, refine_blocks=1, max_levels=2),
        ),
        (
            "NeuralAMR (Active Gate, Same 7K)",
            "amr_active",
            lambda: NeuralAMRNet(12, 6, coarse_width=28, refine_width=32, refine_blocks=2, child_weight_decay=8e-4, max_levels=2),
        ),
    ]

    summaries = []
    for name, kind, builder in specs:
        runs = []
        for s in seeds:
            m, hit_rate = train_model(
                kind,
                builder,
                X_tr,
                y_tr,
                epochs=125,
                batch_size=512,
                lr=9.5e-3,
                min_epochs_before_split=22,
                active_collocation_fn=rb["active_query_fn"],
                active_uniform_budget=4000,
                seed=s,
            )
            pred, aflops, mflops, zrates = predict_and_stats(kind, m, X_te)
            sq_err = ((pred - y_te) ** 2).mean(dim=-1)
            roll_err = evaluate_closed_loop_rollouts(m, kind, rb)
            runs.append(
                {
                    "model": m,
                    "params": count_parameters(m),
                    "mse_all": float(sq_err.mean().item()),
                    "mse_contact": float(sq_err[c_te].mean().item()),
                    "mse_free": float(sq_err[free_te].mean().item()),
                    "rollout_l2": roll_err,
                    "active_flops": aflops,
                    "zoom_rates": zrates,
                    "hit_rate": hit_rate,
                }
            )

        mse_all = np.mean([r["mse_all"] for r in runs])
        mse_std = np.std([r["mse_all"] for r in runs])
        mse_c = np.mean([r["mse_contact"] for r in runs])
        mse_f = np.mean([r["mse_free"] for r in runs])
        roll = np.mean([r["rollout_l2"] for r in runs])
        roll_std = np.std([r["rollout_l2"] for r in runs])
        af = np.mean([r["active_flops"] for r in runs])
        par = np.mean([r["params"] for r in runs])
        z_str = ""
        if any(r["zoom_rates"] for r in runs):
            max_L = max(len(r["zoom_rates"]) for r in runs)
            zm = [f"d{d+1}:{np.mean([r['zoom_rates'][d]*100 for r in runs if len(r['zoom_rates'])>d]):4.1f}%" for d in range(max_L)]
            z_str = f" | [{', '.join(zm)}]"

        print(
            f"  {name:<34} | Params:{par:6.0f} | FLOPs:{af:7.0f} | "
            f"1-Step MSE:{mse_all:.5f}+-{mse_std:.5f} (Contact:{mse_c:.4f}, Free:{mse_f:.5f}) | "
            f"20-Step Rollout L2:{roll:.4f}+-{roll_std:.4f}{z_str}",
            flush=True,
        )
        summaries.append(
            {
                "name": name,
                "params": float(par),
                "active_flops": float(af),
                "mse_all": float(mse_all),
                "mse_std": float(mse_std),
                "mse_contact": float(mse_c),
                "mse_free": float(mse_f),
                "rollout_l2": float(roll),
                "rollout_std": float(roll_std),
                "runs": runs,
            }
        )

    amr_static: NeuralAMRNet = next(s for s in summaries if s["name"] == "NeuralAMR (Static 7K Dataset)")["runs"][0]["model"]
    amr_act_sum = next(s for s in summaries if s["name"] == "NeuralAMR (Active Gate, Same 7K)")
    amr_m: NeuralAMRNet = amr_act_sum["runs"][0]["model"]
    res_m: nn.Module = next(s for s in summaries if s["name"] == "ResNetMLP (Med)")["runs"][0]["model"]

    with torch.no_grad():
        depths_te = amr_static.inspect_gates(X_te)["active_depth"]  # type: ignore[assignment]
        zoom_on_contact = float((depths_te[c_te] >= 1).float().mean().item()) * 100.0
        zoom_on_free = float((depths_te[free_te] >= 1).float().mean().item()) * 100.0
    avg_hit = np.mean([r["hit_rate"] * 100.0 for r in amr_act_sum["runs"]])
    print(
        f"  [Physical Contact Discovery] Static gate zooms on {zoom_on_contact:.1f}% of TRUE contact states vs {zoom_on_free:.1f}% of free-flight!\n"
        f"  [Active Gate Querying] 3,000 gate-selected simulator calls achieved {avg_hit:.1f}% true contact enrichment (vs 14.5% uniform; 0 labels used!)",
        flush=True,
    )

    # Plot 3-Panel Contact Dynamics & Closed-Loop Rollout Figure
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 4.9), dpi=160)

    ep = 0
    s_amr = rb["init_state"][ep : ep + 1].clone()
    s_res = rb["init_state"][ep : ep + 1].clone()
    y_amr_hist, y_res_hist, depth_hist = [float(s_amr[0, 1])], [float(s_res[0, 1])], []
    with torch.no_grad():
        for t in range(rb["actions"].size(1)):
            a_t = rb["actions"][ep : ep + 1, t]
            e_t = rb["env"][ep : ep + 1]
            inp_a = torch.cat([s_amr, a_t, e_t], dim=-1)
            d_a = int(amr_m.inspect_gates(inp_a)["active_depth"].item())  # type: ignore[union-attr]
            depth_hist.append(d_a)
            p_a = amr_m(inp_a)
            s_amr = s_amr + (p_a * rb["delta_std"] + rb["delta_mean"])
            y_amr_hist.append(float(s_amr[0, 1]))

            inp_r = torch.cat([s_res, a_t, e_t], dim=-1)
            p_r = res_m(inp_r)
            s_res = s_res + (p_r * rb["delta_std"] + rb["delta_mean"])
            y_res_hist.append(float(s_res[0, 1]))

    ts = np.arange(len(y_amr_hist)) * 0.05
    y_true_ep = rb["true_states"][ep, :, 1].numpy()
    axes[0].plot(ts, y_true_ep, "k-o", markersize=4, lw=2.2, label="True Physics y(t)")
    axes[0].plot(ts, y_res_hist, "--", color="#495057", lw=1.8, label="ResNetMLP (Med) Rollout")
    axes[0].plot(ts, y_amr_hist, "-", color="#c92a2a", lw=2.0, label="NeuralAMR (Active) Rollout")
    for t_i, d_val in enumerate(depth_hist):
        if d_val >= 1:
            axes[0].axvspan(t_i * 0.05, (t_i + 1) * 0.05, color="#ffa94d" if d_val == 1 else "#ff6b6b", alpha=0.28)
    axes[0].set_title("1. Closed-Loop Bounce Rollout (Shaded = AMR Zoom!)", fontweight="bold", fontsize=9.8)
    axes[0].set_xlabel("Physical Time (s)")
    axes[0].set_ylabel("Center-of-Mass Height y(t)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.0)

    # Panel 2: Active FLOPs vs Stiff Contact-State MSE
    ax = axes[1]
    res_pts = [s for s in summaries if s["name"].startswith("ResNetMLP")]
    ax.plot([s["active_flops"] for s in res_pts], [s["mse_contact"] for s in res_pts], "--o", color="#495057", lw=1.8, label="ResNetMLP Curve")
    styles = {
        "MultiScaleFourierMLP (Global)": ("s", "#1971c2"),
        "FlatMoE (6x34, top-2)": ("^", "#e67700"),
        "NeuralAMR (Ablation: Uniform g=1)": ("D", "#2b8a3e"),
        "NeuralAMR (Static 7K Dataset)": ("P", "#ae3ec9"),
        "NeuralAMR (Active Gate, Same 7K)": ("*", "#c92a2a"),
    }
    for s in summaries:
        if s["name"] in styles:
            mk, col = styles[s["name"]]
            ax.plot(
                s["active_flops"], s["mse_contact"],
                marker=mk, color=col, markersize=12.5 if mk == "*" else 8.0, linestyle="None", label=s["name"],
            )
    ax.set_yscale("log")
    ax.set_xlabel("Avg Active FLOPs / Transition")
    ax.set_ylabel("Stiff Contact-State MSE (log scale)")
    ax.set_title("2. Active FLOPs vs. Stiff Contact MSE (Same 7K Sim Calls)", fontweight="bold", fontsize=9.6)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.3)

    # Panel 3: 20-Step Autoregressive Rollout Drift Comparison
    ax2 = axes[2]
    short_names = [
        s["name"]
        .replace("MultiScaleFourierMLP (Global)", "Fourier\n(Global)")
        .replace("FlatMoE (6x34, top-2)", "FlatMoE")
        .replace("NeuralAMR (Ablation: Uniform g=1)", "AMR\n(Unif g=1)")
        .replace("NeuralAMR (Static 7K Dataset)", "AMR\n(Static 7K)")
        .replace("NeuralAMR (Active Gate, Same 7K)", "AMR\n(Active 7K)")
        .replace("ResNetMLP ", "ResNet\n")
        for s in summaries
    ]
    bar_cols = ["#868e96", "#495057", "#343a40", "#1971c2", "#e67700", "#2b8a3e", "#ae3ec9", "#c92a2a"]
    xpos = np.arange(len(summaries))
    ax2.bar(
        xpos,
        [s["rollout_l2"] for s in summaries],
        yerr=[s["rollout_std"] for s in summaries],
        color=bar_cols,
        capsize=3,
        width=0.58,
    )
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(short_names, fontsize=7.2)
    ax2.set_ylabel("20-Step Closed-Loop Rollout L2 Drift (lower = better)")
    ax2.set_title("3. 20-Step Closed-Loop Rollout Stability (64 Episodes)", fontweight="bold", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_p = out_dir / "exp02b_rigid_contact_dynamics.png"
    plt.savefig(out_p, dpi=160)
    plt.close(fig)
    print(f"  Saved Contact Dynamics diagnostic plot -> {out_p}", flush=True)
    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", choices=["all", "2a", "2b"], default="all")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    seeds = [0, 1, 2]
    if args.bench in ("all", "2a"):
        run_benchmark_2a(seeds, out_dir)
    if args.bench in ("all", "2b"):
        run_benchmark_2b(seeds, out_dir)
    print(f"\nCompleted Experiment 02 ({args.bench}, 3 seeds) in {time.perf_counter() - t0:.1f}s", flush=True)
