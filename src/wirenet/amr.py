"""
Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)
===================================================================
Starts with a compact coarse residual network (`CoarseTrunk`, depth d = 0) and dynamically
grows function-preserving, multi-scale localized refinement levels (`RefinementLevel`, d = 1, 2, ...)
ONLY when and where representational conflict + localized residual kurtosis demand it:

    y_L(x) = f_0(x) + sum_{d=1}^L (prod_{k=1}^d g_k(x, h_{k-1})) * Delta_f_d(x, h_{d-1})

Three core principles fixing naive neural subdivision:
  1. Exact Per-Sample Conflict + Kurtosis Trigger (`ConflictMonitor`):
     Subdivides only when within-batch sample gradients cancel out (`conflict_ratio >= 0.78`)
     AND residual error is localized/leptokurtic (`error_kurtosis >= 4.2`, vs 3.0 for Gaussian noise).
  2. Decoupled Multi-Resolution Supervision + Neural A-Posteriori Error Gating:
     Coarse levels optimize global accuracy independently (`sg(y_{d-1}), sg(h_{d-1})`), while each
     `LocalizedZoomGate` trains as a self-supervised a-posteriori error estimator predicting
     `P(e_{d-1}(x) > tau_refine * EMA(e_{d-1}) | x)`. Because `g_d = max(0, 2*sigmoid(z_d) - 1)`
     opens immediately on high-residual regions without waiting for `Delta_f_d` to converge first,
     it eliminates the gate/solver chicken-and-egg deadlock while shutting to exact `0.0` on smooth
     and homoscedastic-noise regions (`P(chi_1^2 > 1.35) = 0.245 < 0.5`).
  3. Multi-Scale Spectral Bandwidth + Exact Nested Skipping:
     Refinement level `d` pairs frequency-scaled sinusoidal wavelets (`omega_d = freq_base^d`)
     with smooth parent-context residual features and a zero-initialized readout (`0.0` loss jump).
     Samples with `g_d(x) == 0.0` exit early without evaluating `Delta_f_d` or any deeper gates/levels.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.conflict import ConflictMonitor, ConflictStats
from wirenet.gates import LocalizedZoomGate


@dataclass
class AMRStats:
    active_flops: float
    max_flops: float
    num_levels: int
    level_zoom_rates: list[float]
    avg_depth: float


class _PreNormResBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.1)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        z = F.silu(self.fc1(self.norm(h)))
        return h + self.fc2(z)


class CoarseTrunk(nn.Module):
    """Compact global Level-0 solver capturing low-frequency / smooth global structure."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 24, num_blocks: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks

        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([_PreNormResBlock(width) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class RefinementCore(nn.Module):
    """
    Multi-scale residual refinement module `Delta_f_d(x, h_{d-1})` at AMR level `d >= 1`.
    Combines three complementary non-saturating & oscillatory multi-scale bases:
      - Periodic wavelets `sin(omega_d * z)` for localized high-frequency waves/shocks,
      - Steepened unbounded hinges `SiLU(omega_d * z) / sqrt(omega_d)` for stiff unilateral contact kinks & shock cliffs,
      - Full half-width smooth context `SiLU(z)` for parent coupling and large-amplitude impulses.
    Initializes `proj_x` on `omega_d`-scaled channels proportional to `1 / (omega_d * sqrt(in_dim))`
    so initial pre-activations stay well-conditioned (`O(0.6)`) across all depths without phase-wrapping noise.
    Zero-initializes `head` so subdivision is 100% function-preserving at birth.
    """

    def __init__(
        self,
        in_dim: int,
        prev_width: int,
        out_dim: int,
        width: int = 28,
        num_blocks: int = 2,
        freq_scale: float = 2.5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.prev_width = prev_width
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks
        self.freq_scale = freq_scale
        self.inv_sqrt_freq = 1.0 / (freq_scale ** 0.5)

        self.wave_dim = width // 4
        self.kink_dim = width // 4
        self.ctx_dim = width - self.wave_dim - self.kink_dim
        self.steep_dim = self.wave_dim + self.kink_dim

        self.proj_h = nn.Linear(prev_width, width)
        self.proj_x = nn.Linear(in_dim, width, bias=False)

        nn.init.xavier_uniform_(self.proj_h.weight, gain=0.5)
        nn.init.zeros_(self.proj_h.bias)
        with torch.no_grad():
            steep_std = 0.65 / (freq_scale * (in_dim ** 0.5))
            self.proj_x.weight[: self.steep_dim].normal_(0.0, steep_std)
            nn.init.kaiming_uniform_(self.proj_x.weight[self.steep_dim :], a=0.1)

        self.blocks = nn.ModuleList([_PreNormResBlock(width) for _ in range(num_blocks)])
        self.norm_out = nn.LayerNorm(width)
        self.head = nn.Linear(width, out_dim)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.proj_h(h_prev) + self.proj_x(x)
        z_wave, z_kink, z_ctx = torch.split(z, [self.wave_dim, self.kink_dim, self.ctx_dim], dim=-1)
        h = torch.cat(
            [
                torch.sin(self.freq_scale * z_wave),
                F.silu(self.freq_scale * z_kink) * self.inv_sqrt_freq,
                F.silu(z_ctx),
            ],
            dim=-1,
        )
        for blk in self.blocks:
            h = blk(h)
        h_norm = self.norm_out(h)
        return self.head(h_norm), h_norm

    def flops_per_sample(self) -> float:
        flops = (
            2 * self.prev_width * self.width
            + 2 * self.in_dim * self.width
            + self.num_blocks * (4 * self.width * self.width)
            + 2 * self.width * self.out_dim
        )
        return float(flops)


class RefinementLevel(nn.Module):
    """Pairs a `LocalizedZoomGate` with a `RefinementCore` at AMR depth `d >= 1`."""

    def __init__(
        self,
        depth: int,
        in_dim: int,
        prev_width: int,
        out_dim: int,
        width: int = 28,
        num_blocks: int = 2,
        gate_hidden: int = 20,
        freq_scale: float = 2.5,
        always_open: bool = False,
        ramp_epochs: int = 10,
    ):
        super().__init__()
        self.depth = depth
        self.always_open = always_open
        self.ramp_epochs = max(1, ramp_epochs)
        self.epochs_trained = 0
        self.ema_parent_mse: float | None = None

        self.gate = (
            None
            if always_open
            else LocalizedZoomGate(
                in_dim=in_dim,
                feat_dim=prev_width,
                hidden_dim=gate_hidden,
                init_bias=0.5,
            )
        )
        self.core = RefinementCore(
            in_dim=in_dim,
            prev_width=prev_width,
            out_dim=out_dim,
            width=width,
            num_blocks=num_blocks,
            freq_scale=freq_scale,
        )

    @property
    def penalty_scale(self) -> float:
        if self.always_open:
            return 0.0
        return min(1.0, self.epochs_trained / float(self.ramp_epochs))

    def eval_gate(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.always_open or self.gate is None:
            ones = torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
            zeros = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
            return ones, zeros, 0.0
        g, logits = self.gate(x, h_prev)
        return g, logits, self.gate.flops_per_sample()


class NeuralAMRNet(nn.Module):
    """
    Self-Refining Neural Adaptive Mesh Network.

    Supports clean single-flag ablations:
      - `detach_coarse=True` (default): decoupled multi-resolution loss + a-posteriori error gating.
      - `always_open_gates=False` (default): conditional zoom gates skipping FLOPs when `g_d == 0`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        coarse_width: int = 24,
        coarse_blocks: int = 2,
        refine_width: int = 24,
        refine_blocks: int = 1,
        gate_hidden: int = 20,
        freq_base: float = 2.2,
        max_levels: int = 2,
        tau_refine: float = 1.65,
        alpha_cost: float = 0.25,
        child_weight_decay: float = 3e-3,
        ramp_epochs: int = 10,
        detach_coarse: bool = True,
        always_open_gates: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.coarse_width = coarse_width
        self.coarse_blocks = coarse_blocks
        self.refine_width = refine_width
        self.refine_blocks = refine_blocks
        self.gate_hidden = gate_hidden
        self.freq_base = freq_base
        self.max_levels = max_levels
        self.tau_refine = tau_refine
        self.alpha_cost = alpha_cost
        self.child_weight_decay = child_weight_decay
        self.ramp_epochs = ramp_epochs
        self.detach_coarse = detach_coarse
        self.always_open_gates = always_open_gates

        self.coarse = CoarseTrunk(in_dim, out_dim, width=coarse_width, num_blocks=coarse_blocks)
        self.levels = nn.ModuleList()

        self.conflict_monitor = ConflictMonitor(self.coarse)
        self._frontier_epochs: int = 0
        self._last_frontier_sq_err: torch.Tensor | None = None
        self.subdivision_log: list[dict] = []

    @property
    def num_refinement_levels(self) -> int:
        return len(self.levels)

    def step_epoch(self):
        self._frontier_epochs += 1
        for lvl in self.levels:
            lvl.epochs_trained += 1  # type: ignore[assignment]

    def max_possible_flops(self) -> float:
        flops = self.coarse.flops_per_sample()
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if lvl.gate is not None:
                flops += lvl.gate.flops_per_sample()
            flops += lvl.core.flops_per_sample()
        return flops

    @torch.no_grad()
    def subdivide(self, optimizer: torch.optim.Optimizer | None = None, lr: float | None = None) -> RefinementLevel | None:
        if len(self.levels) >= self.max_levels:
            return None

        new_depth = len(self.levels) + 1
        prev_w = self.coarse_width if len(self.levels) == 0 else self.refine_width
        device = self.coarse.in_proj.weight.device
        dtype = self.coarse.in_proj.weight.dtype

        lvl = RefinementLevel(
            depth=new_depth,
            in_dim=self.in_dim,
            prev_width=prev_w,
            out_dim=self.out_dim,
            width=self.refine_width,
            num_blocks=self.refine_blocks,
            gate_hidden=self.gate_hidden,
            freq_scale=self.freq_base ** new_depth,
            always_open=self.always_open_gates,
            ramp_epochs=self.ramp_epochs,
        ).to(device=device, dtype=dtype)

        self.levels.append(lvl)
        self.conflict_monitor.remove()
        self.conflict_monitor = ConflictMonitor(lvl.core)
        self._frontier_epochs = 0

        if optimizer is not None:
            base_group = optimizer.param_groups[0]
            group_lr = lr if lr is not None else base_group.get("initial_lr", base_group["lr"])
            base_wd = base_group.get("weight_decay", 1e-4)
            # Scale child core weight decay inversely with pocket sample density (p_d * N < N)
            core_wd = max(base_wd, self.child_weight_decay * (1.5 ** (new_depth - 1)))
            optimizer.add_param_group(
                {
                    "params": list(lvl.core.parameters()),
                    "lr": group_lr,
                    "initial_lr": group_lr,
                    "weight_decay": core_wd,
                }
            )
            if lvl.gate is not None:
                optimizer.add_param_group(
                    {
                        "params": list(lvl.gate.parameters()),
                        "lr": group_lr,
                        "initial_lr": group_lr,
                        "weight_decay": base_wd,
                    }
                )
        return lvl

    @torch.no_grad()
    def maybe_subdivide(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr: float | None = None,
        min_epochs_before_split: int = 24,
        min_conflict_ratio: float = 0.78,
        min_error_kurtosis: float = 4.2,
    ) -> bool:
        if len(self.levels) >= self.max_levels:
            return False
        if self._frontier_epochs < min_epochs_before_split:
            return False
        stats = self.conflict_monitor.stats()
        if stats.steps_recorded < 5:
            return False

        if stats.conflict_ratio >= min_conflict_ratio and stats.error_kurtosis >= min_error_kurtosis:
            lvl = self.subdivide(optimizer=optimizer, lr=lr)
            if lvl is not None:
                self.subdivision_log.append(
                    {
                        "epoch": epoch,
                        "new_depth": lvl.depth,
                        "conflict_ratio": round(stats.conflict_ratio, 4),
                        "error_kurtosis": round(stats.error_kurtosis, 2),
                    }
                )
                return True
        return False

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes multi-resolution AMR training objective.
        If `sample_weights` `(B,)` are provided (e.g., importance-sampling weights `w_IS = p_base / q`
        during Active AMR simulator collocation), coarse levels and error-indicator gates use
        `sample_weights` to preserve an unbiased estimate of the true marginal `p(x)`, while
        refinement cores use full pocket weights to maximize local resolution.
        """
        B = x.size(0)
        y_0, h_0 = self.coarse(x)
        err0_sq = ((y_0 - y) ** 2).mean(dim=-1)
        frontier_err_sq = err0_sq

        if sample_weights is not None:
            sw = sample_weights.reshape(-1).to(dtype=x.dtype, device=x.device)
            loss_0 = (sw * err0_sq).sum() / (sw.sum() + 1e-8)
        else:
            sw = None
            loss_0 = err0_sq.mean()

        if len(self.levels) == 0:
            self._last_frontier_sq_err = frontier_err_sq.detach()
            return loss_0, y_0

        if not self.detach_coarse:
            y_curr = y_0
            h_curr = h_0
            cum_g = torch.ones(B, 1, device=x.device, dtype=x.dtype)
            gate_penalties = torch.zeros((), device=x.device, dtype=x.dtype)
            base_scale = loss_0.detach()
            for lvl in self.levels:
                assert isinstance(lvl, RefinementLevel)
                g_d, z_d, _ = lvl.eval_gate(x, h_curr)
                dy_d, h_curr = lvl.core(x, h_curr)
                cum_g = cum_g * g_d
                y_curr = y_curr + cum_g * dy_d
                lam_d = self.alpha_cost * lvl.penalty_scale * base_scale
                open_pen = 0.85 * g_d + 0.15 * torch.sigmoid(z_d)
                gate_penalties = gate_penalties + lam_d * open_pen.mean()
            final_err_sq = ((y_curr - y) ** 2).mean(dim=-1)
            self._last_frontier_sq_err = final_err_sq.detach()
            return final_err_sq.mean() + gate_penalties, y_curr

        total_loss = loss_0
        y_curr = y_0
        h_curr = h_0
        active_idx = torch.arange(B, device=x.device)
        cum_g_act = torch.ones(B, 1, device=x.device, dtype=x.dtype)

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if active_idx.numel() == 0:
                break

            x_sub = x[active_idx]
            y_target_sub = y[active_idx]
            y_parent_sub = y_curr[active_idx].detach()
            h_parent_sub = h_curr.detach()
            g_parent_sub = cum_g_act.detach()
            sw_sub = sw[active_idx] if sw is not None else None

            parent_err_sq = ((y_parent_sub - y_target_sub) ** 2).mean(dim=-1)
            if sw_sub is not None:
                batch_parent_mse = float(((sw_sub * parent_err_sq).sum() / (sw_sub.sum() + 1e-8)).detach().item())
            else:
                batch_parent_mse = float(parent_err_sq.mean().detach().item())

            if self.training:
                if lvl.ema_parent_mse is None:
                    lvl.ema_parent_mse = batch_parent_mse
                else:
                    lvl.ema_parent_mse = 0.85 * lvl.ema_parent_mse + 0.15 * batch_parent_mse
            ref_mse = lvl.ema_parent_mse if lvl.ema_parent_mse is not None else batch_parent_mse

            g_d, z_d, _ = lvl.eval_gate(x_sub, h_parent_sub)

            if not lvl.always_open and lvl.gate is not None:
                err_target = (parent_err_sq > (self.tau_refine * ref_mse)).to(z_d.dtype)
                pos_w = torch.tensor(2.0, device=z_d.device, dtype=z_d.dtype)
                if sw_sub is not None:
                    bce_vec = F.binary_cross_entropy_with_logits(
                        z_d.squeeze(-1), err_target, pos_weight=pos_w, reduction="none"
                    )
                    gate_bce = (sw_sub * bce_vec).sum() / (sw_sub.sum() + 1e-8)
                else:
                    gate_bce = F.binary_cross_entropy_with_logits(
                        z_d.squeeze(-1), err_target, pos_weight=pos_w
                    )
                total_loss = total_loss + 0.25 * gate_bce
                train_mask = z_d.squeeze(-1) > -1.2
                sample_w = torch.sigmoid(z_d.detach().squeeze(-1))
            else:
                train_mask = torch.ones(x_sub.size(0), dtype=torch.bool, device=x.device)
                sample_w = torch.ones(x_sub.size(0), device=x.device, dtype=x.dtype)

            if not train_mask.any():
                frontier_err_sq = parent_err_sq
                active_idx = active_idx[:0]
                break

            tr_idx = active_idx[train_mask]
            x_tr_sub = x_sub[train_mask]
            h_tr_sub = h_parent_sub[train_mask]
            y_target_tr = y_target_sub[train_mask]
            y_parent_tr = y_parent_sub[train_mask]
            eff_g_tr = (g_parent_sub[train_mask] * g_d[train_mask]).detach()
            w_tr = sample_w[train_mask]

            dy_d, h_next_tr = lvl.core(x_tr_sub, h_tr_sub)
            target_res = y_target_tr - y_parent_tr

            core_loss = (w_tr * (((dy_d - target_res) ** 2).mean(dim=-1))).sum() / (w_tr.sum() + 1e-6)
            total_loss = total_loss + core_loss

            y_level_tr = y_parent_tr + eff_g_tr * dy_d
            y_next = y_curr.clone()
            y_next[tr_idx] = y_level_tr
            y_curr = y_next

            open_in_tr = g_d[train_mask].squeeze(-1) > 0.0
            if open_in_tr.any():
                frontier_err_sq = ((y_level_tr[open_in_tr] - y_target_tr[open_in_tr]) ** 2).mean(dim=-1)
                active_idx = tr_idx[open_in_tr]
                cum_g_act = eff_g_tr[open_in_tr]
                h_curr = h_next_tr[open_in_tr]
            else:
                frontier_err_sq = parent_err_sq
                active_idx = active_idx[:0]

        self._last_frontier_sq_err = frontier_err_sq.detach()
        return total_loss, y_curr

    def clip_gradients(self, max_norm: float = 2.0):
        """Clips each multi-resolution level independently so coarse shock gradients never starve child cores."""
        nn.utils.clip_grad_norm_(self.coarse.parameters(), max_norm)
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            nn.utils.clip_grad_norm_(lvl.core.parameters(), max_norm)
            if lvl.gate is not None:
                nn.utils.clip_grad_norm_(lvl.gate.parameters(), max_norm)

    @torch.no_grad()
    def update_conflict_stats(self) -> ConflictStats:
        stats = self.conflict_monitor.step(self._last_frontier_sq_err)
        self._last_frontier_sq_err = None
        return stats

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, AMRStats]:
        B = x.size(0)
        y_out, h_act = self.coarse(x)
        active_flops = self.coarse.flops_per_sample()

        active_idx = torch.arange(B, device=x.device)
        cum_g_act = torch.ones(B, 1, device=x.device, dtype=x.dtype)
        sample_depths = torch.zeros(B, device=x.device, dtype=torch.float32)
        zoom_rates: list[float] = []

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if active_idx.numel() == 0:
                zoom_rates.append(0.0)
                continue

            reach_frac = active_idx.numel() / float(B)
            g_d, _, gate_fl = lvl.eval_gate(x[active_idx], h_act)
            active_flops += reach_frac * gate_fl

            open_mask = g_d.squeeze(-1) > 0.0
            n_open = int(open_mask.sum().item())
            open_frac = n_open / float(B)
            zoom_rates.append(open_frac)

            if n_open == 0:
                active_idx = active_idx[:0]
                continue

            active_idx = active_idx[open_mask]
            cum_g_act = cum_g_act[open_mask] * g_d[open_mask]
            h_act = h_act[open_mask]

            dy_d, h_act = lvl.core(x[active_idx], h_act)
            active_flops += open_frac * lvl.core.flops_per_sample()
            y_out = y_out.clone() if self.training else y_out
            y_out[active_idx] = y_out[active_idx] + cum_g_act * dy_d
            sample_depths[active_idx] = float(lvl.depth)

        if not return_stats:
            return y_out

        return y_out, AMRStats(
            active_flops=active_flops,
            max_flops=self.max_possible_flops(),
            num_levels=len(self.levels),
            level_zoom_rates=zoom_rates,
            avg_depth=float(sample_depths.mean().item()),
        )

    @torch.no_grad()
    def inspect_gates(self, x: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        was_training = self.training
        self.eval()
        B = x.size(0)
        y_curr, h_curr = self.coarse(x)
        y_levels = [y_curr.clone()]
        raw_gates: list[torch.Tensor] = []
        eff_gates: list[torch.Tensor] = []
        cum_g = torch.ones(B, 1, device=x.device, dtype=x.dtype)
        active_mask = torch.ones(B, dtype=torch.bool, device=x.device)
        depths = torch.zeros(B, dtype=torch.long, device=x.device)

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            g_d, _, _ = lvl.eval_gate(x, h_curr)
            g_d_masked = g_d * active_mask.unsqueeze(-1).to(g_d.dtype)
            cum_g = cum_g * g_d_masked
            active_mask = active_mask & (g_d.squeeze(-1) > 0.0)
            depths[active_mask] = lvl.depth

            dy_d, h_curr = lvl.core(x, h_curr)
            y_curr = y_curr + cum_g * dy_d
            raw_gates.append(g_d_masked.squeeze(-1))
            eff_gates.append(cum_g.squeeze(-1))
            y_levels.append(y_curr.clone())

        if was_training:
            self.train()
        return {
            "y_levels": y_levels,
            "raw_gates": raw_gates,
            "effective_gates": eff_gates,
            "active_depth": depths,
        }
