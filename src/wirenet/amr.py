"""
Manifold-Localized Neural Adaptive Mesh Refinement (`NeuralAMRNet`)
===================================================================
Starts with a compact coarse residual network (`CoarseTrunk`, depth d = 0) and dynamically
grows function-preserving, multi-scale localized refinement levels (`RefinementLevel`, d = 1, 2, ...)
ONLY when and where representational conflict + localized residual kurtosis demand it:

    y_L(x) = f_0(x) + sum_{d=1}^L (prod_{k=1}^d g_k(x, h_{k-1})) * Delta_f_d(x, h_{d-1})

Three core principles fixing naive neural subdivision:
  1. Exact Weighted Per-Sample Conflict + Multi-Output Kurtosis Trigger (`ConflictMonitor`):
     Subdivides only when within-batch sample gradients cancel out (`conflict_ratio >= 0.78`)
     AND residual error is localized/leptokurtic (`error_kurtosis >= 4.2`, vs universal `3.0`
     for homoscedastic Gaussian noise across any output dimension `K = out_dim >= 1`).
  2. Decoupled Multi-Resolution Supervision + C^2-Smooth Neural A-Posteriori Error Gating:
     Coarse levels optimize global accuracy independently (`sg(y_{d-1}), sg(h_{d-1})`), while each
     `LocalizedZoomGate` trains as a self-supervised a-posteriori error estimator predicting
     `P(e_{d-1}(x) > tau_eff * EMA(e_{d-1}) | x)` (`tau_refine = 1.65`, `pos_weight = 2.0`,
     `P(chi_1^2 > 1.65) = 0.199 < 1/3`). Using the quintic Hermite gate collar
     `g_d = psi_C2(clamp(2.5 * sigmoid(z_d) - 1.25, 0, 1))` guarantees exact `0.0` for `z_d <= 0`,
     exact `1.0` for `z_d >= ln(9)`, and continuous 1st & 2nd spatial derivatives everywhere.
     Note on collar residual target: `Delta_f_d` fits bounded `r_{d-1}` directly over a
     boundary-anchoring collar (`z_d > -1.2`) rather than `(r_{d-1} - g_d Delta_f_d)^2`,
     deliberately avoiding `1 / g_d` inverse-gate weight blowups where `0 < g_d << 1`.
  3. Subspace-Inherited 3-Way Multi-Scale Basis + Exact Nested Skipping:
     Refinement level `d` splits features into `1/4 sin(omega_d z)` periodic wavelets,
     `1/4 SiLU(omega_d z) / sqrt(omega_d)` steepened unilateral hinges, and `1/2 SiLU(z)` smooth
     context (`omega_d = freq_base^d`, default `freq_base = 2.2`), with a zero-initialized readout
     (`0.0` loss jump). Samples with `g_d(x) == 0.0` exit early without evaluating `Delta_f_d` or
     any deeper gates/levels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.conflict import ConflictMonitor, ConflictStats, effective_output_dim
from wirenet.gates import LocalizedZoomGate


@dataclass
class AMRStats:
    active_flops: float
    max_flops: float
    num_levels: int
    level_zoom_rates: list[float]
    avg_depth: float


def extend_lr_scheduler(
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    new_lrs: list[float],
) -> None:
    """
    Synchronizes a standard PyTorch `LRScheduler` after `optimizer.add_param_group(...)`
    so subsequent `scheduler.step()` calls do not fail on `base_lrs` length mismatches.
    """
    if not new_lrs:
        return
    scheduler.base_lrs.extend(new_lrs)
    if hasattr(scheduler, "_last_lr") and isinstance(scheduler._last_lr, list):
        scheduler._last_lr.extend(new_lrs)
    if hasattr(scheduler, "lr_lambdas") and isinstance(scheduler.lr_lambdas, list) and scheduler.lr_lambdas:
        scheduler.lr_lambdas.extend([scheduler.lr_lambdas[0]] * len(new_lrs))


def update_amr_cosine_lr(
    optimizer: torch.optim.Optimizer,
    epoch: int,
    total_epochs: int,
    min_lr_scale: float = 0.05,
) -> None:
    """
    Birth-epoch-aware cosine learning-rate schedule for dynamically growing `NeuralAMRNet`
    parameter groups: each spawned refinement level decays smoothly from `initial_lr` at its
    `birth_epoch` down to `min_lr_scale * initial_lr` at `total_epochs`.
    """
    for group in optimizer.param_groups:
        init_lr = float(group.get("initial_lr", group["lr"]))
        birth = int(group.get("birth_epoch", 1))
        span = max(1, total_epochs - birth + 1)
        prog = min(max((epoch - birth) / float(span), 0.0), 1.0)
        group["lr"] = init_lr * (min_lr_scale + (1.0 - min_lr_scale) * 0.5 * (1.0 + math.cos(math.pi * prog)))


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
      - `1/4` Periodic wavelets `sin(omega_d * z)` for localized high-frequency waves/shocks,
      - `1/4` Steepened unbounded hinges `SiLU(omega_d * z) / sqrt(omega_d)` for stiff unilateral contact kinks & shock cliffs,
      - `1/2` Smooth context `SiLU(z)` for parent coupling and large-amplitude impulses.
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
        freq_scale: float = 2.2,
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

    _epochs_trained_buf: torch.Tensor
    _ema_parent_mse_buf: torch.Tensor
    _has_ema_parent_mse_buf: torch.Tensor

    def __init__(
        self,
        depth: int,
        in_dim: int,
        prev_width: int,
        out_dim: int,
        width: int = 28,
        num_blocks: int = 2,
        gate_hidden: int = 20,
        freq_scale: float = 2.2,
        always_open: bool = False,
        ramp_epochs: int = 10,
    ):
        super().__init__()
        self.depth = depth
        self.always_open = always_open
        self.ramp_epochs = max(1, ramp_epochs)

        self.register_buffer("_epochs_trained_buf", torch.tensor(0, dtype=torch.long))
        self.register_buffer("_ema_parent_mse_buf", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("_has_ema_parent_mse_buf", torch.tensor(False, dtype=torch.bool))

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
    def epochs_trained(self) -> int:
        return int(self._epochs_trained_buf.item())

    @epochs_trained.setter
    def epochs_trained(self, val: int) -> None:
        self._epochs_trained_buf.fill_(int(val))

    @property
    def ema_parent_mse(self) -> float | None:
        if not bool(self._has_ema_parent_mse_buf.item()):
            return None
        return float(self._ema_parent_mse_buf.item())

    @ema_parent_mse.setter
    def ema_parent_mse(self, val: float | None) -> None:
        if val is None:
            self._has_ema_parent_mse_buf.fill_(False)
            self._ema_parent_mse_buf.zero_()
        else:
            self._has_ema_parent_mse_buf.fill_(True)
            self._ema_parent_mse_buf.fill_(float(val))

    @property
    def penalty_scale(self) -> float:
        if self.always_open:
            return 0.0
        return min(1.0, self.epochs_trained / float(self.ramp_epochs))

    def eval_gate(self, x: torch.Tensor, h_prev: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        if self.always_open or self.gate is None:
            out_shape = x.shape[:-1] + (1,)
            ones = torch.ones(out_shape, device=x.device, dtype=x.dtype)
            zeros = torch.zeros(out_shape, device=x.device, dtype=x.dtype)
            return ones, zeros, 0.0
        g, logits = self.gate(x, h_prev)
        return g, logits, self.gate.flops_per_sample()


class NeuralAMRNet(nn.Module):
    """
    Self-Refining Neural Adaptive Mesh Network.

    Supports orthogonal single-factor ablations:
      - `detach_coarse=True` (default): decouples parent trunk/features via stop-gradient `sg(.)`.
      - `gate_mode="error_indicator"` (default): self-supervised a-posteriori BCE error gating
        (vs. `"cost_penalized"` end-to-end L1/sigmoid gate penalty weighted by `alpha_cost`).
      - `always_open_gates=False` (default): conditional zoom gates skipping FLOPs when `g_d == 0`.
    """

    _frontier_epochs_buf: torch.Tensor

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
        gate_mode: str = "error_indicator",
    ):
        super().__init__()
        if gate_mode not in ("error_indicator", "cost_penalized"):
            raise ValueError(f"Unsupported gate_mode={gate_mode!r}; expected 'error_indicator' or 'cost_penalized'.")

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
        self.gate_mode = gate_mode

        self.coarse = CoarseTrunk(in_dim, out_dim, width=coarse_width, num_blocks=coarse_blocks)
        self.levels = nn.ModuleList()
        self.register_buffer("_frontier_epochs_buf", torch.tensor(0, dtype=torch.long))

        self.conflict_monitor = ConflictMonitor(self.coarse)
        self._last_frontier_sq_err: torch.Tensor | None = None
        self._last_frontier_weights: torch.Tensor | None = None
        self.subdivision_log: list[dict[str, Any]] = []

    @property
    def _frontier_epochs(self) -> int:
        return int(self._frontier_epochs_buf.item())

    @_frontier_epochs.setter
    def _frontier_epochs(self, val: int) -> None:
        self._frontier_epochs_buf.fill_(int(val))

    @property
    def num_refinement_levels(self) -> int:
        return len(self.levels)

    def step_epoch(self):
        self._frontier_epochs_buf.add_(1)
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            lvl._epochs_trained_buf.add_(1)

    def max_possible_flops(self) -> float:
        flops = self.coarse.flops_per_sample()
        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if lvl.gate is not None:
                flops += lvl.gate.flops_per_sample()
            flops += lvl.core.flops_per_sample()
        return flops

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        lvl_prefix = f"{prefix}levels."
        max_idx = -1
        for k in state_dict:
            if k.startswith(lvl_prefix):
                idx_str = k[len(lvl_prefix) :].split(".", 1)[0]
                if idx_str.isdigit():
                    max_idx = max(max_idx, int(idx_str))

        target_levels = max_idx + 1
        if target_levels > self.max_levels:
            self.max_levels = target_levels

        while len(self.levels) < target_levels:
            self.subdivide()

        if len(self.levels) > target_levels:
            while len(self.levels) > target_levels:
                del self.levels[-1]
            self.conflict_monitor.remove()
            frontier_mod: nn.Module = self.coarse if len(self.levels) == 0 else self.levels[-1].core  # type: ignore[assignment]
            self.conflict_monitor = ConflictMonitor(frontier_mod)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    @torch.no_grad()
    def subdivide(
        self,
        optimizer: torch.optim.Optimizer | None = None,
        lr: float | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        birth_epoch: int | None = None,
    ) -> RefinementLevel | None:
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
            group_lr = float(lr if lr is not None else base_group.get("initial_lr", base_group["lr"]))
            base_wd = float(base_group.get("weight_decay", 1e-4))
            core_wd = max(base_wd, self.child_weight_decay * (1.5 ** (new_depth - 1)))
            b_ep = int(birth_epoch if birth_epoch is not None else 1)

            new_lrs: list[float] = []
            optimizer.add_param_group(
                {
                    "params": list(lvl.core.parameters()),
                    "lr": group_lr,
                    "initial_lr": group_lr,
                    "weight_decay": core_wd,
                    "birth_epoch": b_ep,
                }
            )
            new_lrs.append(group_lr)
            if lvl.gate is not None:
                optimizer.add_param_group(
                    {
                        "params": list(lvl.gate.parameters()),
                        "lr": group_lr,
                        "initial_lr": group_lr,
                        "weight_decay": base_wd,
                        "birth_epoch": b_ep,
                    }
                )
                new_lrs.append(group_lr)

            if scheduler is not None:
                extend_lr_scheduler(scheduler, new_lrs)

        return lvl

    @torch.no_grad()
    def maybe_subdivide(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        lr: float | None = None,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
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
            lvl = self.subdivide(optimizer=optimizer, lr=lr, scheduler=scheduler, birth_epoch=epoch)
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
        Computes multi-resolution AMR training objective on inputs `x` of shape `(..., in_dim)`
        and targets `y` of shape `(..., out_dim)`.
        If `sample_weights` `(...,)` are provided (e.g., Multiple Importance Sampling balance-heuristic
        weights during Active AMR collocation), coarse levels and error-indicator gates use
        `sample_weights` to preserve an unbiased estimate of the true marginal `p(x)`, while
        refinement cores optimize full local pocket resolution.
        """
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        y_flat = y.reshape(-1, self.out_dim)
        B = x_flat.size(0)

        if sample_weights is not None:
            sw = sample_weights.reshape(-1).to(dtype=x_flat.dtype, device=x_flat.device)
            if sw.numel() != B:
                raise ValueError(f"sample_weights has {sw.numel()} elements, expected {B}.")
        else:
            sw = None

        if len(self.levels) == 0:
            self.conflict_monitor.prepare_batch(sw)

        y_0, h_0 = self.coarse(x_flat)
        err0_ch = (y_0 - y_flat) ** 2
        err0_sq = err0_ch.mean(dim=-1)

        if sw is not None:
            loss_0 = (sw * err0_sq).sum() / (sw.sum() + 1e-8)
        else:
            loss_0 = err0_sq.mean()

        if len(self.levels) == 0:
            self._last_frontier_sq_err = err0_ch.detach()
            self._last_frontier_weights = sw.detach() if sw is not None else None
            return loss_0, y_0.reshape(*lead_shape, self.out_dim)

        if self.gate_mode == "cost_penalized":
            y_curr = y_0
            h_curr = h_0
            cum_g = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
            active_m = torch.ones(B, dtype=torch.bool, device=x_flat.device)
            gate_penalties = torch.zeros((), device=x_flat.device, dtype=x_flat.dtype)
            base_scale = loss_0.detach()
            self.conflict_monitor.prepare_batch(sw)

            for lvl in self.levels:
                assert isinstance(lvl, RefinementLevel)
                h_in = h_curr.detach() if self.detach_coarse else h_curr
                g_d, z_d, _ = lvl.eval_gate(x_flat, h_in)
                dy_d, h_curr = lvl.core(x_flat, h_in)
                cum_g = cum_g * g_d
                y_curr = (y_curr.detach() if self.detach_coarse else y_curr) + cum_g * dy_d
                lam_d = self.alpha_cost * lvl.penalty_scale * base_scale
                open_pen = (0.85 * g_d + 0.15 * torch.sigmoid(z_d)).squeeze(-1)
                if active_m.any():
                    if sw is not None:
                        sw_act = sw[active_m]
                        pen_val = (sw_act * open_pen[active_m]).sum() / (sw_act.sum() + 1e-8)
                    else:
                        pen_val = open_pen[active_m].mean()
                    gate_penalties = gate_penalties + lam_d * pen_val
                active_m = active_m & (g_d.squeeze(-1) > 0.0)

            final_err_ch = (y_curr - y_flat) ** 2
            final_err_sq = final_err_ch.mean(dim=-1)
            final_mse = (sw * final_err_sq).sum() / (sw.sum() + 1e-8) if sw is not None else final_err_sq.mean()
            total_cost_loss = (loss_0 + final_mse if self.detach_coarse else final_mse) + gate_penalties
            self._last_frontier_sq_err = final_err_ch.detach()
            self._last_frontier_weights = sw.detach() if sw is not None else None
            return total_cost_loss, y_curr.reshape(*lead_shape, self.out_dim)

        total_loss = loss_0
        y_curr = y_0
        h_curr = h_0
        active_idx = torch.arange(B, device=x_flat.device)
        cum_g_act = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        frontier_err_ch = err0_ch
        frontier_w = sw
        frontier_lvl = self.levels[-1]
        reached_frontier = False

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            if active_idx.numel() == 0:
                break

            x_sub = x_flat[active_idx]
            y_target_sub = y_flat[active_idx]
            y_parent_sub = y_curr[active_idx].detach() if self.detach_coarse else y_curr[active_idx]
            h_parent_sub = h_curr.detach() if self.detach_coarse else h_curr
            g_parent_sub = cum_g_act.detach()
            sw_sub = sw[active_idx] if sw is not None else None

            parent_err_ch_det = (y_parent_sub.detach() - y_target_sub) ** 2
            parent_err_sq_det = parent_err_ch_det.mean(dim=-1)
            if sw_sub is not None:
                batch_parent_mse = float(((sw_sub * parent_err_sq_det).sum() / (sw_sub.sum() + 1e-8)).item())
            else:
                batch_parent_mse = float(parent_err_sq_det.mean().item())

            if self.training:
                prev_ema = lvl.ema_parent_mse
                if prev_ema is None:
                    lvl.ema_parent_mse = batch_parent_mse
                else:
                    lvl.ema_parent_mse = 0.85 * prev_ema + 0.15 * batch_parent_mse
            ref_mse = lvl.ema_parent_mse if lvl.ema_parent_mse is not None else batch_parent_mse

            g_d, z_d, _ = lvl.eval_gate(x_sub, h_parent_sub.detach())

            if not lvl.always_open and lvl.gate is not None:
                k_eff = effective_output_dim(parent_err_ch_det, sample_weights=sw_sub)
                tau_eff = 1.0 + (self.tau_refine - 1.0) / math.sqrt(k_eff)
                err_target = (parent_err_sq_det > (tau_eff * ref_mse)).to(z_d.dtype)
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
                train_mask = torch.ones(x_sub.size(0), dtype=torch.bool, device=x_flat.device)
                sample_w = torch.ones(x_sub.size(0), device=x_flat.device, dtype=x_flat.dtype)

            if not train_mask.any():
                frontier_err_ch = parent_err_ch_det
                frontier_w = sw_sub
                active_idx = active_idx[:0]
                break

            tr_idx = active_idx[train_mask]
            x_tr_sub = x_sub[train_mask]
            h_tr_sub = h_parent_sub[train_mask]
            y_target_tr = y_target_sub[train_mask]
            y_parent_tr = y_parent_sub[train_mask]
            eff_g_tr = (g_parent_sub[train_mask] * g_d[train_mask]).detach()
            w_tr = sample_w[train_mask]

            if lvl is frontier_lvl:
                self.conflict_monitor.prepare_batch(w_tr)
                reached_frontier = True

            dy_d, h_next_tr = lvl.core(x_tr_sub, h_tr_sub)
            target_res = y_target_tr - y_parent_tr
            g_loc = g_d[train_mask].detach()
            open_f = (g_loc > 0.0).to(dy_d.dtype)

            # Tikhonov-damped collar objective:
            # Optimal dy_d* = [g / (g^2 + lam*(1-g)^2)] * r_{d-1}, eliminating (1 - g) collar attenuation
            # on active pockets while vanishing smoothly to 0 as g -> 0 (zero 1/g blowup).
            lam_collar = 0.10
            fit_sq = (open_f * ((g_loc * dy_d - target_res) ** 2)).mean(dim=-1)
            damp_sq = (lam_collar * ((1.0 - g_loc) ** 2) * (dy_d ** 2)).mean(dim=-1)
            core_loss = (w_tr * (fit_sq + damp_sq)).sum() / (w_tr.sum() + 1e-6)
            total_loss = total_loss + core_loss

            y_level_tr = y_parent_tr + eff_g_tr * dy_d
            y_next = y_curr.clone()
            y_next[tr_idx] = y_level_tr
            y_curr = y_next

            open_in_tr = g_d[train_mask].squeeze(-1) > 0.0
            if open_in_tr.any():
                frontier_err_ch = (y_level_tr[open_in_tr] - y_target_tr[open_in_tr]) ** 2
                frontier_w = sw_sub[train_mask][open_in_tr] if sw_sub is not None else None
                active_idx = tr_idx[open_in_tr]
                cum_g_act = eff_g_tr[open_in_tr]
                h_curr = h_next_tr[open_in_tr]
            else:
                frontier_err_ch = parent_err_ch_det
                frontier_w = sw_sub
                active_idx = active_idx[:0]

        if not reached_frontier:
            self.conflict_monitor.prepare_batch(None)

        self._last_frontier_sq_err = frontier_err_ch.detach()
        self._last_frontier_weights = frontier_w.detach() if frontier_w is not None else None
        return total_loss, y_curr.reshape(*lead_shape, self.out_dim)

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
        stats = self.conflict_monitor.step(
            self._last_frontier_sq_err,
            sample_weights=self._last_frontier_weights,
        )
        self._last_frontier_sq_err = None
        self._last_frontier_weights = None
        return stats

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, AMRStats]:
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        B = x_flat.size(0)

        y_out, h_act = self.coarse(x_flat)
        if len(self.levels) == 0 and not return_stats:
            return y_out.reshape(*lead_shape, self.out_dim)

        active_flops = self.coarse.flops_per_sample()
        active_idx = torch.arange(B, device=x_flat.device)
        cum_g_act = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        sample_depths = torch.zeros(B, device=x_flat.device, dtype=torch.float32) if return_stats else None
        zoom_rates: list[float] = []

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            n_reach = active_idx.numel()
            if n_reach == 0:
                if return_stats:
                    zoom_rates.append(0.0)
                continue

            g_d, _, gate_fl = lvl.eval_gate(x_flat[active_idx], h_act)
            if return_stats:
                active_flops += (n_reach / float(B)) * gate_fl

            open_mask = g_d.squeeze(-1) > 0.0
            active_idx = active_idx[open_mask]
            n_open = active_idx.numel()
            if return_stats:
                zoom_rates.append(n_open / float(B))

            if n_open == 0:
                continue

            cum_g_act = cum_g_act[open_mask] * g_d[open_mask]
            h_act = h_act[open_mask]

            dy_d, h_act = lvl.core(x_flat[active_idx], h_act)
            y_out = y_out.clone() if (self.training or torch.is_grad_enabled()) else y_out
            y_out[active_idx] = y_out[active_idx] + cum_g_act * dy_d

            if return_stats:
                active_flops += (n_open / float(B)) * lvl.core.flops_per_sample()
                assert sample_depths is not None
                sample_depths[active_idx] = float(lvl.depth)

        y_reshaped = y_out.reshape(*lead_shape, self.out_dim)
        if not return_stats:
            return y_reshaped

        assert sample_depths is not None
        return y_reshaped, AMRStats(
            active_flops=active_flops,
            max_flops=self.max_possible_flops(),
            num_levels=len(self.levels),
            level_zoom_rates=zoom_rates,
            avg_depth=float(sample_depths.mean().item()) if B > 0 else 0.0,
        )

    @torch.no_grad()
    def inspect_gates(self, x: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        was_training = self.training
        self.eval()
        lead_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_dim)
        B = x_flat.size(0)

        y_curr, h_curr = self.coarse(x_flat)
        y_levels = [y_curr.reshape(*lead_shape, self.out_dim).clone()]
        raw_gates: list[torch.Tensor] = []
        eff_gates: list[torch.Tensor] = []
        cum_g = torch.ones(B, 1, device=x_flat.device, dtype=x_flat.dtype)
        active_mask = torch.ones(B, dtype=torch.bool, device=x_flat.device)
        depths = torch.zeros(B, dtype=torch.long, device=x_flat.device)

        for lvl in self.levels:
            assert isinstance(lvl, RefinementLevel)
            g_d, _, _ = lvl.eval_gate(x_flat, h_curr)
            g_d_masked = g_d * active_mask.unsqueeze(-1).to(g_d.dtype)
            cum_g = cum_g * g_d_masked
            active_mask = active_mask & (g_d.squeeze(-1) > 0.0)
            depths[active_mask] = lvl.depth

            dy_d, h_curr = lvl.core(x_flat, h_curr)
            y_curr = y_curr + cum_g * dy_d
            raw_gates.append(g_d_masked.squeeze(-1).reshape(*lead_shape))
            eff_gates.append(cum_g.squeeze(-1).reshape(*lead_shape))
            y_levels.append(y_curr.reshape(*lead_shape, self.out_dim).clone())

        if was_training:
            self.train()
        return {
            "y_levels": y_levels,
            "raw_gates": raw_gates,
            "effective_gates": eff_gates,
            "active_depth": depths.reshape(*lead_shape),
        }
