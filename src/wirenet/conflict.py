"""
Exact Within-Batch Per-Sample Gradient Conflict & Residual Kurtosis Monitor
===========================================================================
Measures whether a module has hit a genuine localized representational bottleneck without
expensive per-sample backpropagation loops:

  1. Exact Per-Sample Gradient Directional Conflict (`conflict_ratio` in [0, 1]):
     For any per-sample feedforward linear layer `y_i = W x_i + b` evaluated on `B` samples,
     let `u_i = dL / dy_i` be the backpropagated output gradient. Because `W.grad = sum_i u_i x_i^T`
     is the sample-mean parameter gradient `g_bar` of `v_i = B * (u_i x_i^T, u_i)`, the exact
     per-sample squared gradient norm is:
         ||v_i||_2^2 = B^2 * ||u_i||_2^2 * (||x_i||_2^2 + 1_{bias})
     Hence the exact within-batch directional variance is:
         Var_batch(v) = (1 / B) * sum_{i=1}^B ||v_i||_2^2 - ||g_bar||_2^2 >= 0
     and the dimensionless cancellation fraction is:
         rho_conflict = 1 - ||g_bar||_2^2 / ((1 / B) * sum_i ||v_i||_2^2 + eps) in [0, 1].
     - Early coherent descent: samples agree on gradient direction -> `rho_conflict` is low.
     - Capacity bottleneck: opposing samples cancel out -> `rho_conflict -> 1.0`.

  2. Residual Error Kurtosis (`error_kurtosis = E[e^4] / (E[e^2])^2`):
     Separates *localized multi-scale pockets* from *uniform homoscedastic noise*:
     - Uniform Gaussian noise `N(0, sigma^2)` everywhere has universal kurtosis `kappa = 3.0`
       regardless of `sigma` or input dimension `D` (should NOT subdivide).
     - Localized sharp pocket covering fraction `p` of the manifold has `kappa ~ 1 / p >> 3.0`
       (triggers AMR subdivision).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ConflictStats:
    mean_grad_norm_sq: float
    mean_sample_grad_norm_sq: float
    conflict_variance: float
    conflict_ratio: float
    error_kurtosis: float
    steps_recorded: int


def compute_error_kurtosis(per_sample_sq_error: torch.Tensor, eps: float = 1e-12) -> float:
    """
    Computes standardized fourth moment `E[r^4] / (E[r^2])^2` from per-sample squared errors `r_i^2`.
    For homoscedastic 1D Gaussian residuals `r_i ~ N(0, sigma^2)`, this equals 3.0.
    For localized pockets occupying fraction `p` of the domain, this scales as `~ 1 / p >> 3.0`.
    """
    e2 = per_sample_sq_error.detach().float().reshape(-1)
    if e2.numel() < 4:
        return 1.0
    mean_e2 = float(e2.mean().item())
    if mean_e2 <= eps:
        return 1.0
    mean_e4 = float((e2 * e2).mean().item())
    return mean_e4 / (mean_e2 * mean_e2 + eps)


class ConflictMonitor:
    """
    Lightweight forward/backward hook monitor computing exact within-batch per-sample gradient
    conflict across all `nn.Linear` layers of a target module.
    """

    def __init__(self, module: nn.Module, ema_decay: float = 0.85):
        self.module = module
        self.ema_decay = ema_decay
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._act_sq: dict[nn.Linear, torch.Tensor] = {}
        self._batch_sample_energy: dict[nn.Linear, float] = {}
        self._linear_layers: list[nn.Linear] = []
        self._num_params: int = 0

        self.ema_mean_grad_sq: float = 0.0
        self.ema_sample_grad_sq: float = 0.0
        self.ema_kurtosis: float = 1.0
        self.steps: int = 0

        self._attach()

    def _attach(self):
        for mod in self.module.modules():
            if isinstance(mod, nn.Linear):
                self._linear_layers.append(mod)
                self._num_params += mod.weight.numel() + (mod.bias.numel() if mod.bias is not None else 0)
                h_fwd = mod.register_forward_hook(self._make_fwd_hook(mod))
                self._handles.append(h_fwd)

    def _make_fwd_hook(self, layer: nn.Linear):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor):
            if not _mod.training or not torch.is_grad_enabled() or not output.requires_grad:
                return
            x = inputs[0].detach()
            if x.dim() > 2:
                x = x.reshape(-1, x.size(-1))
            bias_term = 1.0 if layer.bias is not None else 0.0
            a_sq = (x * x).sum(dim=-1) + bias_term

            def _grad_hook(g_out: torch.Tensor):
                u = g_out.detach()
                if u.dim() > 2:
                    u = u.reshape(-1, u.size(-1))
                B = u.size(0)
                if B == 0 or a_sq.size(0) != B:
                    return
                u_sq = (u * u).sum(dim=-1)
                mean_sample_sq = float(B) * float((u_sq * a_sq).sum().item())
                self._batch_sample_energy[layer] = self._batch_sample_energy.get(layer, 0.0) + mean_sample_sq

            output.register_hook(_grad_hook)

        return _hook

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._batch_sample_energy.clear()

    @torch.no_grad()
    def step(self, per_sample_sq_error: torch.Tensor | None = None) -> ConflictStats:
        """
        Call right after `loss.backward()` and before `optimizer.step()`.
        Aggregates exact batch conflict across all tracked linear layers and updates EMAs.
        """
        batch_mean_grad_sq = 0.0
        batch_sample_grad_sq = 0.0

        for layer in self._linear_layers:
            if layer.weight.grad is not None:
                g_sq = float((layer.weight.grad * layer.weight.grad).sum().item())
                if layer.bias is not None and layer.bias.grad is not None:
                    g_sq += float((layer.bias.grad * layer.bias.grad).sum().item())
                batch_mean_grad_sq += g_sq
                batch_sample_grad_sq += self._batch_sample_energy.get(layer, g_sq)

        self._batch_sample_energy.clear()
        self._act_sq.clear()

        kurt = compute_error_kurtosis(per_sample_sq_error) if per_sample_sq_error is not None else 3.0

        if self.steps == 0:
            self.ema_mean_grad_sq = batch_mean_grad_sq
            self.ema_sample_grad_sq = batch_sample_grad_sq
            self.ema_kurtosis = kurt
        else:
            d = self.ema_decay
            self.ema_mean_grad_sq = d * self.ema_mean_grad_sq + (1.0 - d) * batch_mean_grad_sq
            self.ema_sample_grad_sq = d * self.ema_sample_grad_sq + (1.0 - d) * batch_sample_grad_sq
            self.ema_kurtosis = d * self.ema_kurtosis + (1.0 - d) * kurt

        self.steps += 1
        return self.stats()

    def stats(self) -> ConflictStats:
        var = max(0.0, self.ema_sample_grad_sq - self.ema_mean_grad_sq)
        ratio = 1.0 - (self.ema_mean_grad_sq / (self.ema_sample_grad_sq + 1e-12)) if self.ema_sample_grad_sq > 1e-12 else 0.0
        ratio = min(max(ratio, 0.0), 1.0)
        return ConflictStats(
            mean_grad_norm_sq=self.ema_mean_grad_sq,
            mean_sample_grad_norm_sq=self.ema_sample_grad_sq,
            conflict_variance=var / max(1, self._num_params),
            conflict_ratio=ratio,
            error_kurtosis=self.ema_kurtosis,
            steps_recorded=self.steps,
        )
