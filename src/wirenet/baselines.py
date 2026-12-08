"""
Strong Baselines for Evaluating Neural Adaptive Mesh Refinement
===============================================================
  1. `ResNetMLP`: Standard pre-norm residual stream across uniform width/depth scales.
  2. `MultiScaleFourierMLP`: Global high-frequency sinusoidal + smooth residual MLP (tests what
     happens when high-frequency capacity is applied *globally everywhere* instead of locally).
  3. `FlatMoE`: Standard top-k Mixture-of-Experts conditional compute with load-balancing loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ResNetMLP(nn.Module):
    """Standard pre-norm residual MLP with uniform depth and width."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 48, num_blocks: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks

        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for block in self.blocks:
            h = h + block(h)
        return self.out_proj(self.norm_out(h))

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class MultiScaleFourierMLP(nn.Module):
    """
    Global multi-frequency baseline: gives a uniform ResNetMLP the exact same multi-scale
    sinusoidal bank (`omega in {1, 2.5, 6.25}`) *everywhere* across 100% of samples.
    Tests whether localized AMR gating beats simply adding global high-frequency features.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 36,
        num_blocks: int = 2,
        freqs: tuple[float, ...] = (1.0, 2.5, 6.25),
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.num_blocks = num_blocks
        self.freqs = freqs

        n_per = width // (len(freqs) + 1)
        self.freq_projs = nn.ModuleList([nn.Linear(in_dim, n_per) for _ in freqs])
        rem = width - n_per * len(freqs)
        self.base_proj = nn.Linear(in_dim, rem)

        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, width),
                    nn.SiLU(),
                    nn.Linear(width, width),
                )
                for _ in range(num_blocks)
            ]
        )
        self.norm_out = nn.LayerNorm(width)
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [torch.sin(w * proj(x)) for w, proj in zip(self.freqs, self.freq_projs)]
        parts.append(F.silu(self.base_proj(x)))
        h = torch.cat(parts, dim=-1)
        for block in self.blocks:
            h = h + block(h)
        return self.out_proj(self.norm_out(h))

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class FlatMoE(nn.Module):
    """
    Standard flat top-k Mixture-of-Experts MLP (conditional compute with Switch load-balancing,
    which encourages *uniform* expert load rather than nested coarse-to-fine AMR localization).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int = 6,
        top_k: int = 2,
        expert_hidden: int = 28,
        expert_depth: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.expert_hidden = expert_hidden
        self.expert_depth = expert_depth

        self.router = nn.Linear(in_dim, num_experts)
        experts = []
        for _ in range(num_experts):
            layers: list[nn.Module] = [nn.Linear(in_dim, expert_hidden), nn.SiLU()]
            for _ in range(expert_depth - 1):
                layers.extend([nn.Linear(expert_hidden, expert_hidden), nn.SiLU()])
            layers.append(nn.Linear(expert_hidden, out_dim))
            experts.append(nn.Sequential(*layers))
        self.experts = nn.ModuleList(experts)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.router(x)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)

        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.out_dim)
        selected = torch.gather(expert_outs, dim=1, index=idx_exp)
        out = (selected * topk_weights.unsqueeze(-1)).sum(dim=1)

        importance = probs.mean(dim=0)
        load = torch.zeros_like(importance)
        load.scatter_add_(
            0,
            topk_idx.reshape(-1),
            torch.ones(topk_idx.numel(), device=x.device, dtype=x.dtype),
        )
        load = load / (x.size(0) * self.top_k)
        lb_loss = self.num_experts * (importance * load).sum()
        return out, lb_loss

    def active_flops_per_sample(self) -> float:
        router_flops = 2 * self.in_dim * self.num_experts
        per_expert = (
            2 * self.in_dim * self.expert_hidden
            + (self.expert_depth - 1) * 2 * self.expert_hidden * self.expert_hidden
            + 2 * self.expert_hidden * self.out_dim
        )
        return float(router_flops + self.top_k * per_expert)
