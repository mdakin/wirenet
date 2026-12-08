import math
import torch
import torch.nn as nn


class HardConcreteGate(nn.Module):
    """
    Static structural L0 gate using the Hard-Concrete distribution (Louizos et al., 2018).
    Produces exact 0.0 and 1.0 values while remaining differentiable via reparameterization,
    with a closed-form expected L0 complexity penalty (no hardcoded pruning fractions).
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        init_prob: float = 0.85,
        beta: float = 2.0 / 3.0,
        gamma: float = -0.1,
        zeta: float = 1.1,
    ):
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.zeta = zeta
        # Initialize log_alpha so initial open probability matches init_prob
        init_prob = min(max(init_prob, 1e-3), 1.0 - 1e-3)
        init_val = math.log(init_prob / (1.0 - init_prob))
        self.log_alpha = nn.Parameter(torch.full(shape, init_val))
        self.noise_scale: float = 1.0

    def forward(self) -> torch.Tensor:
        if self.training and self.noise_scale > 0.0:
            u = torch.empty_like(self.log_alpha).uniform_(1e-6, 1.0 - 1e-6)
            noise = (torch.log(u) - torch.log1p(-u)) * self.noise_scale
            s = torch.sigmoid((noise + self.log_alpha) / self.beta)
        else:
            s = torch.sigmoid(self.log_alpha / self.beta) if self.noise_scale == 0.0 else torch.sigmoid(self.log_alpha)
        s_bar = s * (self.zeta - self.gamma) + self.gamma
        return s_bar.clamp(0.0, 1.0)

    def expected_l0(self) -> torch.Tensor:
        """Expected number of non-zero gates: sum P(z > 0)."""
        shift = self.beta * math.log(-self.gamma / self.zeta)
        return torch.sigmoid(self.log_alpha - shift).sum()


class ConditionalZoomGate(nn.Module):
    """
    Input-dependent Hard-Concrete gate g(x) in [0, 1] that decides per sample whether
    to descend into a subdivided child sub-network (zoom in) or skip it completely (g(x) == 0).
    Uses a tiny 2-layer MLP so it can carve localized regions in input/feature space
    (e.g., disks or pockets of high residual complexity).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 12,
        init_bias: float = 1.5,
        beta: float = 2.0 / 3.0,
        gamma: float = -0.1,
        zeta: float = 1.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.beta = beta
        self.gamma = gamma
        self.zeta = zeta
        self.noise_scale: float = 1.0
        self.warmup_epochs_left: int = 0

        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.fc2.bias, init_bias)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.silu(self.fc1(x)))  # (B, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            g: (B, 1) hard-concrete gate in [0, 1] (hits exact 0.0 on easy samples)
            open_prob: (B, 1) differentiable probability P(g(x) > 0) for compute penalty
        """
        if self.training and self.warmup_epochs_left > 0:
            # During child warmup, keep gate fully open with zero compute penalty so sub_dag learns first
            ones = torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
            zeros = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
            return ones, zeros

        log_alpha = self.logits(x)
        if self.training and self.noise_scale > 0.0:
            u = torch.empty_like(log_alpha).uniform_(1e-6, 1.0 - 1e-6)
            noise = (torch.log(u) - torch.log1p(-u)) * self.noise_scale
            s = torch.sigmoid((noise + log_alpha) / self.beta)
        else:
            s = torch.sigmoid(log_alpha)
        g = (s * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0)
        shift = self.beta * math.log(-self.gamma / self.zeta)
        open_prob = torch.sigmoid(log_alpha - shift)
        return g, open_prob

    def flops_per_sample(self) -> float:
        return float(2 * self.in_dim * self.hidden_dim + 2 * self.hidden_dim)
