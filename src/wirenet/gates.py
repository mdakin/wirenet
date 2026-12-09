"""
Localized Zoom Gate (Neural A-Posteriori Error Indicator)
=========================================================
Implements an input- and feature-conditioned gate `g_d(x, h_{d-1}) in [0, 1)` trained via
self-supervised error-indicator estimation (`P(e_{d-1}(x) > tau * mean_e | x)`):

  1. Exact Conditional Zero (`g(z) = clamp(2 * sigmoid(z) - 1, 0.0, 1.0)`):
     Whenever predicted high-error probability `sigmoid(z) <= 0.5` (`z <= 0.0`), `g(z) == 0.0`
     identically, enabling exact early exit that skips `Delta_f_d` and all deeper AMR levels.
     Note: On any homoscedastic Gaussian noise background (`chi_1^2`), `P(e > 1.35 * mean_e) = 0.245 < 0.5`,
     so the Bayes-optimal gate output is `0.0` everywhere on uniform noise.
  2. 2-Hidden-Layer Geometry:
     Uses two lightweight SiLU layers (`in -> H -> H -> 1`) so a single gate cleanly carves
     bounded pockets, disks, and curved oblique manifolds in `R^D` without hyperplane leakage.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizedZoomGate(nn.Module):
    """
    2-hidden-layer neural a-posteriori error gate producing `g = clamp(2 * sigmoid(z) - 1, 0, 1)`.
    """

    def __init__(
        self,
        in_dim: int,
        feat_dim: int,
        hidden_dim: int = 20,
        init_bias: float = 0.5,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.feat_dim = feat_dim
        self.total_in = in_dim + feat_dim
        self.hidden_dim = hidden_dim

        self.norm_h = nn.LayerNorm(feat_dim) if feat_dim > 0 else None
        self.fc1 = nn.Linear(self.total_in, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

        nn.init.kaiming_uniform_(self.fc1.weight, a=0.1)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.1)
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc3.weight, mean=0.0, std=0.05)
        nn.init.constant_(self.fc3.bias, init_bias)

    def logits(self, x: torch.Tensor, h_prev: torch.Tensor | None = None) -> torch.Tensor:
        if h_prev is not None and self.norm_h is not None:
            gate_in = torch.cat([x, self.norm_h(h_prev)], dim=-1)
        else:
            gate_in = x
        h = F.silu(self.fc1(gate_in))
        h = F.silu(self.fc2(h))
        return self.fc3(h)

    @staticmethod
    def gate_from_logits(z: torch.Tensor) -> torch.Tensor:
        # Exact 0.0 when z <= 0 (P <= 0.5); smooth collar on (0, 2.20); exact 1.0 on interior z >= 2.20
        return (2.5 * torch.sigmoid(z) - 1.25).clamp(0.0, 1.0)

    def forward(
        self, x: torch.Tensor, h_prev: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          - `g`: `(B, 1)` gate value in `[0, 1)` hitting exact `0.0` whenever `z <= 0.0`.
          - `z`: `(B, 1)` raw logits for a-posteriori error-indicator BCE supervision.
        """
        z = self.logits(x, h_prev)
        g = self.gate_from_logits(z)
        return g, z

    def flops_per_sample(self) -> float:
        return float(
            2 * self.total_in * self.hidden_dim
            + 2 * self.hidden_dim * self.hidden_dim
            + 2 * self.hidden_dim
        )
