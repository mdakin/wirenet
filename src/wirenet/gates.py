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


class NoveltyEnvelope(nn.Module):
    """
    Lightweight frozen familiarity/novelty envelope for zero-replay continual subdivision.
    Fits K cluster prototypes (centroids + per-cluster radii) on the activations observed
    during the task that a node just mastered. At inference time:
      - In-distribution (familiar) activations -> novelty score near 0.0 (keeps child SubDAG closed)
      - Out-of-distribution (novel task) activations -> novelty score near 1.0 (opens child SubDAG)
    Requires zero raw replay data (only K * (d + 1) floats).
    """

    def __init__(
        self,
        in_dim: int,
        num_prototypes: int = 12,
        lo_quantile: float = 0.85,
        margin_scale: float = 1.6,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_prototypes = num_prototypes
        self.lo_quantile = lo_quantile
        self.margin_scale = margin_scale

        self.register_buffer("centroids", torch.zeros(num_prototypes, in_dim))
        self.register_buffer("inv_var", torch.ones(num_prototypes))
        self.register_buffer("tau_lo", torch.tensor(1.0))
        self.register_buffer("tau_hi", torch.tensor(2.0))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, activations: torch.Tensor, n_iters: int = 15):
        """Fits K-means prototypes and distance thresholds on (N, d) frozen activations."""
        x = activations.detach().float()
        N, d = x.shape
        K = min(self.num_prototypes, max(1, N))

        # Deterministic farthest-first / k-means++ style seeding for stable prototypes
        centroids = torch.empty(K, d, device=x.device, dtype=x.dtype)
        centroids[0] = x[0]
        for k in range(1, K):
            dists = torch.cdist(x, centroids[:k]).min(dim=1).values
            centroids[k] = x[dists.argmax()]

        for _ in range(n_iters):
            dists = torch.cdist(x, centroids)  # (N, K)
            assign = dists.argmin(dim=1)
            for k in range(K):
                mask = assign == k
                if mask.any():
                    centroids[k] = x[mask].mean(dim=0)

        dists_sq = torch.cdist(x, centroids).pow(2)
        min_d2, assign = dists_sq.min(dim=1)
        global_var = float(min_d2.mean().item()) + 1e-4

        inv_var = torch.full((self.num_prototypes,), 1.0 / global_var, device=x.device, dtype=x.dtype)
        full_centroids = torch.zeros(self.num_prototypes, d, device=x.device, dtype=x.dtype)
        full_centroids[:K] = centroids
        if K < self.num_prototypes:
            full_centroids[K:] = centroids[0]
        for k in range(K):
            mask = assign == k
            if int(mask.sum().item()) >= 3:
                c_var = float(min_d2[mask].mean().item()) + 0.1 * global_var
                inv_var[k] = 1.0 / c_var

        norm_d2 = (dists_sq * inv_var[:K].unsqueeze(0)).min(dim=1).values
        q_lo = float(torch.quantile(norm_d2, self.lo_quantile).item())
        q_hi = max(q_lo * self.margin_scale, q_lo + 0.5)

        self.centroids.copy_(full_centroids)
        self.inv_var.copy_(inv_var)
        self.tau_lo.fill_(q_lo)
        self.tau_hi.fill_(q_hi)
        self.fitted.fill_(True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns novelty mask m(x) in [0, 1] of shape (B, 1)."""
        if not bool(self.fitted.item()):
            return torch.ones(x.size(0), 1, device=x.device, dtype=x.dtype)
        dists_sq = torch.cdist(x.float(), self.centroids).pow(2)  # (B, K)
        norm_d2 = (dists_sq * self.inv_var.unsqueeze(0)).min(dim=1, keepdim=True).values
        denom = (self.tau_hi - self.tau_lo).clamp_min(1e-4)
        mask = ((norm_d2 - self.tau_lo) / denom).clamp(0.0, 1.0)
        return mask.to(dtype=x.dtype)

    def flops_per_sample(self) -> float:
        return float(3 * self.num_prototypes * self.in_dim)

