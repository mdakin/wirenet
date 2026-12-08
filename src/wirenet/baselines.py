import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.gates import HardConcreteGate


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class ResNetMLP(nn.Module):
    """Standard pre-norm residual MLP with uniform depth and width."""

    def __init__(self, in_dim: int, out_dim: int, width: int = 48, num_blocks: int = 4):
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
        self.out_proj = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for block in self.blocks:
            h = h + block(h)
        return self.out_proj(h)

    def flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.width + 2 * self.width * self.out_dim
        flops += self.num_blocks * (4 * self.width * self.width)
        return float(flops)


class DenseNetMLP(nn.Module):
    """
    Dense cross-layer skip MLP: every layer receives the concatenation of the
    input and all previous layer outputs (`[x, h_0, ..., h_{l-1}] -> h_l`),
    and the readout sees all concatenated features.
    """

    def __init__(self, in_dim: int, out_dim: int, growth_rate: int = 16, num_layers: int = 5):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.growth_rate = growth_rate
        self.num_layers = num_layers

        self.layers = nn.ModuleList()
        curr_dim = in_dim
        for _ in range(num_layers):
            self.layers.append(nn.Linear(curr_dim, growth_rate))
            curr_dim += growth_rate
        self.out_proj = nn.Linear(curr_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for layer in self.layers:
            h = F.silu(layer(torch.cat(feats, dim=-1)))
            feats.append(h)
        return self.out_proj(torch.cat(feats, dim=-1))

    def flops_per_sample(self) -> float:
        flops = 0
        curr_dim = self.in_dim
        for _ in range(self.num_layers):
            flops += 2 * curr_dim * self.growth_rate
            curr_dim += self.growth_rate
        flops += 2 * curr_dim * self.out_dim
        return float(flops)


class GatedResNetMLP(nn.Module):
    """
    Strong baseline for noisy/distractor inputs:
    Standard ResNetMLP preceded by learnable Hard-Concrete L0 gates on input groups/features.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 48,
        num_blocks: int = 4,
        num_groups: int | None = None,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_groups = num_groups if num_groups is not None else in_dim
        if in_dim % self.num_groups != 0:
            raise ValueError("in_dim must be divisible by num_groups")
        self.group_dim = in_dim // self.num_groups
        self.input_gate = HardConcreteGate((self.num_groups,), init_prob=0.85)
        self.backbone = ResNetMLP(in_dim=in_dim, out_dim=out_dim, width=width, num_blocks=num_blocks)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.input_gate()  # (G,)
        mask = z.repeat_interleave(self.group_dim).unsqueeze(0)
        return self.backbone(x * mask), self.input_gate.expected_l0()

    def active_flops_per_sample(self) -> float:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            n_active_groups = int((self.input_gate() > 0.0).sum().item())
        if was_training:
            self.train()
        active_in = n_active_groups * self.group_dim
        flops = 2 * active_in * self.backbone.width + 2 * self.backbone.width * self.backbone.out_dim
        flops += self.backbone.num_blocks * (4 * self.backbone.width * self.backbone.width)
        return float(flops)


class FlatMoE(nn.Module):
    """
    Standard flat top-k Mixture-of-Experts MLP (conditional compute WITHOUT hierarchical
    fractal subdivision or cross-layer DAG skips).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_experts: int = 6,
        top_k: int = 2,
        expert_hidden: int = 32,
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
        logits = self.router(x)  # (B, E)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)  # (B, k)
        topk_weights = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-8)

        # Compute all experts cleanly for small E, then gather top-k
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)  # (B, E, out_dim)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.out_dim)
        selected = torch.gather(expert_outs, dim=1, index=idx_exp)  # (B, k, out_dim)
        out = (selected * topk_weights.unsqueeze(-1)).sum(dim=1)

        # Standard Switch-Transformer load-balancing auxiliary loss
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
