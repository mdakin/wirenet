from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.gates import ConditionalZoomGate, NoveltyEnvelope

if TYPE_CHECKING:
    from wirenet.dag import WireDAG


@dataclass
class NodeStats:
    active_flops: float
    total_flops: float
    l0_topo: torch.Tensor
    zoom_cost: torch.Tensor
    zoom_rates: dict[str, float]


class FractalNode(nn.Module):
    """
    Recursive compute node for WireNet:
      - At depth 0 (leaf): a lightweight micro-MLP `coarse_net(x)` (`in_dim -> hidden_dim -> out_dim`).
      - When subdivided (depth >= 1): NON-DESTRUCTIVE function-preserving residual refinement:
            y(x) = coarse_net(x) + (m_novel(x) * g(x)) * sub_dag(x)
        where `sub_dag` is itself a full `WireDAG` of child `FractalNode`s (which can subdivide
        recursively to depth 2, 3, ...) initialized to output exact 0.0 so subdivision never shocks
        the loss, `g(x) in [0, 1]` is a learned conditional zoom gate, and `m_novel(x) in [0, 1]`
        is an optional frozen `NoveltyEnvelope` that keeps familiar prior-task inputs out of `sub_dag`.

    Tracks gradient conflict: Var(g) = E[||g||^2] - ||E[g]||^2 across training steps so we
    subdivide nodes that have hit a genuine representational bottleneck (conflicting updates
    from different samples), rather than nodes that are simply still descending smoothly.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        depth: int = 0,
        child_nodes: int = 3,
        child_state_dim: int | None = None,
        child_hidden_dim: int | None = None,
        child_agg_mode: str = "sum",
        zoom_gate_hidden: int = 12,
        name: str = "node",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.depth = depth
        self.child_nodes = child_nodes
        self.child_state_dim = child_state_dim if child_state_dim is not None else max(8, out_dim)
        self.child_hidden_dim = child_hidden_dim if child_hidden_dim is not None else max(8, hidden_dim)
        self.child_agg_mode = child_agg_mode
        self.zoom_gate_hidden = zoom_gate_hidden
        self.name = name

        # Leaf / coarse micro-MLP (preserved intact forever when subdivided)
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else None
        nn.init.kaiming_uniform_(self.fc1.weight, a=0.05)
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_uniform_(self.fc2.weight, a=0.05)
        nn.init.zeros_(self.fc2.bias)
        if self.skip is not None:
            nn.init.xavier_uniform_(self.skip.weight, gain=0.5)

        # Optional recursive child sub-network & novelty envelope (created on .subdivide())
        self.zoom_gate: ConditionalZoomGate | None = None
        self.novelty_envelope: NoveltyEnvelope | None = None
        self.sub_dag: WireDAG | None = None

        # Gradient-conflict statistics for principled subdivision selection
        n_leaf_params = self.fc1.weight.numel() + self.fc2.weight.numel()
        self.register_buffer("grad_vec_ema", torch.zeros(n_leaf_params))
        self.register_buffer("grad_sq_ema", torch.tensor(0.0))
        self.register_buffer("stat_steps", torch.tensor(0, dtype=torch.long))
        self.last_zoom_rate: float = 0.0
        self._capture_activations: bool = False
        self._captured_buffer: list[torch.Tensor] = []

    @property
    def is_subdivided(self) -> bool:
        return self.sub_dag is not None

    def max_depth(self) -> int:
        if self.sub_dag is None:
            return self.depth
        return max(child.max_depth() for child in self.sub_dag.nodes)

    def coarse_flops_per_sample(self) -> float:
        flops = 2 * self.in_dim * self.hidden_dim + 2 * self.hidden_dim * self.out_dim
        if self.skip is not None:
            flops += 2 * self.in_dim * self.out_dim
        return float(flops)

    def _coarse_forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        out = self.fc2(h)
        if self.skip is not None:
            return out + self.skip(x)
        return out + x

    def freeze_coarse(self):
        """Freezes coarse micro-MLP weights so prior learned knowledge cannot be overwritten."""
        for mod in (self.norm, self.fc1, self.fc2, self.skip):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = False

    def start_capture(self):
        self._capture_activations = True
        self._captured_buffer = []

    def stop_capture(self) -> torch.Tensor | None:
        self._capture_activations = False
        if not self._captured_buffer:
            return None
        cat = torch.cat(self._captured_buffer, dim=0)
        self._captured_buffer = []
        return cat

    @torch.no_grad()
    def update_conflict_stats(self, decay: float = 0.9):
        """
        Updates EMA of gradient vector and squared norm for this leaf (and recursively for children).
        Call after loss.backward() and before optimizer.step().
        """
        if not self.is_subdivided:
            if self.fc1.weight.grad is not None and self.fc2.weight.grad is not None:
                g = torch.cat([self.fc1.weight.grad.reshape(-1), self.fc2.weight.grad.reshape(-1)])
                g_sq = (g * g).sum()
                if int(self.stat_steps.item()) == 0:
                    self.grad_vec_ema.copy_(g)
                    self.grad_sq_ema.copy_(g_sq)
                else:
                    self.grad_vec_ema.mul_(decay).add_(g, alpha=1.0 - decay)
                    self.grad_sq_ema.mul_(decay).add_(g_sq, alpha=1.0 - decay)
                self.stat_steps.add_(1)
        elif self.sub_dag is not None:
            self.sub_dag.update_conflict_stats(decay=decay)

    @torch.no_grad()
    def conflict_score(self) -> float:
        """
        Gradient directional conflict: (E[||g||^2] - ||E[g]||^2) / num_params.
        High when different samples pull this leaf in opposing directions (capacity bottleneck).
        Zero if already subdivided or inactive.
        """
        if self.is_subdivided or int(self.stat_steps.item()) < 5:
            return 0.0
        mean_sq = (self.grad_vec_ema * self.grad_vec_ema).sum().item()
        var = max(0.0, self.grad_sq_ema.item() - mean_sq)
        return var / max(1, self.grad_vec_ema.numel())

    @torch.no_grad()
    def subdivide(
        self,
        zoom_warmup_epochs: int = 0,
        freeze_coarse: bool = False,
        novelty_activations: torch.Tensor | None = None,
        raw_in_dim: int = 0,
        num_prototypes: int = 12,
        lo_quantile: float = 0.85,
        margin_scale: float = 1.6,
        use_learned_zoom_gate: bool = True,
        child_fractal_readout: bool = False,
    ) -> list[nn.Parameter]:
        """
        Non-destructive function-preserving subdivision:
        Keeps `coarse_net` intact (and optionally freezes it) and attaches a zero-initialized
        child `WireDAG` gated by `m_novel(gate_in) * g_learned(gate_in)`.
        If `raw_in_dim > 0`, the child `WireDAG` receives `[a_v, x_raw]` (cross-level input skip)
        and `NoveltyEnvelope` / `ConditionalZoomGate` operate on uncompressed `x_raw`.
        """
        if self.is_subdivided:
            return []

        from wirenet.dag import WireDAG

        if freeze_coarse:
            self.freeze_coarse()

        device = self.fc1.weight.device
        dtype = self.fc1.weight.dtype
        self.raw_in_dim = raw_in_dim
        gate_in_dim = raw_in_dim if raw_in_dim > 0 else self.in_dim
        sub_in_dim = self.in_dim + raw_in_dim

        if novelty_activations is not None and novelty_activations.size(0) > 0:
            env = NoveltyEnvelope(
                in_dim=gate_in_dim,
                num_prototypes=num_prototypes,
                lo_quantile=lo_quantile,
                margin_scale=margin_scale,
            ).to(device=device, dtype=dtype)
            env.fit(novelty_activations.to(device=device, dtype=dtype))
            self.novelty_envelope = env
        else:
            self.novelty_envelope = None

        if use_learned_zoom_gate:
            self.zoom_gate = ConditionalZoomGate(
                in_dim=gate_in_dim,
                hidden_dim=self.zoom_gate_hidden,
                init_bias=1.5,
            ).to(device=device, dtype=dtype)
            self.zoom_gate.warmup_epochs_left = zoom_warmup_epochs
        else:
            self.zoom_gate = None

        self.sub_dag = WireDAG(
            in_dim=sub_in_dim,
            out_dim=self.out_dim,
            num_nodes=self.child_nodes,
            state_dim=self.child_state_dim,
            node_hidden=self.child_hidden_dim,
            num_input_ports=1,
            agg_mode=self.child_agg_mode,
            depth=self.depth + 1,
            child_nodes=self.child_nodes,
            child_state_dim=self.child_state_dim,
            child_hidden_dim=self.child_hidden_dim,
            zero_init_readout=True,
            fractal_readout=child_fractal_readout,
            prefix=f"{self.name}/d{self.depth + 1}",
        ).to(device=device, dtype=dtype)

        new_params: list[nn.Parameter] = []
        if self.zoom_gate is not None:
            new_params.extend(list(self.zoom_gate.parameters()))
        new_params.extend(list(self.sub_dag.parameters()))
        return new_params

    def forward(
        self, x: torch.Tensor, raw_x: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, NodeStats]:
        device = x.device
        zero = torch.zeros((), device=device, dtype=x.dtype)
        if self._capture_activations and not self.is_subdivided:
            cap = raw_x if raw_x is not None else x
            self._captured_buffer.append(cap.detach().cpu())

        coarse = self._coarse_forward(x)

        coarse_flops = self.coarse_flops_per_sample()
        if not self.is_subdivided or self.sub_dag is None:
            return coarse, NodeStats(
                active_flops=coarse_flops,
                total_flops=coarse_flops,
                l0_topo=zero,
                zoom_cost=zero,
                zoom_rates={},
            )

        use_raw = getattr(self, "raw_in_dim", 0) > 0 and raw_x is not None
        gate_in = raw_x if use_raw else x
        sub_in = torch.cat([x, raw_x], dim=-1) if use_raw else x  # type: ignore[list-item]

        gate_flops = 0.0
        if self.zoom_gate is not None:
            g_learned, open_prob = self.zoom_gate(gate_in)  # (B, 1)
            gate_flops += self.zoom_gate.flops_per_sample()
        else:
            g_learned = torch.ones(x.size(0), 1, device=device, dtype=x.dtype)
            open_prob = torch.zeros(x.size(0), 1, device=device, dtype=x.dtype)

        if self.novelty_envelope is not None:
            m_novel = self.novelty_envelope(gate_in)  # (B, 1)
            gate_flops += self.novelty_envelope.flops_per_sample()
            g = m_novel * g_learned
        else:
            g = g_learned

        active_zoom_mask = (g.squeeze(-1) > 0.0)
        zoom_frac = float(active_zoom_mask.float().mean().item())
        self.last_zoom_rate = zoom_frac

        # Exact conditional execution whenever samples are gated off (always at eval, and when m_novel==0)
        if not self.training or (self.novelty_envelope is not None and not active_zoom_mask.all()):
            if active_zoom_mask.any():
                raw_sub = raw_x[active_zoom_mask] if raw_x is not None else None
                sub_out_active, sub_stats = self.sub_dag(
                    sub_in[active_zoom_mask], return_stats=True, raw_x=raw_sub
                )
                refine = torch.zeros_like(coarse)
                refine[active_zoom_mask] = g[active_zoom_mask] * sub_out_active
                out = coarse + refine
                child_active_flops = zoom_frac * sub_stats.active_flops
                child_total_flops = sub_stats.total_flops
                child_l0 = sub_stats.l0_topo
                child_zoom_cost = sub_stats.zoom_cost
                child_rates = sub_stats.zoom_rates
            else:
                out = coarse
                child_active_flops = 0.0
                child_total_flops = self.sub_dag.estimate_max_flops()
                child_l0 = zero
                child_zoom_cost = zero
                child_rates = {}
        else:
            sub_out, sub_stats = self.sub_dag(sub_in, return_stats=True, raw_x=raw_x)
            out = coarse + g * sub_out
            child_active_flops = zoom_frac * sub_stats.active_flops
            child_total_flops = sub_stats.total_flops
            child_l0 = sub_stats.l0_topo
            child_zoom_cost = sub_stats.zoom_cost
            child_rates = sub_stats.zoom_rates

        my_zoom_cost = open_prob.mean()
        rates = {self.name: zoom_frac}
        rates.update(child_rates)

        return out, NodeStats(
            active_flops=coarse_flops + gate_flops + child_active_flops,
            total_flops=coarse_flops + gate_flops + child_total_flops,
            l0_topo=child_l0,
            zoom_cost=my_zoom_cost + child_zoom_cost,
            zoom_rates=rates,
        )
