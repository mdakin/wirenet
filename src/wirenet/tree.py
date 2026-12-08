"""
FractalTreeWireNet & IndependentPrototypeEnsemble
=================================================
Implements:
  1. `FractalTreeWireNet`: B-ary recursive fractal tree of `WireDAG` nodes for scalable
     continual learning with O(log_B T) active FLOPs and similarity-guided parent reuse.
     - Each tree node stores a `WireDAG` (frozen once mastered), a `NoveltyEnvelope`
       characterizing its own mastered task, and up to `max_children` child `TreeNode`s.
     - On a new task, the tree attaches a new child to the most similar eligible parent
       (keeping the tree balanced), so the child reuses that parent's frozen hidden features
       `a_parent` + uncompressed `raw_x` and writes a residual refinement directly to logits:
           y_child(x) = y_parent(x) + m_novel(x) * SubDAG([a_parent, x])
     - At inference (NO task ID), if `x` is familiar to node `v` (m_novel == 0), execution
       stops immediately; otherwise `x` routes ONLY down the single closest child subtree
       (by minimum prototype distance across subtree prototypes -> O(log T) active compute).

  2. `IndependentPrototypeEnsemble`: Apples-to-apples non-fractal ablation using the exact
     same K-prototype distance routing across T independent frozen MLPs (ZERO parent
     feature reuse and ZERO residual logit refinement).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.dag import WireDAG
from wirenet.gates import NoveltyEnvelope


@dataclass
class TreeStats:
    active_flops: float
    total_flops: float
    avg_depth_visited: float
    num_nodes: int
    max_depth: int


class _DAGFeatureWrapper(nn.Module):
    """Wraps a small WireDAG to expose both logits and penultimate aggregated features `a_out`."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_nodes: int = 2,
        state_dim: int = 24,
        node_hidden: int = 28,
        zero_init_readout: bool = False,
        prefix: str = "root",
    ):
        super().__init__()
        self.dag = WireDAG(
            in_dim=in_dim,
            out_dim=out_dim,
            num_nodes=num_nodes,
            state_dim=state_dim,
            node_hidden=node_hidden,
            num_input_ports=1,
            agg_mode="sum",
            use_dynamic_routing=True,
            zero_init_readout=zero_init_readout,
            fractal_readout=False,
            prefix=prefix,
        )
        self.dag.set_gate_noise(0.0)
        self.state_dim = state_dim

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Returns `(logits, agg_out_features, flops_per_sample)`."""
        dag = self.dag
        states = [dag.input_ports[0](x)]
        flops = float(2 * dag.port_in_dim * dag.state_dim)

        for m, node in enumerate(dag.nodes):
            z = dag.topo_gates[m]()
            keys = dag.route_keys[m] if dag.use_dynamic_routing else None
            biases = dag.route_biases[m] if dag.use_dynamic_routing else None
            agg, w_flops, _ = dag._aggregate_inputs(states, z, keys, biases)
            h_m, n_stats = node(agg)
            states.append(h_m)
            flops += w_flops + n_stats.active_flops

        z_out = dag.readout_topo()
        agg_out, w_flops, _ = dag._aggregate_inputs(states, z_out, dag.readout_keys, dag.readout_biases)
        assert dag.readout is not None
        logits = dag.readout(agg_out)
        flops += w_flops + float(2 * dag.state_dim * dag.out_dim)
        return logits, agg_out, flops


class FractalTreeNode(nn.Module):
    """A single node in `FractalTreeWireNet` supporting up to `max_children` fractal sub-branches."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        raw_dim: int,
        depth: int = 0,
        num_dag_nodes: int = 2,
        state_dim: int = 24,
        node_hidden: int = 28,
        zero_init_readout: bool = False,
        use_parent_features: bool = True,
        use_residual_logits: bool = True,
        name: str = "t0",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.raw_dim = raw_dim
        self.depth = depth
        self.num_dag_nodes = num_dag_nodes
        self.state_dim = state_dim
        self.node_hidden = node_hidden
        self.use_parent_features = use_parent_features
        self.use_residual_logits = use_residual_logits
        self.name = name

        self.module = _DAGFeatureWrapper(
            in_dim=in_dim,
            out_dim=out_dim,
            num_nodes=num_dag_nodes,
            state_dim=state_dim,
            node_hidden=node_hidden,
            zero_init_readout=zero_init_readout,
            prefix=name,
        )
        self.novelty_envelope: NoveltyEnvelope | None = None
        self.branches = nn.ModuleList()

    def freeze(self):
        for p in self.module.parameters():
            p.requires_grad = False
        self.module.dag.set_gate_noise(0.0)

    @torch.no_grad()
    def fit_envelope(
        self,
        raw_x: torch.Tensor,
        num_prototypes: int = 15,
        lo_quantile: float = 0.88,
        margin_scale: float = 1.6,
    ):
        env = NoveltyEnvelope(
            in_dim=self.raw_dim,
            num_prototypes=num_prototypes,
            lo_quantile=lo_quantile,
            margin_scale=margin_scale,
        ).to(device=raw_x.device, dtype=raw_x.dtype)
        env.fit(raw_x)
        self.novelty_envelope = env

    @torch.no_grad()
    def min_prototype_distance(self, raw_x: torch.Tensor) -> torch.Tensor:
        """
        Computes minimum normalized squared distance from each sample in `raw_x` (B, D)
        to ANY prototype in this node's entire subtree (used for O(log T) subtree routing).
        """
        assert self.novelty_envelope is not None
        dists_sq = torch.cdist(raw_x.float(), self.novelty_envelope.centroids).pow(2)
        best = (dists_sq * self.novelty_envelope.inv_var.unsqueeze(0)).min(dim=1).values
        for child in self.branches:
            child_d = child.min_prototype_distance(raw_x)  # type: ignore[operator]
            best = torch.minimum(best, child_d)
        return best

    def subtree_size(self) -> int:
        return 1 + sum(child.subtree_size() for child in self.branches)  # type: ignore[operator]

    def max_depth(self) -> int:
        if len(self.branches) == 0:
            return self.depth
        return max(child.max_depth() for child in self.branches)  # type: ignore[operator]

    def count_envelope_flops(self) -> float:
        flops = self.novelty_envelope.flops_per_sample() if self.novelty_envelope is not None else 0.0
        for child in self.branches:
            flops += child.count_envelope_flops()  # type: ignore[operator]
        return flops

    def forward_node(
        self,
        raw_x: torch.Tensor,
        parent_feats: torch.Tensor | None = None,
        parent_logits: torch.Tensor | None = None,
        forced_path: list[int] | None = None,
    ) -> tuple[torch.Tensor, float, float]:
        """
        Evaluates this node and conditionally descends into AT MOST ONE child branch
        for novel samples (O(log_B T) active compute).
        Returns `(logits, active_flops_per_sample, avg_depth_visited)`.
        """
        B = raw_x.size(0)
        if parent_feats is not None and self.use_parent_features:
            node_in = torch.cat([parent_feats, raw_x], dim=-1)
        else:
            node_in = raw_x

        local_logits, local_feats, my_flops = self.module.forward_with_features(node_in)
        if parent_logits is not None and self.use_residual_logits:
            out = parent_logits + local_logits
        else:
            out = local_logits

        if len(self.branches) == 0:
            return out, my_flops, float(self.depth)

        # If a specific training path is forced (during training of a newly attached child),
        # route only samples that are novel to this node straight down that child index.
        if forced_path is not None:
            if len(forced_path) == 0:
                return out, my_flops, float(self.depth)
            child_idx = forced_path[0]
            child: FractalTreeNode = self.branches[child_idx]  # type: ignore[assignment]
            m_novel = (
                self.novelty_envelope(raw_x)
                if self.novelty_envelope is not None
                else torch.ones(B, 1, device=raw_x.device, dtype=raw_x.dtype)
            )
            env_flops = self.novelty_envelope.flops_per_sample() if self.novelty_envelope is not None else 0.0
            child_out, child_flops, child_depth = child.forward_node(
                raw_x=raw_x,
                parent_feats=local_feats,
                parent_logits=out,
                forced_path=forced_path[1:],
            )
            if child.use_residual_logits:
                # m_novel gates the residual delta (child_out - out) cleanly
                blended = out + m_novel * (child_out - out)
            else:
                blended = (1.0 - m_novel) * out + m_novel * child_out
            return blended, my_flops + env_flops + child_flops, child_depth

        # Inference / free routing (NO Task ID!):
        # 1. Check whether each sample is familiar to THIS node (stop early if m_novel == 0)
        assert self.novelty_envelope is not None
        m_novel = self.novelty_envelope(raw_x)  # (B, 1)
        gate_flops = self.novelty_envelope.flops_per_sample()
        novel_mask = m_novel.squeeze(-1) > 0.0

        if not novel_mask.any():
            return out, my_flops + gate_flops, float(self.depth)

        # 2. For novel samples, select ONLY the SINGLE closest child subtree -> O(log_B T) execution
        n_children = len(self.branches)
        if n_children == 1:
            child_choice = torch.zeros(B, dtype=torch.long, device=raw_x.device)
        else:
            raw_novel = raw_x[novel_mask]
            child_dists = torch.stack(
                [c.min_prototype_distance(raw_novel) for c in self.branches], dim=1
            )  # (B_nov, n_children)
            best_c = child_dists.argmin(dim=1)
            child_choice = torch.full((B,), -1, dtype=torch.long, device=raw_x.device)
            child_choice[novel_mask] = best_c
            # Account for subtree prototype lookup FLOPs on novel samples
            sub_env_flops = sum(c.count_envelope_flops() for c in self.branches)  # type: ignore[operator]
            gate_flops += float(novel_mask.float().mean().item()) * sub_env_flops

        final_out = out.clone()
        total_active_flops = my_flops + gate_flops
        depth_sum = float((~novel_mask).sum().item()) * float(self.depth)

        for c_idx, child in enumerate(self.branches):
            c_mask = novel_mask & (child_choice == c_idx)
            if not c_mask.any():
                continue
            frac = float(c_mask.float().mean().item())
            c_out, c_flops, c_depth = child.forward_node(  # type: ignore[operator]
                raw_x=raw_x[c_mask],
                parent_feats=local_feats[c_mask],
                parent_logits=out[c_mask],
                forced_path=None,
            )
            m_c = m_novel[c_mask]
            if child.use_residual_logits:  # type: ignore[attr-defined]
                final_out[c_mask] = out[c_mask] + m_c * (c_out - out[c_mask])
            else:
                final_out[c_mask] = (1.0 - m_c) * out[c_mask] + m_c * c_out
            total_active_flops += frac * c_flops
            depth_sum += float(c_mask.sum().item()) * c_depth

        return final_out, total_active_flops, depth_sum / max(1, B)


class FractalTreeWireNet(nn.Module):
    """
    B-ary Recursive Fractal Tree of WireDAGs:
      - `max_children = 1`: reduces to the linear depth chain (O(T) active FLOPs).
      - `max_children = 2`: balanced binary fractal tree (O(log_2 T) active FLOPs) with
        similarity-guided parent selection so new tasks inherit from their closest ancestor.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_dag_nodes: int = 2,
        state_dim: int = 24,
        node_hidden: int = 28,
        max_children: int = 2,
        use_parent_features: bool = True,
        use_residual_logits: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_dag_nodes = num_dag_nodes
        self.state_dim = state_dim
        self.node_hidden = node_hidden
        self.max_children = max_children
        self.use_parent_features = use_parent_features
        self.use_residual_logits = use_residual_logits

        self.root = FractalTreeNode(
            in_dim=in_dim,
            out_dim=out_dim,
            raw_dim=in_dim,
            depth=0,
            num_dag_nodes=num_dag_nodes,
            state_dim=state_dim,
            node_hidden=node_hidden,
            zero_init_readout=False,
            use_parent_features=False,
            use_residual_logits=False,
            name="t0",
        )
        self._active_path: list[int] | None = None

    def _collect_nodes_with_paths(
        self, node: FractalTreeNode, path: list[int]
    ) -> list[tuple[list[int], FractalTreeNode]]:
        items = [(path, node)]
        for idx, child in enumerate(node.branches):
            items.extend(self._collect_nodes_with_paths(child, path + [idx]))  # type: ignore[arg-type]
        return items

    def freeze_all(self):
        for p in self.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def finish_current_task(
        self,
        raw_x_task: torch.Tensor,
        num_prototypes: int = 15,
        lo_quantile: float = 0.88,
        margin_scale: float = 1.6,
    ):
        """Fits NoveltyEnvelope on the currently active node and freezes it."""
        node = self.root
        if self._active_path:
            for idx in self._active_path:
                node = node.branches[idx]  # type: ignore[assignment]
        node.fit_envelope(
            raw_x_task,
            num_prototypes=num_prototypes,
            lo_quantile=lo_quantile,
            margin_scale=margin_scale,
        )
        node.freeze()
        self._active_path = None

    @torch.no_grad()
    def spawn_child_for_new_task(
        self,
        raw_x_new_task: torch.Tensor,
        task_id: int,
    ) -> tuple[str, list[nn.Parameter]]:
        """
        Finds the shallowest eligible parent (len(children) < max_children) that is most
        similar to `raw_x_new_task` (minimum mean prototype distance), spawns a new child
        FractalTreeNode under it, freezes all prior parameters, and sets `_active_path`
        for training the new child.
        """
        self.freeze_all()
        all_nodes = self._collect_nodes_with_paths(self.root, [])
        eligible = [(path, n) for path, n in all_nodes if len(n.branches) < self.max_children]
        if not eligible:
            raise RuntimeError("No eligible nodes with spare branching capacity.")

        # Keep tree balanced (prefer minimum depth among eligible nodes), breaking ties by
        # closest semantic similarity (minimum prototype distance to the new task!)
        min_depth = min(n.depth for _, n in eligible)
        shallow_eligible = [(path, n) for path, n in eligible if n.depth == min_depth]

        best_path, best_parent = shallow_eligible[0]
        if len(shallow_eligible) > 1:
            best_dist = float("inf")
            sample_x = raw_x_new_task[: min(256, raw_x_new_task.size(0))]
            for path, cand in shallow_eligible:
                assert cand.novelty_envelope is not None
                dists = torch.cdist(sample_x.float(), cand.novelty_envelope.centroids).pow(2)
                mean_d = float((dists * cand.novelty_envelope.inv_var.unsqueeze(0)).min(dim=1).values.mean().item())
                if mean_d < best_dist:
                    best_dist = mean_d
                    best_path, best_parent = path, cand

        child_in_dim = (self.state_dim + self.in_dim) if self.use_parent_features else self.in_dim
        child_node = FractalTreeNode(
            in_dim=child_in_dim,
            out_dim=self.out_dim,
            raw_dim=self.in_dim,
            depth=best_parent.depth + 1,
            num_dag_nodes=self.num_dag_nodes,
            state_dim=self.state_dim,
            node_hidden=self.node_hidden,
            zero_init_readout=self.use_residual_logits,
            use_parent_features=self.use_parent_features,
            use_residual_logits=self.use_residual_logits,
            name=f"t{task_id}",
        ).to(device=raw_x_new_task.device, dtype=raw_x_new_task.dtype)

        new_idx = len(best_parent.branches)
        best_parent.branches.append(child_node)
        self._active_path = best_path + [new_idx]

        trainable = [p for p in child_node.parameters() if p.requires_grad]
        parent_desc = f"{best_parent.name}(d={best_parent.depth}) -> {child_node.name}(d={child_node.depth})"
        return parent_desc, trainable

    def forward(
        self, x: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, TreeStats]:
        forced = self._active_path if self.training else None
        logits, active_flops, avg_depth = self.root.forward_node(
            raw_x=x,
            parent_feats=None,
            parent_logits=None,
            forced_path=forced,
        )
        if not return_stats:
            return logits

        n_nodes = self.root.subtree_size()
        return logits, TreeStats(
            active_flops=active_flops,
            total_flops=active_flops,
            avg_depth_visited=avg_depth,
            num_nodes=n_nodes,
            max_depth=self.root.max_depth(),
        )


class IndependentPrototypeEnsemble(nn.Module):
    """
    Honest non-fractal ablation baseline:
    Maintains T completely independent frozen MLPs (`in_dim -> hidden -> hidden -> out_dim`)
    with ZERO parent feature reuse and ZERO residual logit refinement, routed at test time
    using the exact same `NoveltyEnvelope` K-prototype nearest-neighbor distance (NO task ID).
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 40):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.experts = nn.ModuleList()
        self.envelopes = nn.ModuleList()
        self._active_idx: int | None = None

    def _make_expert(self) -> nn.Module:
        return nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.out_dim),
        )

    def _expert_flops(self) -> float:
        return float(
            2 * self.in_dim * self.hidden_dim
            + 2 * self.hidden_dim * self.hidden_dim
            + 2 * self.hidden_dim * self.out_dim
        )

    def spawn_expert(self) -> list[nn.Parameter]:
        for p in self.parameters():
            p.requires_grad = False
        exp = self._make_expert()
        self.experts.append(exp)
        self.envelopes.append(NoveltyEnvelope(self.in_dim, num_prototypes=15))
        self._active_idx = len(self.experts) - 1
        return list(exp.parameters())

    @torch.no_grad()
    def finish_current_expert(
        self, raw_x_task: torch.Tensor, num_prototypes: int = 15, lo_quantile: float = 0.88
    ):
        assert self._active_idx is not None
        env = NoveltyEnvelope(self.in_dim, num_prototypes=num_prototypes, lo_quantile=lo_quantile)
        env.fit(raw_x_task)
        self.envelopes[self._active_idx] = env
        for p in self.experts[self._active_idx].parameters():
            p.requires_grad = False
        self._active_idx = None

    def forward(self, x: torch.Tensor, return_flops: bool = False) -> torch.Tensor | tuple[torch.Tensor, float]:
        if self.training and self._active_idx is not None:
            out = self.experts[self._active_idx](x)
            return (out, self._expert_flops()) if return_flops else out

        # Test time (NO task ID): route each sample to the single expert with smallest prototype distance
        B = x.size(0)
        dists = []
        env_flops = 0.0
        for env in self.envelopes:
            assert isinstance(env, NoveltyEnvelope)
            d2 = torch.cdist(x.float(), env.centroids).pow(2)
            dists.append((d2 * env.inv_var.unsqueeze(0)).min(dim=1).values)
            env_flops += env.flops_per_sample()
        choice = torch.stack(dists, dim=1).argmin(dim=1)  # (B,)

        out = torch.zeros(B, self.out_dim, device=x.device, dtype=x.dtype)
        for idx, exp in enumerate(self.experts):
            mask = choice == idx
            if mask.any():
                out[mask] = exp(x[mask])
        total_flops = self._expert_flops() + env_flops
        return (out, total_flops) if return_flops else out
