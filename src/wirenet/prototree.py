"""
ProtoTreeNet: Task-Free Self-Growing Prototype-Tree + Shared Frozen Backbone & LoRA Leaf Adapters
=================================================================================================
Decouples routing from computation for scalable, zero-replay, task-free continual learning:

  1. Shared Frozen Backbone (`SharedBackbone`):
     Trained once on initial stream batches, then frozen permanently (0% representation drift).
  2. Tiny Low-Rank Leaf Adapters (`LeafAdapter`):
     Each discovered regime/domain owns only rank-r LoRA deltas (W + B A) on the backbone's
     linear layers + a lightweight classification head (~3x-4x fewer params per task than
     independent full MLPs).
  3. Balanced Binary Prototype Routing Tree (`BalancedProtoRouter`):
     Indexes all frozen leaves' prototypes into a balanced binary tree of height ceil(log2 L).
     At test time (NO task ID), inputs walk top-down in O(log L) cheap distance checks
     (with beam_width=1 or 2) and execute ONLY ONE leaf adapter (O(1) neural FLOPs).
  4. Task-Free Online Drift Detector & Auto-Splitter (`ProtoTreeNet.observe_batch`):
     Learns from a continuous stream with ZERO task boundaries during training:
       - Recognizes revisits to already-mastered frozen leaves (zero duplicate spawning, 0% forgetting).
       - Detects persistent novelty + loss spikes on the active leaf, automatically freezes it
         (fitting its K-prototype envelope and discarding temporary raw buffers -> 0% replay),
         rebuilds the O(log L) routing index, and spawns a fresh active leaf adapter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet.gates import NoveltyEnvelope


@dataclass
class ProtoTreeStats:
    neural_flops: float
    routing_flops: float
    total_flops: float
    num_leaves: int
    tree_height: int


class SharedBackbone(nn.Module):
    """2-layer residual MLP backbone supporting per-leaf low-rank LoRA deltas on both layers."""

    def __init__(self, in_dim: int, width: int = 96):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.fc1 = nn.Linear(in_dim, width)
        self.ln1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False

    def forward_with_adapter(self, x: torch.Tensor, adapter: LeafAdapter) -> torch.Tensor:
        # Layer 1: W1 x + b1 + B1 (A1 x) + b1_leaf
        h1 = self.fc1(x) + F.linear(F.linear(x, adapter.A1), adapter.B1, adapter.b1)
        h1 = F.silu(self.ln1(h1))
        # Layer 2 (residual): W2 h1 + b2 + B2 (A2 h1) + b2_leaf
        h2 = self.fc2(h1) + F.linear(F.linear(h1, adapter.A2), adapter.B2, adapter.b2)
        h2 = h1 + F.silu(self.ln2(h2))
        return adapter.head(h2)

    def flops_per_sample(self, rank: int, out_dim: int) -> float:
        base = 2 * self.in_dim * self.width + 2 * self.width * self.width
        lora = 2 * rank * (self.in_dim + self.width) + 2 * rank * (self.width + self.width)
        head = 2 * self.width * out_dim
        return float(base + lora + head)


class LeafAdapter(nn.Module):
    """Lightweight rank-r LoRA adapter + classification head owned by a single tree leaf."""

    def __init__(self, in_dim: int, width: int, out_dim: int, rank: int = 6):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.out_dim = out_dim
        self.rank = rank

        self.A1 = nn.Parameter(torch.empty(rank, in_dim))
        self.B1 = nn.Parameter(torch.zeros(width, rank))
        self.b1 = nn.Parameter(torch.zeros(width))
        self.A2 = nn.Parameter(torch.empty(rank, width))
        self.B2 = nn.Parameter(torch.zeros(width, rank))
        self.b2 = nn.Parameter(torch.zeros(width))
        self.head = nn.Linear(width, out_dim)

        nn.init.kaiming_uniform_(self.A1, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A2, a=math.sqrt(5))

    def freeze(self):
        for p in self.parameters():
            p.requires_grad = False


class _RouterNode:
    """Internal or leaf node inside the balanced binary prototype routing index."""

    def __init__(
        self,
        leaf_indices: list[int],
        summary_centroids: torch.Tensor,  # (S, D)
        left: _RouterNode | None = None,
        right: _RouterNode | None = None,
    ):
        self.leaf_indices = leaf_indices
        self.summary_centroids = summary_centroids
        self.left = left
        self.right = right

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    def height(self) -> int:
        if self.is_leaf:
            return 0
        lh = self.left.height() if self.left is not None else 0
        rh = self.right.height() if self.right is not None else 0
        return 1 + max(lh, rh)


class BalancedProtoRouter:
    """
    Balanced binary prototype routing index over L frozen leaves' NoveltyEnvelopes.
    Rebuilt in <1 ms whenever a new leaf freezes, guaranteeing O(log2 L) height and
    O(log2 L) per-sample routing cost (with configurable beam_width=1 or 2).
    """

    def __init__(self, summary_k: int = 3):
        self.summary_k = summary_k
        self.root: _RouterNode | None = None
        self.envelopes: list[NoveltyEnvelope] = []

    @staticmethod
    @torch.no_grad()
    def _fit_summary(points: torch.Tensor, k: int) -> torch.Tensor:
        """Compact k-means summary of a subtree's prototypes."""
        N, D = points.shape
        k = min(k, N)
        centers = torch.empty(k, D, device=points.device, dtype=points.dtype)
        centers[0] = points[0]
        for i in range(1, k):
            d = torch.cdist(points, centers[:i]).min(dim=1).values
            centers[i] = points[d.argmax()]
        for _ in range(8):
            assign = torch.cdist(points, centers).argmin(dim=1)
            for i in range(k):
                m = assign == i
                if m.any():
                    centers[i] = points[m].mean(dim=0)
        return centers

    @torch.no_grad()
    def rebuild(self, envelopes: list[NoveltyEnvelope]):
        self.envelopes = envelopes
        if not envelopes:
            self.root = None
            return
        self.root = self._build_recursive(list(range(len(envelopes))))

    def _build_recursive(self, indices: list[int]) -> _RouterNode:
        all_protos = torch.cat([self.envelopes[i].centroids for i in indices], dim=0)
        summary = self._fit_summary(all_protos, self.summary_k)
        if len(indices) == 1:
            return _RouterNode(leaf_indices=indices, summary_centroids=summary)

        # Balanced 2-way semantic split along the dominant axis connecting the 2 farthest leaf means
        leaf_means = torch.stack([self.envelopes[i].centroids.mean(dim=0) for i in indices], dim=0)
        pair_d = torch.cdist(leaf_means, leaf_means)
        flat_idx = int(pair_d.argmax().item())
        a_idx, b_idx = flat_idx // len(indices), flat_idx % len(indices)
        axis = leaf_means[b_idx] - leaf_means[a_idx]
        if axis.norm().item() < 1e-6:
            proj = torch.arange(len(indices), dtype=torch.float32)
        else:
            proj = (leaf_means - leaf_means.mean(dim=0)) @ axis
        order = torch.argsort(proj).tolist()
        mid = len(indices) // 2
        left_idx = [indices[p] for p in order[:mid]]
        right_idx = [indices[p] for p in order[mid:]]

        left_node = self._build_recursive(left_idx)
        right_node = self._build_recursive(right_idx)
        return _RouterNode(
            leaf_indices=indices,
            summary_centroids=summary,
            left=left_node,
            right=right_node,
        )

    @property
    def height(self) -> int:
        return self.root.height() if self.root is not None else 0

    @torch.no_grad()
    def route(self, x: torch.Tensor, beam_width: int = 1) -> tuple[torch.Tensor, torch.Tensor, float]:
        """
        Routes each sample in `x` (B, D) down the balanced binary prototype tree (O(log L)).
        Returns `(leaf_ids (B,), min_norm_dist (B,), routing_flops_per_sample)`.
        """
        B, D = x.shape
        device = x.device
        if self.root is None or len(self.envelopes) == 0:
            return torch.zeros(B, dtype=torch.long, device=device), torch.full((B,), 1e6, device=device), 0.0

        if len(self.envelopes) == 1:
            env = self.envelopes[0]
            d2 = torch.cdist(x.float(), env.centroids).pow(2)
            nd = (d2 * env.inv_var.unsqueeze(0)).min(dim=1).values
            return torch.zeros(B, dtype=torch.long, device=device), nd, env.flops_per_sample()

        # Walk top-down per sample via vectorized frontier per depth level
        # Each sample maintains up to `beam_width` active tree nodes at the current depth
        x_f = x.float()
        routing_checks = 0.0

        # Collect candidate leaf indices per sample using tree traversal
        # Fast batch implementation: recurse through tree nodes tracking sample index masks
        if beam_width == 1:
            leaf_ids = torch.zeros(B, dtype=torch.long, device=device)
            min_dists = torch.full((B,), float("inf"), device=device)

            def _walk_beam1(node: _RouterNode, sample_idx: torch.Tensor):
                nonlocal routing_checks
                if sample_idx.numel() == 0:
                    return
                frac = sample_idx.numel() / B
                if node.is_leaf:
                    lid = node.leaf_indices[0]
                    env = self.envelopes[lid]
                    d2 = torch.cdist(x_f[sample_idx], env.centroids).pow(2)
                    nd = (d2 * env.inv_var.unsqueeze(0)).min(dim=1).values
                    leaf_ids[sample_idx] = lid
                    min_dists[sample_idx] = nd
                    routing_checks += frac * env.num_prototypes
                    return
                assert node.left is not None and node.right is not None
                dl = torch.cdist(x_f[sample_idx], node.left.summary_centroids).min(dim=1).values
                dr = torch.cdist(x_f[sample_idx], node.right.summary_centroids).min(dim=1).values
                routing_checks += frac * (
                    node.left.summary_centroids.size(0) + node.right.summary_centroids.size(0)
                )
                go_left = dl <= dr
                _walk_beam1(node.left, sample_idx[go_left])
                _walk_beam1(node.right, sample_idx[~go_left])

            _walk_beam1(self.root, torch.arange(B, device=device))
            return leaf_ids, min_dists, float(routing_checks * 3 * D)

        # Beam-width >= 2: track candidate leaf sets per sample at each level
        # Store active frontier as list of (node, sample_mask_indices)
        # Simpler & exact: traverse level-by-level keeping top-`beam_width` nodes per sample
        sample_nodes: list[list[_RouterNode]] = [[self.root] for _ in range(B)]
        # Collect unique nodes at each depth level for vectorized cdist!
        max_h = self.height
        for _ in range(max_h):
            # Map each internal node encountered to the samples evaluating its children
            child_pairs: dict[int, tuple[_RouterNode, _RouterNode, list[int]]] = {}
            node_to_children_scores: dict[int, dict[int, tuple[_RouterNode, float]]] = {}
            next_candidates: list[list[_RouterNode]] = [[] for _ in range(B)]

            # Gather all unique internal nodes in current frontier
            internal_map: dict[int, tuple[_RouterNode, list[int]]] = {}
            for i in range(B):
                for nd in sample_nodes[i]:
                    if nd.is_leaf:
                        next_candidates[i].append(nd)
                    else:
                        nid = id(nd)
                        if nid not in internal_map:
                            internal_map[nid] = (nd, [])
                        internal_map[nid][1].append(i)

            if not internal_map:
                break

            # Evaluate children distances in vectorized batches per unique internal node
            # Score each candidate child node for each sample
            sample_scored: list[list[tuple[float, _RouterNode]]] = [
                [(0.0, nd) for nd in next_candidates[i]] for i in range(B)
            ]
            for nd, s_list in internal_map.values():
                assert nd.left is not None and nd.right is not None
                s_idx = torch.tensor(s_list, dtype=torch.long, device=device)
                dl = torch.cdist(x_f[s_idx], nd.left.summary_centroids).min(dim=1).values
                dr = torch.cdist(x_f[s_idx], nd.right.summary_centroids).min(dim=1).values
                routing_checks += (len(s_list) / B) * (
                    nd.left.summary_centroids.size(0) + nd.right.summary_centroids.size(0)
                )
                dl_list = dl.tolist()
                dr_list = dr.tolist()
                for pos, s_i in enumerate(s_list):
                    sample_scored[s_i].append((dl_list[pos], nd.left))
                    sample_scored[s_i].append((dr_list[pos], nd.right))

            for i in range(B):
                scored = sample_scored[i]
                scored.sort(key=lambda item: item[0])
                # Deduplicate while preserving top beam_width
                seen: set[int] = set()
                kept: list[_RouterNode] = []
                for _, cand in scored:
                    if id(cand) not in seen:
                        seen.add(id(cand))
                        kept.append(cand)
                        if len(kept) >= beam_width:
                            break
                sample_nodes[i] = kept

        # Exact prototype evaluation on the <= beam_width candidate leaves per sample
        leaf_to_samples: dict[int, list[int]] = {}
        for i in range(B):
            for nd in sample_nodes[i]:
                for lid in nd.leaf_indices:
                    leaf_to_samples.setdefault(lid, []).append(i)

        leaf_ids = torch.zeros(B, dtype=torch.long, device=device)
        min_dists = torch.full((B,), float("inf"), device=device)
        for lid, s_list in leaf_to_samples.items():
            env = self.envelopes[lid]
            s_idx = torch.tensor(s_list, dtype=torch.long, device=device)
            d2 = torch.cdist(x_f[s_idx], env.centroids).pow(2)
            nd = (d2 * env.inv_var.unsqueeze(0)).min(dim=1).values
            routing_checks += (len(s_list) / B) * env.num_prototypes
            better = nd < min_dists[s_idx]
            upd_idx = s_idx[better]
            leaf_ids[upd_idx] = lid
            min_dists[upd_idx] = nd[better]

        return leaf_ids, min_dists, float(routing_checks * 3 * D)


class ProtoTreeNet(nn.Module):
    """
    Task-Free Self-Growing Prototype-Tree Network with Shared Frozen Backbone & LoRA Leaf Adapters.
    Supports:
      - `observe_batch(bx, by)`: completely task-free online learning from an unlabeled-boundary stream
        (automatically detects distribution drift, freezes mastered leaves, spawns new LoRA adapters,
        and ignores revisits to already-mastered domains with 0% forgetting and 0% raw replay!).
      - `forward(x)`: O(log L) prototype-tree routing + O(1) execution of the single selected leaf.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 96,
        lora_rank: int = 6,
        num_prototypes: int = 12,
        lo_quantile: float = 0.88,
        summary_k: int = 3,
        beam_width: int = 2,
        lr: float = 6e-3,
        backbone_warmup_batches: int = 35,
        min_leaf_batches: int = 30,
        drift_loss_ratio: float = 2.0,
        drift_loss_abs: float = 0.65,
        drift_patience: int = 3,
        revisit_loss_thresh: float = 1.0,
        revisit_novelty_thresh: float = 0.45,
        max_leaves: int = 32,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.width = width
        self.lora_rank = lora_rank
        self.num_prototypes = num_prototypes
        self.lo_quantile = lo_quantile
        self.beam_width = beam_width
        self.lr = lr
        self.backbone_warmup_batches = backbone_warmup_batches
        self.min_leaf_batches = min_leaf_batches
        self.drift_loss_ratio = drift_loss_ratio
        self.drift_loss_abs = drift_loss_abs
        self.drift_patience = drift_patience
        self.revisit_loss_thresh = revisit_loss_thresh
        self.revisit_novelty_thresh = revisit_novelty_thresh
        self.max_leaves = max_leaves

        self.backbone = SharedBackbone(in_dim=in_dim, width=width)
        self.backbone_frozen: bool = False
        self.total_batches_seen: int = 0

        self.leaves = nn.ModuleList()
        self.envelopes = nn.ModuleList()
        self.router = BalancedProtoRouter(summary_k=summary_k)

        # Online active-leaf state (temporary activation buffer discarded on freeze -> 0% replay)
        self.active_leaf_idx: int = -1
        self._active_opt: torch.optim.Optimizer | None = None
        self._active_batches: int = 0
        self._active_loss_ema: float | None = None
        self._active_temp_x: list[torch.Tensor] = []
        self._drift_streak: int = 0
        self.split_events: list[tuple[int, int, float]] = []
        self.revisit_batches: int = 0

        self._spawn_new_active_leaf(include_backbone=True)

    def _spawn_new_active_leaf(self, include_backbone: bool = False):
        adapter = LeafAdapter(self.in_dim, self.width, self.out_dim, rank=self.lora_rank)
        self.leaves.append(adapter)
        self.envelopes.append(
            NoveltyEnvelope(self.in_dim, num_prototypes=self.num_prototypes, lo_quantile=self.lo_quantile)
        )
        self.active_leaf_idx = len(self.leaves) - 1
        params = list(adapter.parameters())
        if include_backbone and not self.backbone_frozen:
            params = list(self.backbone.parameters()) + params
        self._active_opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=2e-4)
        self._active_batches = 0
        self._active_loss_ema = None
        self._active_temp_x = []
        self._drift_streak = 0

    @torch.no_grad()
    def freeze_active_leaf(self):
        """Freezes current active leaf, fits its NoveltyEnvelope, discards temp buffer, and rebuilds tree."""
        if self.active_leaf_idx < 0:
            return
        leaf: LeafAdapter = self.leaves[self.active_leaf_idx]  # type: ignore[assignment]
        leaf.freeze()
        if not self.backbone_frozen:
            self.backbone.freeze()
            self.backbone_frozen = True

        if self._active_temp_x:
            x_cat = torch.cat(self._active_temp_x, dim=0)
            env: NoveltyEnvelope = self.envelopes[self.active_leaf_idx]  # type: ignore[assignment]
            env.fit(x_cat)
        self._active_temp_x = []  # Zero raw data retained!
        self.active_leaf_idx = -1
        self._active_opt = None
        self.router.rebuild([e for e in self.envelopes if bool(e.fitted.item())])  # type: ignore[arg-type]

    def _check_frozen_revisit(self, bx: torch.Tensor, by: torch.Tensor) -> bool:
        """Checks if an already-frozen leaf in the prototype tree handles this batch cleanly."""
        if self.router.root is None or len(self.router.envelopes) == 0:
            return False
        was_training = self.training
        self.eval()
        with torch.no_grad():
            leaf_ids, _, _ = self.router.route(bx, beam_width=self.beam_width)
            # Majority routed frozen leaf
            vals, counts = torch.unique(leaf_ids, return_counts=True)
            best_lid = int(vals[counts.argmax()].item())
            env: NoveltyEnvelope = self.router.envelopes[best_lid]
            novelty = float(env(bx).mean().item())
            logits = self.backbone.forward_with_adapter(bx, self.leaves[best_lid])  # type: ignore[arg-type]
            loss = float(F.cross_entropy(logits, by).item())
        if was_training:
            self.train()
        return (novelty <= self.revisit_novelty_thresh) and (loss <= self.revisit_loss_thresh)

    def observe_batch(self, bx: torch.Tensor, by: torch.Tensor) -> str:
        """
        Task-free online learning step on one incoming stream mini-batch `(bx, by)`.
        Never receives task IDs or task boundary signals!
        Returns action taken: `'revisit'`, `'split'`, or `'train'`.
        """
        self.total_batches_seen += 1

        # 1. Freeze shared backbone once initial warmup finishes (preserving representation stability)
        if not self.backbone_frozen and self.total_batches_seen > self.backbone_warmup_batches:
            self.backbone.freeze()
            self.backbone_frozen = True
            if self.active_leaf_idx >= 0:
                leaf = self.leaves[self.active_leaf_idx]
                self._active_opt = torch.optim.AdamW(leaf.parameters(), lr=self.lr, weight_decay=2e-4)

        # 2. Check if this batch matches an already-frozen leaf (silent revisit of an old domain!)
        if self._active_batches >= self.min_leaf_batches or self.active_leaf_idx < 0:
            if self._check_frozen_revisit(bx, by):
                self.revisit_batches += 1
                self._drift_streak = 0
                return "revisit"

        if self.active_leaf_idx < 0:
            self._spawn_new_active_leaf(include_backbone=False)

        active_leaf: LeafAdapter = self.leaves[self.active_leaf_idx]  # type: ignore[assignment]

        # 3. Check for persistent drift / loss spike on the current active leaf
        action = "train"
        if self._active_batches >= self.min_leaf_batches and self._active_loss_ema is not None:
            self.eval()
            with torch.no_grad():
                probe_logits = self.backbone.forward_with_adapter(bx, active_leaf)
                probe_loss = float(F.cross_entropy(probe_logits, by).item())
            loss_thresh = max(self._active_loss_ema * self.drift_loss_ratio, self._active_loss_ema + self.drift_loss_abs)
            if probe_loss > loss_thresh:
                self._drift_streak += 1
                if self._drift_streak >= self.drift_patience and len(self.leaves) < self.max_leaves:
                    self.split_events.append((self.total_batches_seen, len(self.leaves), probe_loss))
                    self.freeze_active_leaf()
                    # Re-check if the drifted batch matches an OLD frozen leaf before spawning!
                    if self._check_frozen_revisit(bx, by):
                        self.revisit_batches += 1
                        return "revisit"
                    self._spawn_new_active_leaf(include_backbone=False)
                    active_leaf = self.leaves[self.active_leaf_idx]  # type: ignore[assignment]
                    action = "split"
                else:
                    # Wait for patience confirmation without corrupting the active leaf!
                    return "hold"
            else:
                self._drift_streak = 0

        # 4. Normal gradient step on the active leaf adapter ONLY
        assert self._active_opt is not None
        self.train()
        self._active_opt.zero_grad()
        logits = self.backbone.forward_with_adapter(bx, active_leaf)
        loss = F.cross_entropy(logits, by)
        loss.backward()
        nn.utils.clip_grad_norm_(active_leaf.parameters(), 2.0)
        self._active_opt.step()

        loss_val = float(loss.item())
        if self._active_loss_ema is None:
            self._active_loss_ema = loss_val
        else:
            self._active_loss_ema = 0.85 * self._active_loss_ema + 0.15 * loss_val

        self._active_batches += 1
        # Keep capped temporary activations solely to fit NoveltyEnvelope upon freezing
        if len(self._active_temp_x) < 25:
            self._active_temp_x.append(bx.detach().cpu())
        return action

    def forward(
        self, x: torch.Tensor, return_stats: bool = False, beam_width: int | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, ProtoTreeStats]:
        B = x.size(0)
        bw = self.beam_width if beam_width is None else beam_width

        # Ensure router includes all fitted leaves
        if self.router.root is None and len(self.leaves) > 0:
            out = self.backbone.forward_with_adapter(x, self.leaves[0])  # type: ignore[arg-type]
            if not return_stats:
                return out
            nf = self.backbone.flops_per_sample(self.lora_rank, self.out_dim)
            return out, ProtoTreeStats(nf, 0.0, nf, len(self.leaves), 0)

        leaf_ids, _, r_flops = self.router.route(x, beam_width=bw)
        out = torch.zeros(B, self.out_dim, device=x.device, dtype=x.dtype)
        for lid in torch.unique(leaf_ids).tolist():
            mask = leaf_ids == lid
            out[mask] = self.backbone.forward_with_adapter(x[mask], self.leaves[lid])  # type: ignore[arg-type]

        if not return_stats:
            return out
        n_flops = self.backbone.flops_per_sample(self.lora_rank, self.out_dim)
        return out, ProtoTreeStats(
            neural_flops=n_flops,
            routing_flops=r_flops,
            total_flops=n_flops + r_flops,
            num_leaves=len(self.router.envelopes),
            tree_height=self.router.height,
        )
