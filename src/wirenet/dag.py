from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from wirenet.fractal import FractalNode
from wirenet.gates import HardConcreteGate


@dataclass
class DAGStats:
    active_flops: float
    total_flops: float
    l0_topo: torch.Tensor
    zoom_cost: torch.Tensor
    active_wires: int
    total_wires: int
    zoom_rates: dict[str, float]


class WireDAG(nn.Module):
    """
    Dynamic Sparse Micro-MLP DAG (Option 3: Learned Sparse Cross-Layer Topology +
    Input-Dependent Wire Routing + Recursive Fractal Node Subdivision).

    Graph structure:
      - `K` input source ports (`num_input_ports`) mapping input chunks (or full input if K=1)
        into `state_dim`.
      - `M` topological compute nodes (`FractalNode`), where node `m` can read from ANY
        earlier source or compute node `0 .. K+m-1` (arbitrary cross-layer skip connections).
      - Output readout reading from ALL `K + M` nodes via its own learned skip wires, so
        shallow features can jump directly to output in 0 or 1 hops while complex features
        traverse deep chains and/or zoom inside subdivided fractal nodes.

    Each potential wire `i -> j` combines:
      1. Static Hard-Concrete L0 topology gate `z_{i->j} in [0, 1]` (prunes unused wires to 0.0)
      2. Dynamic input-conditioned routing gate `r_{i->j}(x) = sigmoid(h_i . k_{i->j} + b_{i->j})`
      Effective wire strength: `alpha_{i->j}(x) = z_{i->j} * r_{i->j}(x)`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_nodes: int = 5,
        state_dim: int = 16,
        node_hidden: int = 16,
        num_input_ports: int = 1,
        agg_mode: str = "sum",
        use_dynamic_routing: bool = True,
        depth: int = 0,
        child_nodes: int = 3,
        child_state_dim: int | None = None,
        child_hidden_dim: int | None = None,
        zero_init_readout: bool = False,
        fractal_readout: bool = False,
        prefix: str = "root",
    ):
        super().__init__()
        if agg_mode not in ("sum", "concat"):
            raise ValueError(f"agg_mode must be 'sum' or 'concat', got '{agg_mode}'.")
        if in_dim % num_input_ports != 0:
            raise ValueError(
                f"in_dim ({in_dim}) must be divisible by num_input_ports ({num_input_ports})."
            )

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_nodes = num_nodes
        self.state_dim = state_dim
        self.node_hidden = node_hidden
        self.num_input_ports = num_input_ports
        self.port_in_dim = in_dim // num_input_ports
        self.agg_mode = agg_mode
        self.use_dynamic_routing = use_dynamic_routing
        self.depth = depth
        self.fractal_readout = fractal_readout
        self.prefix = prefix

        # Input port encoders: map each raw input group (or full input when K=1) to state_dim
        self.input_ports = nn.ModuleList(
            [nn.Linear(self.port_in_dim, state_dim) for _ in range(num_input_ports)]
        )
        for port in self.input_ports:
            nn.init.kaiming_uniform_(port.weight, a=0.1)
            nn.init.zeros_(port.bias)

        # Compute nodes and their incoming wire gates (all predecessors 0 .. K+m-1)
        self.nodes = nn.ModuleList()
        self.topo_gates = nn.ModuleList()
        self.route_keys = nn.ParameterList()
        self.route_biases = nn.ParameterList()

        for m in range(num_nodes):
            n_prev = num_input_ports + m
            node_in_dim = state_dim if agg_mode == "sum" else n_prev * state_dim
            self.nodes.append(
                FractalNode(
                    in_dim=node_in_dim,
                    hidden_dim=node_hidden,
                    out_dim=state_dim,
                    depth=depth,
                    child_nodes=child_nodes,
                    child_state_dim=child_state_dim if child_state_dim is not None else state_dim,
                    child_hidden_dim=child_hidden_dim if child_hidden_dim is not None else node_hidden,
                    child_agg_mode=agg_mode,
                    name=f"{prefix}.n{m}",
                )
            )
            self.topo_gates.append(HardConcreteGate((n_prev,), init_prob=0.85))
            if use_dynamic_routing:
                k = nn.Parameter(torch.randn(n_prev, state_dim) * (0.15 / math.sqrt(state_dim)))
                b = nn.Parameter(torch.full((n_prev,), 1.0))
                self.route_keys.append(k)
                self.route_biases.append(b)

        # Readout wires from ALL K + M nodes (enables direct 0-hop / 1-hop early exit per feature)
        n_total_sources = num_input_ports + num_nodes
        self.readout_topo = HardConcreteGate((n_total_sources,), init_prob=0.85)
        if use_dynamic_routing:
            self.readout_keys = nn.Parameter(
                torch.randn(n_total_sources, state_dim) * (0.15 / math.sqrt(state_dim))
            )
            self.readout_biases = nn.Parameter(torch.full((n_total_sources,), 1.0))
        else:
            self.register_parameter("readout_keys", None)
            self.register_parameter("readout_biases", None)

        readout_in_dim = state_dim if agg_mode == "sum" else n_total_sources * state_dim
        if fractal_readout:
            self.readout_node: FractalNode | None = FractalNode(
                in_dim=readout_in_dim,
                hidden_dim=node_hidden,
                out_dim=out_dim,
                depth=depth,
                child_nodes=child_nodes,
                child_state_dim=child_state_dim if child_state_dim is not None else state_dim,
                child_hidden_dim=child_hidden_dim if child_hidden_dim is not None else node_hidden,
                child_agg_mode=agg_mode,
                name=f"{prefix}.out",
            )
            if zero_init_readout:
                nn.init.zeros_(self.readout_node.fc2.weight)
                nn.init.zeros_(self.readout_node.fc2.bias)
                if self.readout_node.skip is not None:
                    nn.init.zeros_(self.readout_node.skip.weight)
            self.readout: nn.Linear | None = None
        else:
            self.readout_node = None
            self.readout = nn.Linear(readout_in_dim, out_dim)
            if zero_init_readout:
                nn.init.zeros_(self.readout.weight)
                nn.init.zeros_(self.readout.bias)
            else:
                nn.init.kaiming_uniform_(self.readout.weight, a=0.1)
                nn.init.zeros_(self.readout.bias)

    def _aggregate_inputs(
        self,
        states: list[torch.Tensor],
        z: torch.Tensor,
        keys: nn.Parameter | None,
        biases: nn.Parameter | None,
    ) -> tuple[torch.Tensor, float, int]:
        """
        Aggregates predecessor states `states` (list of (B, d)) using topology gate `z` (P,)
        and optional input-dependent routing gates.
        Returns: (aggregated_tensor, active_routing_flops, num_active_wires).
        """
        stacked = torch.stack(states, dim=1)  # (B, P, d)
        active_mask = (z > 0.0)
        n_active = int(active_mask.sum().item())

        if self.use_dynamic_routing and keys is not None and biases is not None:
            # Dynamic per-sample wire weight: sigmoid(h_i . k_{i->j} + b_{i->j})
            logits = (stacked * keys.unsqueeze(0)).sum(dim=-1) + biases.unsqueeze(0)  # (B, P)
            r = torch.sigmoid(logits)
            alpha = z.unsqueeze(0) * r  # (B, P)
            # Only structurally active wires need their dot product computed
            route_flops = float(n_active * 2 * self.state_dim)
        else:
            alpha = z.unsqueeze(0).expand(stacked.size(0), -1)  # (B, P)
            route_flops = 0.0

        weighted = stacked * alpha.unsqueeze(-1)  # (B, P, d)
        if self.agg_mode == "sum":
            agg = weighted.sum(dim=1)  # (B, d)
            agg_flops = float(n_active * 2 * self.state_dim)
        else:
            agg = weighted.reshape(stacked.size(0), -1)  # (B, P*d)
            agg_flops = float(n_active * self.state_dim)
        return agg, route_flops + agg_flops, n_active

    def estimate_max_flops(self) -> float:
        flops = float(self.num_input_ports * 2 * self.port_in_dim * self.state_dim)
        for m, node in enumerate(self.nodes):
            n_prev = self.num_input_ports + m
            flops += n_prev * (4 if self.use_dynamic_routing else 2) * self.state_dim
            flops += node.coarse_flops_per_sample()
        n_tot = self.num_input_ports + self.num_nodes
        flops += n_tot * (4 if self.use_dynamic_routing else 2) * self.state_dim
        readout_in = self.state_dim if self.agg_mode == "sum" else n_tot * self.state_dim
        flops += float(2 * readout_in * self.out_dim)
        return flops

    def forward(
        self, x: torch.Tensor, return_stats: bool = False, raw_x: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, DAGStats]:
        B = x.size(0)
        device = x.device
        dtype = x.dtype
        root_raw = x if (raw_x is None and self.depth == 0) else raw_x

        # 1. Encode input ports
        states: list[torch.Tensor] = []
        for p_idx, port in enumerate(self.input_ports):
            chunk = x[:, p_idx * self.port_in_dim : (p_idx + 1) * self.port_in_dim]
            states.append(port(chunk))

        port_flops = float(self.num_input_ports * 2 * self.port_in_dim * self.state_dim)
        active_flops = port_flops
        total_flops = port_flops
        l0_topo = torch.zeros((), device=device, dtype=dtype)
        zoom_cost = torch.zeros((), device=device, dtype=dtype)
        active_wires = 0
        total_wires = 0
        zoom_rates: dict[str, float] = {}

        # 2. Evaluate topological compute nodes
        for m, node in enumerate(self.nodes):
            n_prev = self.num_input_ports + m
            total_wires += n_prev

            gate_mod: HardConcreteGate = self.topo_gates[m]  # type: ignore[assignment]
            z = gate_mod()
            l0_topo = l0_topo + gate_mod.expected_l0()

            keys = self.route_keys[m] if self.use_dynamic_routing else None
            biases = self.route_biases[m] if self.use_dynamic_routing else None
            agg, wire_flops, n_act = self._aggregate_inputs(states, z, keys, biases)
            active_wires += n_act
            active_flops += wire_flops
            total_flops += float(n_prev * (4 if self.use_dynamic_routing else 2) * self.state_dim)

            # If a node has zero active incoming wires at eval, skip running the node completely
            if not self.training and n_act == 0:
                h_m = torch.zeros(B, self.state_dim, device=device, dtype=dtype)
                total_flops += node.coarse_flops_per_sample()
            else:
                h_m, n_stats = node(agg, raw_x=root_raw)
                active_flops += n_stats.active_flops
                total_flops += n_stats.total_flops
                l0_topo = l0_topo + n_stats.l0_topo
                zoom_cost = zoom_cost + n_stats.zoom_cost
                zoom_rates.update(n_stats.zoom_rates)

            states.append(h_m)

        # 3. Output readout across all K + M nodes
        n_tot = self.num_input_ports + self.num_nodes
        total_wires += n_tot
        z_out = self.readout_topo()
        l0_topo = l0_topo + self.readout_topo.expected_l0()
        agg_out, wire_flops, n_act = self._aggregate_inputs(
            states, z_out, self.readout_keys, self.readout_biases
        )
        active_wires += n_act
        active_flops += wire_flops
        total_flops += float(n_tot * (4 if self.use_dynamic_routing else 2) * self.state_dim)

        if self.readout_node is not None:
            out, out_stats = self.readout_node(agg_out, raw_x=root_raw)
            active_flops += out_stats.active_flops
            total_flops += out_stats.total_flops
            l0_topo = l0_topo + out_stats.l0_topo
            zoom_cost = zoom_cost + out_stats.zoom_cost
            zoom_rates.update(out_stats.zoom_rates)
        else:
            assert self.readout is not None
            out = self.readout(agg_out)
            if self.agg_mode == "sum":
                readout_active_flops = float(2 * self.state_dim * self.out_dim) if n_act > 0 else 0.0
                readout_total_flops = float(2 * self.state_dim * self.out_dim)
            else:
                readout_active_flops = float(2 * n_act * self.state_dim * self.out_dim)
                readout_total_flops = float(2 * n_tot * self.state_dim * self.out_dim)
            active_flops += readout_active_flops
            total_flops += readout_total_flops

        if not return_stats:
            return out

        return out, DAGStats(
            active_flops=active_flops,
            total_flops=total_flops,
            l0_topo=l0_topo,
            zoom_cost=zoom_cost,
            active_wires=active_wires,
            total_wires=total_wires,
            zoom_rates=zoom_rates,
        )

    @torch.no_grad()
    def update_conflict_stats(self, decay: float = 0.9):
        for node in self.nodes:
            node.update_conflict_stats(decay=decay)
        if self.readout_node is not None:
            self.readout_node.update_conflict_stats(decay=decay)

    def get_all_leaves(self) -> list[FractalNode]:
        leaves: list[FractalNode] = []
        for node in self.nodes:
            if not node.is_subdivided:
                leaves.append(node)
            elif node.sub_dag is not None:
                leaves.extend(node.sub_dag.get_all_leaves())
        if self.readout_node is not None:
            if not self.readout_node.is_subdivided:
                leaves.append(self.readout_node)
            elif self.readout_node.sub_dag is not None:
                leaves.extend(self.readout_node.sub_dag.get_all_leaves())
        return leaves

    def max_depth(self) -> int:
        depths = [node.max_depth() for node in self.nodes]
        if self.readout_node is not None:
            depths.append(self.readout_node.max_depth())
        return max(depths, default=self.depth)

    def set_gate_noise(self, scale: float):
        """Sets sampling noise scale on all HardConcreteGate & ConditionalZoomGate submodules."""
        from wirenet.gates import ConditionalZoomGate

        for mod in self.modules():
            if isinstance(mod, (HardConcreteGate, ConditionalZoomGate)):
                mod.noise_scale = scale

    def step_zoom_warmups(self):
        """Decrements warmup_epochs_left on all ConditionalZoomGate submodules by 1."""
        from wirenet.gates import ConditionalZoomGate

        for mod in self.modules():
            if isinstance(mod, ConditionalZoomGate) and mod.warmup_epochs_left > 0:
                mod.warmup_epochs_left -= 1

    @torch.no_grad()
    def subdivide_highest_conflict(
        self,
        optimizer: torch.optim.Optimizer,
        max_depth: int = 2,
        min_conflict: float = 0.0,
        zoom_warmup_epochs: int = 15,
    ) -> tuple[str | None, float]:
        """
        Finds the leaf node (with depth < max_depth) having the highest gradient-conflict score,
        subdivides it function-preservingly, and registers ONLY the new parameters with AdamW
        (preserving all existing momentum states!).
        """
        candidates = [leaf for leaf in self.get_all_leaves() if leaf.depth < max_depth]
        if not candidates:
            return None, 0.0

        scored = [(leaf.conflict_score(), leaf) for leaf in candidates]
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_leaf = scored[0]
        if best_score <= min_conflict:
            return None, best_score

        new_params = best_leaf.subdivide(zoom_warmup_epochs=zoom_warmup_epochs)
        if new_params:
            base_group = optimizer.param_groups[0]
            optimizer.add_param_group(
                {
                    "params": new_params,
                    "lr": base_group["lr"],
                    "weight_decay": base_group.get("weight_decay", 0.0),
                }
            )
        return best_leaf.name, best_score

    def freeze_all_parameters(self):
        """Freezes every parameter currently in the DAG and sets all gates to deterministic mode."""
        for p in self.parameters():
            p.requires_grad = False
        self.set_gate_noise(0.0)

    def get_frontier_leaves(self) -> list[FractalNode]:
        """Returns leaf nodes at the deepest current fractal level (active frontier)."""
        leaves = self.get_all_leaves()
        if not leaves:
            return []
        d_max = max(leaf.depth for leaf in leaves)
        return [leaf for leaf in leaves if leaf.depth == d_max]

    @torch.no_grad()
    def capture_frontier_activations(self, x: torch.Tensor, batch_size: int = 512) -> dict[str, torch.Tensor]:
        """
        Runs a single eval pass over `x` (current task's training data) and records the local
        input activations entering each frontier leaf node (used to fit NoveltyEnvelope without
        storing any raw replay data).
        """
        was_training = self.training
        self.eval()
        frontier = self.get_frontier_leaves()
        for leaf in frontier:
            leaf.start_capture()

        for start in range(0, x.size(0), batch_size):
            _ = self(x[start : start + batch_size])

        captured: dict[str, torch.Tensor] = {}
        for leaf in frontier:
            acts = leaf.stop_capture()
            if acts is not None and acts.size(0) > 0:
                captured[leaf.name] = acts

        if was_training:
            self.train()
        return captured

    @torch.no_grad()
    def expand_frontier_for_new_task(
        self,
        captured_activations: dict[str, torch.Tensor] | None = None,
        use_novelty_envelope: bool = True,
        use_learned_zoom_gate: bool = True,
        num_prototypes: int = 12,
        lo_quantile: float = 0.85,
        margin_scale: float = 1.6,
        zoom_warmup_epochs: int = 0,
        target_index: int = -1,
    ) -> tuple[str, list[nn.Parameter]]:
        """
        Freezes all existing parameters and subdivides one frontier leaf (default: the richest
        downstream frontier node `target_index=-1`) into a new child WireDAG (depth d -> d+1)
        protected by a NoveltyEnvelope fitted on the prior task's activations.
        Returns `(subdivided_node_name, new_trainable_params)`.
        """
        frontier = self.get_frontier_leaves()
        if not frontier:
            raise RuntimeError("No frontier leaves available to subdivide.")
        target = frontier[target_index]
        self.freeze_all_parameters()

        acts = (
            captured_activations.get(target.name)
            if (use_novelty_envelope and captured_activations is not None)
            else None
        )
        new_params = target.subdivide(
            zoom_warmup_epochs=zoom_warmup_epochs,
            freeze_coarse=True,
            novelty_activations=acts,
            raw_in_dim=self.in_dim,
            num_prototypes=num_prototypes,
            lo_quantile=lo_quantile,
            margin_scale=margin_scale,
            use_learned_zoom_gate=use_learned_zoom_gate,
            child_fractal_readout=self.fractal_readout,
        )
        # Keep gates deterministic inside new child WireDAGs for low-variance continual updates
        if target.sub_dag is not None:
            target.sub_dag.set_gate_noise(0.0)
        return target.name, new_params

    @torch.no_grad()
    def get_topology_matrix(self) -> torch.Tensor:
        """
        Returns a (K + M + 1, K + M + 1) matrix of deterministic eval topology gates z_{i->j},
        where rows are senders (ports 0..K-1, nodes K..K+M-1) and cols are receivers
        (nodes K..K+M-1, readout K+M).
        """
        was_training = self.training
        self.eval()
        K, M = self.num_input_ports, self.num_nodes
        N = K + M + 1
        mat = torch.zeros(N, N)
        for m, gate_mod in enumerate(self.topo_gates):
            z = gate_mod().detach().cpu()  # type: ignore[operator]
            mat[: K + m, K + m] = z
        mat[: K + M, K + M] = self.readout_topo().detach().cpu()
        if was_training:
            self.train()
        return mat
