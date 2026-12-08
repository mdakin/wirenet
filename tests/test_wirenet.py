import torch
from wirenet import (
    DenseNetMLP,
    FlatMoE,
    GatedResNetMLP,
    ResNetMLP,
    WireDAG,
    count_parameters,
)


def test_function_preserving_recursive_subdivision():
    """Subdividing depth 0->1 and 1->2 must preserve model outputs to numerical precision."""
    torch.manual_seed(0)
    model = WireDAG(in_dim=4, out_dim=1, num_nodes=3, state_dim=8, node_hidden=8, child_nodes=2)
    model.eval()
    x = torch.randn(16, 4)

    with torch.no_grad():
        y0 = model(x)

    # Subdivide node 0 (depth 0 -> 1)
    model.nodes[0].subdivide()
    model.eval()
    with torch.no_grad():
        y1 = model(x)
    assert torch.allclose(y0, y1, atol=1e-6), f"Max diff after d=1 subdivide: {(y0 - y1).abs().max()}"
    assert model.max_depth() == 1

    # Subdivide a child inside node 0 (depth 1 -> 2)
    assert model.nodes[0].sub_dag is not None
    model.nodes[0].sub_dag.nodes[0].subdivide()
    model.eval()
    with torch.no_grad():
        y2 = model(x)
    assert torch.allclose(y0, y2, atol=1e-6), f"Max diff after d=2 subdivide: {(y0 - y2).abs().max()}"
    assert model.max_depth() == 2


def test_gradients_flow_into_zero_init_subdag():
    """Verify zero-init readout still allows full gradient flow into sub_dag and zoom_gate within 2 steps."""
    torch.manual_seed(1)
    model = WireDAG(in_dim=3, out_dim=1, num_nodes=3, state_dim=8, node_hidden=8, child_nodes=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(32, 3)
    y = torch.sin(x[:, :1] * 3.0)

    # Warm up conflict stats
    for _ in range(8):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        model.update_conflict_stats()
        opt.step()

    name, score = model.subdivide_highest_conflict(opt, max_depth=2, zoom_warmup_epochs=0)
    assert name is not None and score > 0.0

    # Two steps: step 1 wakes up sub_dag.readout, step 2 propagates into child nodes & zoom_gate
    for _ in range(2):
        opt.zero_grad()
        pred, stats = model(x, return_stats=True)
        loss = ((pred - y) ** 2).mean() + 1e-3 * stats.zoom_cost
        loss.backward()
        opt.step()

    sub_node = next(n for n in model.nodes if n.is_subdivided)
    assert sub_node.sub_dag is not None and sub_node.zoom_gate is not None
    assert sub_node.sub_dag.readout.weight.abs().sum().item() > 0.0
    assert sub_node.sub_dag.nodes[0].fc1.weight.grad is not None
    assert sub_node.sub_dag.nodes[0].fc1.weight.grad.abs().sum().item() > 0.0
    assert sub_node.zoom_gate.fc1.weight.grad is not None


def test_conditional_zoom_skips_flops_at_eval():
    """When zoom_gate outputs 0.0 on easy samples, active FLOPs must drop below total FLOPs."""
    torch.manual_seed(2)
    model = WireDAG(in_dim=2, out_dim=1, num_nodes=2, state_dim=8, node_hidden=8, child_nodes=3)
    model.nodes[0].subdivide()
    assert model.nodes[0].zoom_gate is not None
    # Force zoom gate OFF everywhere
    with torch.no_grad():
        model.nodes[0].zoom_gate.fc2.weight.zero_()
        model.nodes[0].zoom_gate.fc2.bias.fill_(-10.0)

    model.eval()
    x = torch.randn(32, 2)
    with torch.no_grad():
        _, stats = model(x, return_stats=True)
    assert stats.zoom_rates["root.n0"] == 0.0
    assert stats.active_flops < stats.total_flops


def test_agg_modes_and_multi_port_inputs():
    torch.manual_seed(3)
    for agg_mode in ("sum", "concat"):
        model = WireDAG(
            in_dim=16,
            out_dim=2,
            num_nodes=4,
            state_dim=8,
            node_hidden=8,
            num_input_ports=4,
            agg_mode=agg_mode,
        )
        x = torch.randn(10, 16)
        out, stats = model(x, return_stats=True)
        assert out.shape == (10, 2)
        assert stats.active_flops > 0
        mat = model.get_topology_matrix()
        assert mat.shape == (9, 9)


def test_baselines_run_and_report_flops():
    x = torch.randn(8, 16)
    res = ResNetMLP(16, 1, width=24, num_blocks=2)
    dense = DenseNetMLP(16, 1, growth_rate=12, num_layers=3)
    gated = GatedResNetMLP(16, 1, width=24, num_blocks=2, num_groups=4)
    moe = FlatMoE(16, 1, num_experts=4, top_k=2, expert_hidden=16)

    assert res(x).shape == (8, 1) and res.flops_per_sample() > 0
    assert dense(x).shape == (8, 1) and dense.flops_per_sample() > 0
    g_out, g_l0 = gated(x)
    assert g_out.shape == (8, 1) and g_l0.item() > 0 and gated.active_flops_per_sample() > 0
    m_out, m_lb = moe(x)
    assert m_out.shape == (8, 1) and m_lb.item() > 0 and moe.active_flops_per_sample() > 0
    assert count_parameters(res) > 0


def test_continual_novelty_expansion_zero_forgetting():
    """Verify frozen fractal expansion preserves Task-0 outputs while adapting cleanly to Task-1."""
    torch.manual_seed(7)
    model = WireDAG(in_dim=8, out_dim=4, num_nodes=3, state_dim=12, node_hidden=12, child_nodes=2)
    model.set_gate_noise(0.0)

    # Task 0 data around -3, Task 1 data around +3
    x0 = torch.randn(128, 8) - 3.0
    x1 = torch.randn(128, 8) + 3.0

    # Capture Task 0 frontier activations and expand to depth 1
    captured = model.capture_frontier_activations(x0)
    model.eval()
    with torch.no_grad():
        y0_before = model(x0)

    node_name, new_params = model.expand_frontier_for_new_task(
        captured_activations=captured,
        use_novelty_envelope=True,
        num_prototypes=4,
        lo_quantile=0.95,
    )
    assert node_name == "root.n2"
    assert model.max_depth() == 1
    assert len(new_params) > 0
    # All previous parameters must be frozen
    assert not model.readout.weight.requires_grad
    assert not model.nodes[0].fc1.weight.requires_grad

    # Train new child branch heavily on Task 1
    opt = torch.optim.AdamW(new_params, lr=2e-2)
    y1_target = torch.randint(0, 4, (128,))
    for _ in range(15):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x1), y1_target)
        loss.backward()
        opt.step()

    # Check that Task 0 outputs on in-distribution samples are nearly untouched (zero forgetting)
    # while Task 1 triggers high zoom rate
    model.eval()
    with torch.no_grad():
        y0_after, stats0 = model(x0, return_stats=True)
        _, stats1 = model(x1, return_stats=True)

    # At lo_quantile=0.95, >=90% of x0 samples should skip the child completely
    assert stats0.zoom_rates["root.n2"] <= 0.10
    assert stats1.zoom_rates["root.n2"] >= 0.90
    assert (y0_before - y0_after).abs().median().item() < 1e-6


def test_fractal_binary_tree_depth_and_flops():
    """Verify binary FractalTreeWireNet stays O(log2 T) depth and beats linear chain on active FLOPs."""
    from wirenet import FractalTreeWireNet

    torch.manual_seed(9)
    chain = FractalTreeWireNet(in_dim=8, out_dim=4, state_dim=12, node_hidden=12, max_children=1)
    tree = FractalTreeWireNet(in_dim=8, out_dim=4, state_dim=12, node_hidden=12, max_children=2)

    # 7 distinct task clusters
    centers = [torch.randn(8) * 4.0 for _ in range(7)]
    xs = [torch.randn(64, 8) + c for c in centers]

    chain.finish_current_task(xs[0], num_prototypes=4)
    tree.finish_current_task(xs[0], num_prototypes=4)
    for t in range(1, 7):
        chain.spawn_child_for_new_task(xs[t], task_id=t)
        chain.finish_current_task(xs[t], num_prototypes=4)
        tree.spawn_child_for_new_task(xs[t], task_id=t)
        tree.finish_current_task(xs[t], num_prototypes=4)

    chain.eval()
    tree.eval()
    with torch.no_grad():
        _, c_stats = chain(xs[6], return_stats=True)
        _, t_stats = tree(xs[6], return_stats=True)

    assert c_stats.max_depth == 6
    assert t_stats.max_depth == 2  # 1 + 2 + 4 = 7 nodes -> depth 2!
    assert t_stats.active_flops < c_stats.active_flops


def test_prototree_task_free_split_and_revisit():
    """Verify ProtoTreeNet discovers 3 regimes with zero boundary labels and ignores a revisit."""
    from wirenet import ProtoTreeNet

    torch.manual_seed(11)
    model = ProtoTreeNet(
        in_dim=12,
        out_dim=4,
        width=32,
        lora_rank=4,
        num_prototypes=4,
        backbone_warmup_batches=12,
        min_leaf_batches=15,
        drift_patience=2,
        lr=1.5e-2,
    )

    # 3 clearly separated regimes with conflicting class rules
    centers = [torch.zeros(12), torch.zeros(12), torch.zeros(12)]
    centers[0][0] = 5.0
    centers[1][1] = 5.0
    centers[2][2] = 5.0

    def make_regime(idx: int, n: int = 256):
        z = torch.randn(n, 12) * 0.4
        x = z + centers[idx]
        # Conflicting labels across regimes
        if idx == 0:
            y = ((z[:, 3] > 0).long() * 2 + (z[:, 4] > 0).long())
        elif idx == 1:
            y = ((z[:, 3] < 0).long() * 2 + (z[:, 4] > 0).long())
        else:
            y = ((z[:, 3] > 0).long() * 2 + (z[:, 4] < 0).long())
        return x, y

    r0 = make_regime(0)
    r1 = make_regime(1)
    r2 = make_regime(2)

    # Stream: R0 -> R1 -> R0 (revisit!) -> R2 with ZERO boundary hints
    for rx, ry in [r0, r1, r0, r2]:
        n_epochs = 8 if (rx is not r0 or model.total_batches_seen == 0) else 4
        for _ in range(n_epochs):
            for s in range(0, rx.size(0), 64):
                model.observe_batch(rx[s : s + 64], ry[s : s + 64])

    model.freeze_active_leaf()
    assert len(model.leaves) == 3, f"Expected 3 discovered leaves (no revisit duplicate), got {len(model.leaves)}"
    assert model.revisit_batches > 0
    assert model.router.height == 2  # ceil(log2(3)) = 2

    model.eval()
    with torch.no_grad():
        for idx, (rx, ry) in enumerate([r0, r1, r2]):
            acc = (model(rx).argmax(dim=-1) == ry).float().mean().item()
            assert acc > 0.80, f"Regime {idx} accuracy too low: {acc:.2f}"


def test_balanced_proto_router_log_scaling():
    """Verify 16-leaf BalancedProtoRouter has exact height 4 and far fewer routing FLOPs than flat scan."""
    from wirenet import BalancedProtoRouter, NoveltyEnvelope

    torch.manual_seed(13)
    envs = []
    for k in range(16):
        env = NoveltyEnvelope(in_dim=64, num_prototypes=10)
        center = torch.zeros(64)
        center[k * 4 : (k + 1) * 4] = 4.0
        env.fit(torch.randn(100, 64) * 0.5 + center)
        envs.append(env)

    router = BalancedProtoRouter(summary_k=2)
    router.rebuild(envs)
    assert router.height == 4  # log2(16) == 4

    x = torch.randn(64, 64) * 0.5
    x[:, 0:4] += 4.0
    leaf_ids, _, tree_flops = router.route(x, beam_width=1)
    flat_flops = sum(e.flops_per_sample() for e in envs)
    assert tree_flops < 0.25 * flat_flops
    assert (leaf_ids == 0).float().mean().item() > 0.90



