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
