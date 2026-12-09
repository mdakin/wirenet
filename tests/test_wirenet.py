import torch
import torch.nn as nn
import torch.nn.functional as F

from wirenet import (
    ConflictMonitor,
    FlatMoE,
    LocalizedZoomGate,
    MultiScaleFourierMLP,
    NeuralAMRNet,
    ResNetMLP,
    compute_error_kurtosis,
    count_parameters,
)


def test_exact_within_batch_conflict_matches_per_sample_backprop():
    """
    Verify ConflictMonitor's O(B*(D_in+D_out)) hook identity matches brute-force
    sample-by-sample backpropagation to numerical precision across a multi-layer MLP.
    """
    torch.manual_seed(42)
    net = nn.Sequential(
        nn.Linear(6, 12),
        nn.LayerNorm(12),
        nn.SiLU(),
        nn.Linear(12, 8),
        nn.SiLU(),
        nn.Linear(8, 2),
    )
    B = 16
    x = torch.randn(B, 6)
    y = torch.randn(B, 2)

    # 1. Brute-force individual per-sample gradients
    per_sample_grads = []
    for i in range(B):
        net.zero_grad()
        li = F.mse_loss(net(x[i : i + 1]), y[i : i + 1])
        li.backward()
        gi = torch.cat(
            [
                p.grad.reshape(-1)
                for m in net.modules()
                if isinstance(m, nn.Linear)
                for p in (m.weight, m.bias)
                if p is not None and p.grad is not None
            ]
        )
        per_sample_grads.append(gi)

    G = torch.stack(per_sample_grads, dim=0)  # (B, P)
    expected_sample_sq = float((G * G).sum(dim=1).mean().item())
    g_mean = G.mean(dim=0)
    expected_mean_sq = float((g_mean * g_mean).sum().item())
    expected_ratio = 1.0 - expected_mean_sq / (expected_sample_sq + 1e-12)

    # 2. Single-pass ConflictMonitor hook computation
    net.zero_grad()
    mon = ConflictMonitor(net, ema_decay=0.0)
    pred = net(x)
    err_sq = ((pred - y) ** 2).mean(dim=-1)
    err_sq.mean().backward()
    stats = mon.step(err_sq)
    mon.remove()

    assert abs(stats.mean_grad_norm_sq - expected_mean_sq) / (expected_mean_sq + 1e-8) < 1e-4
    assert abs(stats.mean_sample_grad_norm_sq - expected_sample_sq) / (expected_sample_sq + 1e-8) < 1e-4
    assert abs(stats.conflict_ratio - expected_ratio) < 1e-4


def test_error_kurtosis_separates_gaussian_noise_from_localized_pocket():
    """Homoscedastic Gaussian noise has kurtosis ~3.0; a 10% localized pocket has kurtosis >> 4.5."""
    torch.manual_seed(0)
    noise = torch.randn(20_000) * 0.5
    k_gauss = compute_error_kurtosis(noise ** 2)
    assert 2.7 < k_gauss < 3.3, f"Expected Gaussian kurtosis ~3.0, got {k_gauss:.2f}"

    # 10% localized sharp pocket + tiny smooth residual elsewhere
    pocket_err = torch.randn(20_000) * 0.02
    pocket_err[:2_000] = torch.randn(2_000) * 1.0
    k_pocket = compute_error_kurtosis(pocket_err ** 2)
    assert k_pocket > 15.0, f"Expected high localized kurtosis > 15, got {k_pocket:.2f}"


def test_function_preserving_recursive_subdivision():
    """Subdividing d=0 -> d=1 -> d=2 must preserve model outputs identically (0.0 jump)."""
    torch.manual_seed(1)
    model = NeuralAMRNet(in_dim=5, out_dim=2, coarse_width=16, refine_width=16, max_levels=2)
    model.eval()
    x = torch.randn(24, 5)

    with torch.no_grad():
        y0 = model(x)

    model.subdivide()
    model.eval()
    with torch.no_grad():
        y1 = model(x)
    assert torch.allclose(y0, y1, atol=1e-7), f"Max diff after d=1: {(y0 - y1).abs().max()}"

    model.subdivide()
    model.eval()
    with torch.no_grad():
        y2 = model(x)
    assert torch.allclose(y0, y2, atol=1e-7), f"Max diff after d=2: {(y0 - y2).abs().max()}"
    assert model.num_refinement_levels == 2


def test_decoupled_training_matches_nested_conditional_inference_and_skips_flops():
    """
    Verify:
      1. Coarse parameters receive zero gradient from child refinement branches when detach_coarse=True.
      2. Nested conditional early-exit inference matches training prediction identically.
      3. Closing a parent gate g_1 == 0 skips BOTH refine_1 AND gate_2 / refine_2 FLOPs.
    """
    torch.manual_seed(2)
    model = NeuralAMRNet(in_dim=4, out_dim=1, coarse_width=16, refine_width=16, max_levels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.subdivide(opt)
    model.subdivide(opt)

    x = torch.randn(32, 4)
    y = torch.sin(x[:, :1] * 3.0)

    # Take 3 steps so zero-init heads become non-zero
    for _ in range(3):
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        model.update_conflict_stats()
        opt.step()

    model.eval()
    with torch.no_grad():
        _, y_train_path = model.compute_training_loss(x, y)
        y_infer_path, stats_open = model(x, return_stats=True)
    assert torch.allclose(y_train_path, y_infer_path, atol=1e-6)

    # Verify coarse gradients are completely independent of child heads
    model.train()
    opt.zero_grad()
    loss_a, _ = model.compute_training_loss(x, y)
    loss_a.backward()
    g_coarse_a = model.coarse.in_proj.weight.grad.detach().clone()

    with torch.no_grad():
        model.levels[0].core.head.weight.mul_(5.0)
    opt.zero_grad()
    loss_b, _ = model.compute_training_loss(x, y)
    loss_b.backward()
    g_coarse_b = model.coarse.in_proj.weight.grad.detach().clone()
    assert torch.allclose(g_coarse_a, g_coarse_b, atol=1e-7), "Coarse trunk leaked gradients from child!"

    # Force Level-1 gate closed everywhere -> must skip Level-1 core AND Level-2 gate + core
    with torch.no_grad():
        assert model.levels[0].gate is not None
        model.levels[0].gate.fc3.weight.zero_()
        model.levels[0].gate.fc3.bias.fill_(-10.0)

    model.eval()
    with torch.no_grad():
        _, stats_closed = model(x, return_stats=True)

    expected_min_flops = model.coarse.flops_per_sample() + model.levels[0].gate.flops_per_sample()
    assert stats_closed.level_zoom_rates == [0.0, 0.0]
    assert abs(stats_closed.active_flops - expected_min_flops) < 1e-4
    assert stats_closed.active_flops < 0.45 * stats_open.max_flops


def test_null_control_refuses_subdivision_on_pure_homoscedastic_noise():
    """On an already-fit constant + IID Gaussian noise target, kurtosis ~3.0 must block subdivision."""
    torch.manual_seed(7)
    model = NeuralAMRNet(in_dim=4, out_dim=1, coarse_width=16, max_levels=2)
    with torch.no_grad():
        model.coarse.head.weight.zero_()
        model.coarse.head.bias.zero_()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for _ in range(30):
        x = torch.randn(512, 4)
        y = torch.randn(512, 1) * 0.25  # pure unpredictable Gaussian noise
        opt.zero_grad()
        loss, _ = model.compute_training_loss(x, y)
        loss.backward()
        model.update_conflict_stats()
        model.step_epoch()

    did_split = model.maybe_subdivide(
        epoch=30,
        optimizer=opt,
        min_epochs_before_split=20,
        min_conflict_ratio=0.75,
        min_error_kurtosis=4.2,
    )
    assert not did_split, f"Should NOT subdivide on pure Gaussian noise! Stats: {model.conflict_monitor.stats()}"


def test_gates_and_baselines_shapes_and_flops():
    x = torch.randn(10, 8)
    h = torch.randn(10, 16)
    gate = LocalizedZoomGate(in_dim=8, feat_dim=16, hidden_dim=12, init_bias=-5.0)
    g, z = gate(x, h)
    assert (g == 0.0).all() and (z < 0.0).all()

    res = ResNetMLP(8, 1, width=24, num_blocks=2)
    fmlp = MultiScaleFourierMLP(8, 1, width=24, num_blocks=2)
    moe = FlatMoE(8, 1, num_experts=4, top_k=2, expert_hidden=16)

    assert res(x).shape == (10, 1) and res.flops_per_sample() > 0
    assert fmlp(x).shape == (10, 1) and fmlp.flops_per_sample() > 0
    m_out, m_lb = moe(x)
    assert m_out.shape == (10, 1) and m_lb.item() > 0 and moe.active_flops_per_sample() > 0
    assert count_parameters(res) > 0


def test_importance_weighted_active_amr_loss():
    """Verify sample_weights in compute_training_loss preserves exact equivalence when uniform and scales coarse/gate loss cleanly."""
    torch.manual_seed(19)
    model = NeuralAMRNet(in_dim=6, out_dim=2, coarse_width=16, refine_width=16, max_levels=2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.subdivide(opt)

    x = torch.randn(32, 6)
    y = torch.randn(32, 2)
    w_uni = torch.ones(32)

    loss_no_w, pred_a = model.compute_training_loss(x, y)
    loss_uni_w, pred_b = model.compute_training_loss(x, y, sample_weights=w_uni)
    assert torch.allclose(loss_no_w, loss_uni_w, atol=1e-5)
    assert torch.allclose(pred_a, pred_b, atol=1e-6)

    w_is = torch.cat([torch.ones(16), torch.full((16,), 0.15)])
    opt.zero_grad()
    loss_is, _ = model.compute_training_loss(x, y, sample_weights=w_is)
    loss_is.backward()
    model.clip_gradients(2.0)
    assert model.coarse.in_proj.weight.grad is not None
    assert model.levels[0].core.head.weight.grad is not None

