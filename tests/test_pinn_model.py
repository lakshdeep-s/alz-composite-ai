"""Unit tests for the PyTorch Black-Box MLP and Composite PINN models."""

from pathlib import Path

import torch

from alz_composite_ai.data_prep import (
    create_subject_splits,
    load_and_clean_oasis,
    prepare_fold_data,
)
from alz_composite_ai.pinn_model import (
    AlzTrajectoryNet,
    TrainConfig,
    compute_masked_mse,
    compute_ode_residual_loss,
    train_trajectory_model,
)


def test_hard_initial_condition_exact_at_t_zero():
    """At t = 0, model must return [V_0, C_0] exactly by construction."""
    model = AlzTrajectoryNet(in_features=8, hidden_dim=32)
    x = torch.randn(10, 8)
    t = torch.zeros(10, 1)
    v0 = torch.full((10, 1), 0.74)
    c0 = torch.full((10, 1), 0.90)

    out = model(x, t, v0, c0)
    assert torch.allclose(out[:, 0:1], v0, atol=1e-7)
    assert torch.allclose(out[:, 1:2], c0, atol=1e-7)


def test_ode_residual_autograd_and_positive_rates():
    """Autograd ODE residual must be finite and backprop gradients to backbone & rate head."""
    model = AlzTrajectoryNet(in_features=8, hidden_dim=32)
    x = torch.randn(16, 8)
    t = torch.rand(16, 1) * 4.0
    v0 = torch.full((16, 1), 0.75)
    c0 = torch.full((16, 1), 0.85)

    k_v, k_c = model.predict_rates(x)
    assert torch.all(k_v > 0.0)
    assert torch.all(k_c > 0.0)

    loss_ode = compute_ode_residual_loss(model, x, t, v0, c0)
    assert torch.isfinite(loss_ode)
    loss_ode.backward()

    # Both the trajectory backbone and rate_head must receive gradients
    assert model.backbone[0].weight.grad is not None
    assert model.rate_head[0].weight.grad is not None


def test_masked_mse_ignores_missing_targets():
    """Zero-masked entries must not affect loss or gradients."""
    y_pred = torch.tensor([[0.70, 0.80], [0.72, 999.0]], requires_grad=True)
    y_true = torch.tensor([[0.70, 0.80], [0.72, 0.0]])
    y_mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])

    loss = compute_masked_mse(y_pred, y_true, y_mask)
    assert torch.isclose(loss, torch.tensor(0.0), atol=1e-7)
    loss.backward()
    assert y_pred.grad is not None
    assert torch.isclose(y_pred.grad[1, 1], torch.tensor(0.0), atol=1e-7)


def test_pinn_training_smoke_on_fold0():
    """Quick 10-epoch smoke test confirming end-to-end training on OASIS-2 Fold 0."""
    df = load_and_clean_oasis(Path("data/raw/oasis_longitudinal.csv"))
    splits = create_subject_splits(df, n_splits=5, random_state=42)
    fd = prepare_fold_data(df, splits, fold=0)

    cfg = TrainConfig(epochs=10, lambda_ode=1.0, n_colloc_per_subject=5)
    model = train_trajectory_model(fd, cfg, device=torch.device("cpu"))
    assert isinstance(model, AlzTrajectoryNet)
