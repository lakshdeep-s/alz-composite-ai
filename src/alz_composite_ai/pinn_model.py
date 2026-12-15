"""PyTorch Black-Box MLP (Model 2) and Composite PINN (Model 3) for OASIS-2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from alz_composite_ai.data_prep import (
    FoldData,
    load_and_clean_oasis,
    load_splits,
    prepare_fold_data,
    sample_collocation_times,
)
from alz_composite_ai.ode_models import compute_masked_metrics

# Fixed biological floor from Step 2 parameter-identifiability analysis
FIXED_V_MIN: float = 0.40


def set_seed(seed: int = 42) -> None:
    """Lock NumPy and PyTorch random seeds for reproducible training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Use CUDA GPU if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AlzTrajectoryNet(nn.Module):
    """Shared smooth Tanh MLP + patient-specific biological Rate Head.

    Hard initial-condition anchoring:
        V_hat(t) = V_0 + t * delta_V(x, t)
        C_hat(t) = C_0 + t * delta_C(x, t)
    Guarantees exact Visit 1 (t = 0) initial conditions by construction.
    """

    def __init__(self, in_features: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )
        # Patient-specific biological rate head: x (Visit 1 features) -> (k_v, k_c) > 0
        self.rate_head = nn.Sequential(
            nn.Linear(in_features, 16),
            nn.Tanh(),
            nn.Linear(16, 2),
        )
        # Initialize rate head bias near Step 2 global ODE values (k_v ~ 0.015, k_c ~ 0.30)
        nn.init.constant_(self.rate_head[-1].bias, -2.0)

    def predict_rates(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return strictly positive patient-specific rates (k_v, k_c)."""
        raw = self.rate_head(x)
        # Scale k_v into a realistic atrophy range (~0.005 - 0.15 / yr)
        k_v = 0.05 * F.softplus(raw[:, 0:1])
        k_c = 1.0 * F.softplus(raw[:, 1:2])
        return k_v, k_c

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        v0: torch.Tensor,
        c0: torch.Tensor,
    ) -> torch.Tensor:
        """Predict [V_hat(t), C_hat(t)] with exact hard anchoring at t = 0."""
        inp = torch.cat([x, t], dim=-1)
        delta = self.backbone(inp)
        v_hat = v0 + t * delta[:, 0:1]
        c_hat = c0 + t * delta[:, 1:2]
        return torch.cat([v_hat, c_hat], dim=-1)


@dataclass
class TrainConfig:
    """Hyperparameters shared by Model 2 (lambda_ode=0) and Model 3 (lambda_ode>0)."""

    epochs: int = 400
    lr: float = 3e-3
    weight_decay: float = 1e-4
    lambda_ode: float = 1.0
    n_colloc_per_subject: int = 30
    t_colloc_max: float = 5.0
    v_min: float = FIXED_V_MIN
    hidden_dim: int = 64
    seed: int = 42


def compute_masked_mse(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    y_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked MSE so missing targets (e.g. OAS2_0181 MMSE) contribute zero gradient."""
    sq_err = (y_pred - y_true) ** 2
    masked_sq_err = sq_err * y_mask
    return masked_sq_err.sum() / y_mask.sum().clamp(min=1.0)


def compute_ode_residual_loss(
    model: AlzTrajectoryNet,
    x_colloc: torch.Tensor,
    t_colloc: torch.Tensor,
    v0_colloc: torch.Tensor,
    c0_colloc: torch.Tensor,
    v_min: float = FIXED_V_MIN,
) -> torch.Tensor:
    """Compute coupled Alzheimer's ODE residual loss via PyTorch autograd."""
    t_req = t_colloc.detach().clone().requires_grad_(True)
    y_hat = model(x_colloc, t_req, v0_colloc, c0_colloc)
    v_hat = y_hat[:, 0:1]
    c_hat = y_hat[:, 1:2]

    dv_dt = torch.autograd.grad(
        outputs=v_hat.sum(),
        inputs=t_req,
        create_graph=True,
    )[0]
    dc_dt = torch.autograd.grad(
        outputs=c_hat.sum(),
        inputs=t_req,
        create_graph=True,
    )[0]

    k_v, k_c = model.predict_rates(x_colloc)
    rhs_v = -k_v * torch.clamp(v_hat - v_min, min=0.0)
    rhs_c = -k_c * torch.clamp(v0_colloc - v_hat, min=0.0) * torch.clamp(c_hat, min=0.0)

    res_v = dv_dt - rhs_v
    res_c = dc_dt - rhs_c
    return torch.mean(res_v**2 + res_c**2)


def train_trajectory_model(
    fold_data: FoldData,
    config: TrainConfig,
    device: torch.device | None = None,
) -> AlzTrajectoryNet:
    """Train Model 2 (lambda_ode == 0) or Model 3 (lambda_ode > 0) on one fold."""
    set_seed(config.seed + fold_data.fold)
    device = device or get_device()

    model = AlzTrajectoryNet(
        in_features=fold_data.X_train.shape[1],
        hidden_dim=config.hidden_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # Real visit tensors
    x_tr = torch.tensor(fold_data.X_train, dtype=torch.float32, device=device)
    t_tr = torch.tensor(fold_data.t_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(fold_data.y_train, dtype=torch.float32, device=device)
    m_tr = torch.tensor(fold_data.y_mask_train, dtype=torch.float32, device=device)
    v0_tr = torch.tensor(fold_data.v0_train, dtype=torch.float32, device=device)
    c0_tr = torch.tensor(fold_data.c0_train, dtype=torch.float32, device=device)

    # Build per-subject baseline tensors for virtual collocation points
    _, unique_idx = np.unique(fold_data.train_subject_ids, return_index=True)
    x_sub = fold_data.X_train[unique_idx]
    v0_sub = fold_data.v0_train[unique_idx]
    c0_sub = fold_data.c0_train[unique_idx]
    n_sub = len(unique_idx)

    n_col = config.n_colloc_per_subject
    x_col_np = np.repeat(x_sub, n_col, axis=0)
    v0_col_np = np.repeat(v0_sub, n_col, axis=0)
    c0_col_np = np.repeat(c0_sub, n_col, axis=0)
    t_col_np = sample_collocation_times(
        n_subjects=n_sub,
        n_points_per_subject=n_col,
        t_max=config.t_colloc_max,
        seed=config.seed + fold_data.fold,
    ).reshape(-1, 1)

    x_col = torch.tensor(x_col_np, dtype=torch.float32, device=device)
    t_col = torch.tensor(t_col_np, dtype=torch.float32, device=device)
    v0_col = torch.tensor(v0_col_np, dtype=torch.float32, device=device)
    c0_col = torch.tensor(c0_col_np, dtype=torch.float32, device=device)

    model.train()
    for _ in range(config.epochs):
        optimizer.zero_grad()

        y_pred = model(x_tr, t_tr, v0_tr, c0_tr)
        loss_data = compute_masked_mse(y_pred, y_tr, m_tr)

        if config.lambda_ode > 0.0:
            loss_ode = compute_ode_residual_loss(
                model, x_col, t_col, v0_col, c0_col, v_min=config.v_min
            )
            loss = loss_data + config.lambda_ode * loss_ode
        else:
            loss = loss_data

        loss.backward()
        optimizer.step()

    return model


@torch.no_grad()
def predict_trajectory_model(
    model: AlzTrajectoryNet,
    x_np: np.ndarray,
    t_np: np.ndarray,
    v0_np: np.ndarray,
    c0_np: np.ndarray,
    device: torch.device | None = None,
) -> np.ndarray:
    """Predict [V(t), C(t)] on NumPy arrays."""
    device = device or next(model.parameters()).device
    model.eval()
    x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
    t_t = torch.tensor(t_np, dtype=torch.float32, device=device)
    v0_t = torch.tensor(v0_np, dtype=torch.float32, device=device)
    c0_t = torch.tensor(c0_np, dtype=torch.float32, device=device)
    return model(x_t, t_t, v0_t, c0_t).cpu().numpy()


@torch.no_grad()
def evaluate_biological_plausibility(
    model: AlzTrajectoryNet,
    fold_data: FoldData,
    t_max: float = 5.0,
    n_grid: int = 100,
    regrowth_eps: float = 1e-4,
    v_min: float = FIXED_V_MIN,
) -> dict[str, float]:
    """Check dense trajectories [0, t_max] on unseen test subjects for biological violations."""
    device = next(model.parameters()).device
    model.eval()

    _, unique_idx = np.unique(fold_data.test_subject_ids, return_index=True)
    x_sub = fold_data.X_test[unique_idx]
    v0_sub = fold_data.v0_test[unique_idx]
    c0_sub = fold_data.c0_test[unique_idx]
    t_grid = np.linspace(0.0, t_max, n_grid, dtype=np.float32).reshape(-1, 1)

    regrowth_count = 0
    bounds_violations = 0
    total_points = len(unique_idx) * n_grid

    for i in range(len(unique_idx)):
        x_rep = np.repeat(x_sub[i : i + 1], n_grid, axis=0)
        v0_rep = np.repeat(v0_sub[i : i + 1], n_grid, axis=0)
        c0_rep = np.repeat(c0_sub[i : i + 1], n_grid, axis=0)
        traj = predict_trajectory_model(
            model, x_rep, t_grid, v0_rep, c0_rep, device=device
        )

        v_curve = traj[:, 0]
        c_curve = traj[:, 1]
        if np.any(np.diff(v_curve) > regrowth_eps):
            regrowth_count += 1
        bounds_violations += int(
            np.sum((v_curve < v_min) | (c_curve < 0.0) | (c_curve > 1.05))
        )

    return {
        "regrowth_violation_pct": 100.0 * regrowth_count / len(unique_idx),
        "bounds_violation_pct": 100.0 * bounds_violations / total_points,
    }


def main() -> None:
    """Benchmark Model 2 (Black-Box MLP) vs Model 3 (Composite PINN) across 5 folds."""
    device = get_device()
    print(f"Running PyTorch benchmark on device: {device}\n")

    df = load_and_clean_oasis(Path("data/raw/oasis_longitudinal.csv"))
    splits = load_splits(Path("data/processed/splits.json"))

    configs = {
        "Model 2: Black-Box MLP (lambda_ode=0.0)": TrainConfig(lambda_ode=0.0),
        "Model 3: Composite PINN (lambda_ode=1.0)": TrainConfig(lambda_ode=1.0),
    }

    for name, cfg in configs.items():
        fold_m, conv_m, plaus_m = [], [], []
        for fold in range(5):
            fd = prepare_fold_data(df, splits, fold=fold)
            model = train_trajectory_model(fd, cfg, device=device)
            preds_te = predict_trajectory_model(
                model, fd.X_test, fd.t_test, fd.v0_test, fd.c0_test, device=device
            )

            fold_m.append(
                compute_masked_metrics(fd.y_test, preds_te, fd.y_mask_test, fd.t_test)
            )
            is_conv = fd.test_groups == "Converted"
            conv_m.append(
                compute_masked_metrics(
                    fd.y_test[is_conv],
                    preds_te[is_conv],
                    fd.y_mask_test[is_conv],
                    fd.t_test[is_conv],
                )
            )
            plaus_m.append(evaluate_biological_plausibility(model, fd))

        print(f"=== {name} ===")
        for key, label in [
            ("nwbv_mae", "nWBV MAE"),
            ("nwbv_rmse", "nWBV RMSE"),
            ("mmse_mae", "MMSE MAE (0-30)"),
            ("mmse_rmse", "MMSE RMSE (0-30)"),
        ]:
            vals = [m[key] for m in fold_m]
            print(
                f"  All Test Patients  | {label:16s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}"
            )

        c_nwbv = [m["nwbv_mae"] for m in conv_m]
        c_mmse = [m["mmse_mae"] for m in conv_m]
        reg = [p["regrowth_violation_pct"] for p in plaus_m]
        bnd = [p["bounds_violation_pct"] for p in plaus_m]
        print(
            f"  Converted Subgroup | {'nWBV MAE':16s}: {np.mean(c_nwbv):.4f} ± {np.std(c_nwbv):.4f}"
        )
        print(
            f"  Converted Subgroup | {'MMSE MAE (0-30)':16s}: {np.mean(c_mmse):.4f} ± {np.std(c_mmse):.4f}"
        )
        print(
            f"  Plausibility       | Regrowth Viol.  : {np.mean(reg):.1f}% ± {np.std(reg):.1f}%"
        )
        print(
            f"  Plausibility       | Bounds Viol.    : {np.mean(bnd):.1f}% ± {np.std(bnd):.1f}%\n"
        )


if __name__ == "__main__":
    main()
