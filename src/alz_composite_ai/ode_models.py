"""Coupled nonlinear Alzheimer's ODE model and leak-free Pure ODE baseline (Model 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from alz_composite_ai.data_prep import (
    FoldData,
    load_and_clean_oasis,
    load_splits,
    prepare_fold_data,
)
from alz_composite_ai.solvers import integrate_rk4_at_times


@dataclass
class ODEParams:
    """Interpretable mechanistic parameters for Alzheimer's atrophy & cognitive decline."""

    k_v: float  # Brain volume atrophy rate (1 / year)
    k_c: float  # Cognitive decline coupling rate (1 / (volume_loss * year))
    v_min: float  # Biological floor for normalized whole-brain volume (nWBV)


def alzheimers_ode_rhs(
    _t: float,
    state: np.ndarray,
    v0: float,
    params: ODEParams,
) -> np.ndarray:
    """Coupled nonlinear ODE linking brain atrophy V(t) and cognition C(t).

    Equations:
        dV/dt = -k_v * (V - V_min)
        dC/dt = -k_c * (V_0 - V) * C
    """
    v_curr = float(state[0])
    c_curr = float(state[1])

    dv_dt = -params.k_v * max(v_curr - params.v_min, 0.0)
    dc_dt = -params.k_c * max(v0 - v_curr, 0.0) * max(c_curr, 0.0)
    return np.array([dv_dt, dc_dt], dtype=np.float64)


def simulate_patient_ode(
    t_eval: np.ndarray,
    v0: float,
    c0: float,
    params: ODEParams,
    max_dt: float = 0.05,
) -> np.ndarray:
    """Simulate a single patient's [V(t), C(t)] trajectory from Visit 1 (t = 0) via RK4."""
    return integrate_rk4_at_times(
        f=lambda t, y: alzheimers_ode_rhs(t, y, v0=v0, params=params),
        t_eval=t_eval,
        y0=np.array([v0, c0], dtype=np.float64),
        max_dt=max_dt,
    )


def predict_cohort_ode(
    t_all: np.ndarray,
    v0_all: np.ndarray,
    c0_all: np.ndarray,
    subject_ids: np.ndarray,
    params: ODEParams,
    max_dt: float = 0.05,
) -> np.ndarray:
    """Predict [V(t), C(t)] for all rows in a split, grouped strictly by Subject ID."""
    preds = np.zeros((len(subject_ids), 2), dtype=np.float64)
    for sid in np.unique(subject_ids):
        idx = np.where(subject_ids == sid)[0]
        v0 = float(v0_all[idx[0], 0])
        c0 = float(c0_all[idx[0], 0])
        t_sub = t_all[idx, 0]
        preds[idx] = simulate_patient_ode(
            t_sub, v0=v0, c0=c0, params=params, max_dt=max_dt
        )
    return preds


def fit_pure_ode(fold_data: FoldData, max_dt: float = 0.1) -> ODEParams:
    """Fit global mechanistic ODE parameters strictly on training subjects (masked least squares)."""
    # Only score follow-up visits (t > 0) since Visit 1 (t = 0) is the exact initial condition
    followup = fold_data.t_train[:, 0] > 0.0
    t_tr = fold_data.t_train
    v0_tr = fold_data.v0_train
    c0_tr = fold_data.c0_train
    ids_tr = fold_data.train_subject_ids
    y_tr = fold_data.y_train[followup]
    mask_tr = fold_data.y_mask_train[followup]

    def _residuals(theta: np.ndarray) -> np.ndarray:
        params = ODEParams(
            k_v=float(theta[0]), k_c=float(theta[1]), v_min=float(theta[2])
        )
        preds = predict_cohort_ode(t_tr, v0_tr, c0_tr, ids_tr, params, max_dt=max_dt)[
            followup
        ]
        # Masked residual vector (0 where MMSE is missing)
        res = (preds - y_tr) * mask_tr
        return res.ravel()

    # Bounds keep parameters biologically meaningful: k_v, k_c >= 0 and V_min in [0.40, 0.63]
    result = least_squares(
        _residuals,
        x0=np.array([0.05, 0.50, 0.55], dtype=np.float64),
        bounds=([1e-5, 1e-5, 0.40], [1.0, 20.0, 0.63]),
        method="trf",
    )
    return ODEParams(
        k_v=float(result.x[0]),
        k_c=float(result.x[1]),
        v_min=float(result.x[2]),
    )


def compute_masked_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_mask: np.ndarray,
    t_vals: np.ndarray,
) -> dict[str, float]:
    """Compute follow-up (t > 0) MAE and RMSE for nWBV and clinical MMSE (0-30 scale)."""
    fu = t_vals[:, 0] > 0.0
    v_m = y_mask[fu, 0] > 0.5
    c_m = y_mask[fu, 1] > 0.5

    v_err = y_pred[fu, 0][v_m] - y_true[fu, 0][v_m]
    c_err_clinical = (y_pred[fu, 1][c_m] - y_true[fu, 1][c_m]) * 30.0

    return {
        "nwbv_mae": float(np.mean(np.abs(v_err))),
        "nwbv_rmse": float(np.sqrt(np.mean(v_err**2))),
        "mmse_mae": float(np.mean(np.abs(c_err_clinical))),
        "mmse_rmse": float(np.sqrt(np.mean(c_err_clinical**2))),
    }


def main() -> None:
    """Fit and evaluate Model 1 (Pure Mechanistic ODE) across all 5 CV folds."""
    df = load_and_clean_oasis(Path("data/raw/oasis_longitudinal.csv"))
    splits = load_splits(Path("data/processed/splits.json"))

    fold_metrics = []
    conv_metrics = []

    print("=== Model 1: Pure Mechanistic ODE (5-Fold Subject-Grouped CV) ===")
    for fold in range(5):
        fd = prepare_fold_data(df, splits, fold=fold)
        params = fit_pure_ode(fd)
        preds_te = predict_cohort_ode(
            fd.t_test, fd.v0_test, fd.c0_test, fd.test_subject_ids, params, max_dt=0.05
        )

        m = compute_masked_metrics(fd.y_test, preds_te, fd.y_mask_test, fd.t_test)
        fold_metrics.append(m)

        # Post-hoc "Converted" subgroup check
        is_conv = fd.test_groups == "Converted"
        m_conv = compute_masked_metrics(
            fd.y_test[is_conv],
            preds_te[is_conv],
            fd.y_mask_test[is_conv],
            fd.t_test[is_conv],
        )
        conv_metrics.append(m_conv)

        print(
            f"Fold {fold} | k_v={params.k_v:.4f}, k_c={params.k_c:.3f}, V_min={params.v_min:.3f} "
            f"| nWBV MAE={m['nwbv_mae']:.4f} | MMSE MAE={m['mmse_mae']:.2f} pts "
            f"| Converted MMSE MAE={m_conv['mmse_mae']:.2f} pts"
        )

    print("\n--- 5-Fold Mean ± Std (Unseen Test Patients, Follow-up Visits t > 0) ---")
    for key, label in [
        ("nwbv_mae", "nWBV MAE"),
        ("nwbv_rmse", "nWBV RMSE"),
        ("mmse_mae", "MMSE MAE (0-30)"),
        ("mmse_rmse", "MMSE RMSE (0-30)"),
    ]:
        vals = [m[key] for m in fold_metrics]
        print(
            f"All Test Patients  | {label:16s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}"
        )

    conv_mmse = [m["mmse_mae"] for m in conv_metrics]
    conv_nwbv = [m["nwbv_mae"] for m in conv_metrics]
    print(
        f"Converted Subgroup | {'nWBV MAE':16s}: {np.mean(conv_nwbv):.4f} ± {np.std(conv_nwbv):.4f}"
    )
    print(
        f"Converted Subgroup | {'MMSE MAE (0-30)':16s}: {np.mean(conv_mmse):.4f} ± {np.std(conv_mmse):.4f}"
    )


if __name__ == "__main__":
    main()
