"""Comprehensive benchmark, statistical tests, and publication figures (Plots 2-5)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

from alz_composite_ai.data_prep import (
    FoldData,
    load_and_clean_oasis,
    load_splits,
    prepare_fold_data,
)
from alz_composite_ai.ode_models import (
    compute_masked_metrics,
    fit_pure_ode,
    predict_cohort_ode,
    simulate_patient_ode,
)
from alz_composite_ai.pinn_model import (
    AlzTrajectoryNet,
    TrainConfig,
    evaluate_biological_plausibility,
    get_device,
    predict_trajectory_model,
    train_trajectory_model,
)

# Primary Composite PINN physics weight selected after lambda sensitivity analysis
PRIMARY_PINN_LAMBDA: float = 5.0


def compute_subgroup_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_mask: np.ndarray,
    t_vals: np.ndarray,
    groups: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute follow-up (t > 0) MAE/RMSE broken down by clinical diagnostic group."""
    out: dict[str, dict[str, float]] = {}
    for grp in ("Nondemented", "Converted", "Demented"):
        idx = groups == grp
        if np.any(idx & (t_vals[:, 0] > 0.0)):
            out[grp] = compute_masked_metrics(
                y_true[idx], y_pred[idx], y_mask[idx], t_vals[idx]
            )
    return out


def compute_horizon_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_mask: np.ndarray,
    t_vals: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute MAE across short (0-1.5y), medium (1.5-3y), and long (>3y) horizons."""
    t_flat = t_vals[:, 0]
    bins = {
        "0-1.5y": (t_flat > 0.0) & (t_flat <= 1.5),
        "1.5-3.0y": (t_flat > 1.5) & (t_flat <= 3.0),
        ">3.0y": t_flat > 3.0,
    }
    out: dict[str, dict[str, float]] = {}
    for label, cond in bins.items():
        if not np.any(cond):
            continue
        v_m = cond & (y_mask[:, 0] > 0.5)
        c_m = cond & (y_mask[:, 1] > 0.5)
        v_mae = float(np.mean(np.abs(y_pred[v_m, 0] - y_true[v_m, 0])))
        c_mae = float(np.mean(np.abs((y_pred[c_m, 1] - y_true[c_m, 1]) * 30.0)))
        out[label] = {"nwbv_mae": v_mae, "mmse_mae": c_mae}
    return out


@torch.no_grad()
def extract_test_subject_rates(
    model: AlzTrajectoryNet,
    fold_data: FoldData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unique test subject groups and learned (k_v, k_c) rates."""
    device = next(model.parameters()).device
    model.eval()
    _, unique_idx = np.unique(fold_data.test_subject_ids, return_index=True)
    x_sub = torch.tensor(
        fold_data.X_test[unique_idx], dtype=torch.float32, device=device
    )
    groups_sub = fold_data.test_groups[unique_idx]
    k_v, k_c = model.predict_rates(x_sub)
    return groups_sub, k_v.cpu().numpy().ravel(), k_c.cpu().numpy().ravel()


def run_paired_significance(
    scores_baseline: list[float],
    scores_candidate: list[float],
) -> dict[str, float]:
    """Compute paired t-test and Wilcoxon signed-rank p-values across CV folds."""
    a = np.asarray(scores_baseline, dtype=np.float64)
    b = np.asarray(scores_candidate, dtype=np.float64)
    t_stat, p_ttest = stats.ttest_rel(a, b)
    try:
        w_stat, p_wilcoxon = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, p_wilcoxon = float("nan"), 1.0
    return {
        "mean_diff": float(np.mean(b - a)),
        "t_stat": float(t_stat),
        "p_ttest": float(p_ttest),
        "w_stat": float(w_stat),
        "p_wilcoxon": float(p_wilcoxon),
    }


def plot_patient_trajectories(
    fold0: FoldData,
    ode_params,
    mlp_model: AlzTrajectoryNet,
    pinn_model: AlzTrajectoryNet,
    save_path: str | Path = "figures/fig2_patient_trajectories.png",
) -> None:
    """Plot 2: Continuous 5-year forecasts vs observed MRI scans for 3 test patients."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick one representative unseen test patient with >= 3 visits from each group
    chosen_sids: dict[str, str] = {}
    for grp in ("Nondemented", "Converted", "Demented"):
        candidates = np.unique(fold0.test_subject_ids[fold0.test_groups == grp])
        best_sid = candidates[0]
        best_count = 0
        for sid in candidates:
            cnt = int(np.sum(fold0.test_subject_ids == sid))
            if cnt > best_count:
                best_count = cnt
                best_sid = sid
        chosen_sids[grp] = str(best_sid)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), dpi=300, sharex=True)
    colors = {"ode": "#1f77b4", "mlp": "#d62728", "pinn": "#2ca02c"}

    for col, grp in enumerate(("Nondemented", "Converted", "Demented")):
        sid = chosen_sids[grp]
        idx = np.where(fold0.test_subject_ids == sid)[0]
        order = np.argsort(fold0.t_test[idx, 0])
        idx = idx[order]

        t_obs = fold0.t_test[idx, 0]
        v_obs = fold0.y_test[idx, 0]
        c_obs = fold0.y_test[idx, 1] * 30.0
        c_mask = fold0.y_mask_test[idx, 1] > 0.5

        v0 = float(fold0.v0_test[idx[0], 0])
        c0 = float(fold0.c0_test[idx[0], 0])
        t_max = max(5.0, float(t_obs.max()) + 0.3)
        t_grid = np.linspace(0.0, t_max, 120, dtype=np.float32).reshape(-1, 1)

        ode_traj = simulate_patient_ode(t_grid[:, 0], v0=v0, c0=c0, params=ode_params)
        x_rep = np.repeat(fold0.X_test[idx[0] : idx[0] + 1], len(t_grid), axis=0)
        v0_rep = np.full_like(t_grid, v0)
        c0_rep = np.full_like(t_grid, c0)

        mlp_traj = predict_trajectory_model(mlp_model, x_rep, t_grid, v0_rep, c0_rep)
        pinn_traj = predict_trajectory_model(pinn_model, x_rep, t_grid, v0_rep, c0_rep)

        # Top row: Normalized Whole-Brain Volume V(t)
        ax_v = axes[0, col]
        ax_v.plot(
            t_grid[:, 0],
            ode_traj[:, 0],
            "--",
            color=colors["ode"],
            lw=1.8,
            label="Pure ODE",
        )
        ax_v.plot(
            t_grid[:, 0],
            mlp_traj[:, 0],
            ":",
            color=colors["mlp"],
            lw=2.0,
            label="Black-Box MLP",
        )
        ax_v.plot(
            t_grid[:, 0],
            pinn_traj[:, 0],
            "-",
            color=colors["pinn"],
            lw=2.2,
            label="Composite PINN",
        )
        ax_v.scatter(t_obs, v_obs, color="black", zorder=5, s=45, label="Observed MRI")
        ax_v.set_title(f"{grp} ({sid})")
        ax_v.grid(True, linestyle="--", alpha=0.35)
        if col == 0:
            ax_v.set_ylabel("Brain Volume (nWBV)")
            ax_v.legend(fontsize=8, frameon=True)

        # Bottom row: Clinical MMSE Score (0-30)
        ax_c = axes[1, col]
        ax_c.plot(
            t_grid[:, 0], ode_traj[:, 1] * 30.0, "--", color=colors["ode"], lw=1.8
        )
        ax_c.plot(t_grid[:, 0], mlp_traj[:, 1] * 30.0, ":", color=colors["mlp"], lw=2.0)
        ax_c.plot(
            t_grid[:, 0], pinn_traj[:, 1] * 30.0, "-", color=colors["pinn"], lw=2.2
        )
        ax_c.scatter(t_obs[c_mask], c_obs[c_mask], color="black", zorder=5, s=45)
        ax_c.set_xlabel("Time Since Visit 1 (years)")
        ax_c.grid(True, linestyle="--", alpha=0.35)
        if col == 0:
            ax_c.set_ylabel("Cognitive Score (MMSE)")

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 2 -> {save_path}")


def plot_low_data_benchmark(
    low_data_results: dict[float, dict[str, dict[str, list[float]]]],
    save_path: str | Path = "figures/fig3_low_data_benchmark.png",
) -> None:
    """Plot 3: Sample efficiency across 30%, 60%, and 100% training subjects."""
    save_path = Path(save_path)
    fractions = sorted(low_data_results.keys())
    pct_labels = [f"{round(f * 100)}%\n({round(f * 120)} pts)" for f in fractions]
    x = np.arange(len(fractions))

    styles = [
        ("pure_ode", "Pure ODE", "o--", "#1f77b4"),
        ("mlp", "Black-Box MLP ($\\lambda=0$)", "s:", "#d62728"),
        (
            "pinn",
            f"Composite PINN ($\\lambda={PRIMARY_PINN_LAMBDA:.0f}$)",
            "^-",
            "#2ca02c",
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    for key, label, fmt, color in styles:
        v_means = [np.mean(low_data_results[f][key]["nwbv_mae"]) for f in fractions]
        v_stds = [np.std(low_data_results[f][key]["nwbv_mae"]) for f in fractions]
        c_means = [np.mean(low_data_results[f][key]["mmse_mae"]) for f in fractions]
        c_stds = [np.std(low_data_results[f][key]["mmse_mae"]) for f in fractions]

        ax1.errorbar(
            x, v_means, yerr=v_stds, fmt=fmt, color=color, lw=2, capsize=4, label=label
        )
        ax2.errorbar(
            x, c_means, yerr=c_stds, fmt=fmt, color=color, lw=2, capsize=4, label=label
        )

    for ax, ylabel, title in [
        (
            ax1,
            "Test nWBV MAE (lower is better)",
            "A. Brain Volume Forecast Error vs. Data Size",
        ),
        (
            ax2,
            "Test MMSE MAE, 0-30 pts (lower is better)",
            "B. Cognitive Forecast Error vs. Data Size",
        ),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(pct_labels)
        ax.set_xlabel("Training Cohort Size")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 3 -> {save_path}")


def plot_subgroup_and_plausibility(
    subgroup_summary: dict[str, dict[str, list[float]]],
    lambda_sweep: dict[float, dict[str, list[float]]],
    save_path: str | Path = "figures/fig4_subgroup_and_plausibility.png",
) -> None:
    """Plot 4: Subgroup MMSE error (left) + Physics weight vs regrowth violations (right)."""
    save_path = Path(save_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

    # Panel A: Subgroup MMSE MAE
    groups = ["Nondemented", "Converted", "Demented"]
    x = np.arange(len(groups))
    width = 0.25

    for offset, (m_key, label, color) in enumerate(
        [
            ("pure_ode", "Pure ODE", "#1f77b4"),
            ("mlp", "Black-Box MLP", "#d62728"),
            (
                "pinn",
                f"Composite PINN ($\\lambda={PRIMARY_PINN_LAMBDA:.0f}$)",
                "#2ca02c",
            ),
        ]
    ):
        means = [np.mean(subgroup_summary[m_key][g]) for g in groups]
        stds = [np.std(subgroup_summary[m_key][g]) for g in groups]
        ax1.bar(
            x + (offset - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=color,
            alpha=0.9,
            label=label,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups)
    ax1.set_ylabel("Follow-up MMSE MAE (0-30 pts)")
    ax1.set_title("A. Subgroup Generalization (Unseen Test Patients)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel B: Lambda sweep -> Brain Regrowth Violations & MMSE MAE
    lambdas = sorted(lambda_sweep.keys())
    reg_means = [np.mean(lambda_sweep[lam]["regrowth"]) for lam in lambdas]
    reg_stds = [np.std(lambda_sweep[lam]["regrowth"]) for lam in lambdas]
    mmse_means = [np.mean(lambda_sweep[lam]["mmse_mae"]) for lam in lambdas]

    ax2_twin = ax2.twinx()
    l1 = ax2.errorbar(
        lambdas,
        reg_means,
        yerr=reg_stds,
        fmt="o-",
        color="#9467bd",
        lw=2,
        capsize=4,
        label="Brain Regrowth Violations (%)",
    )
    l2 = ax2_twin.plot(
        lambdas,
        mmse_means,
        "s--",
        color="#2ca02c",
        lw=2,
        label="Test MMSE MAE (pts)",
    )

    ax2.set_xlabel(r"ODE Residual Weight $\lambda_{\mathrm{ODE}}$")
    ax2.set_ylabel("Trajectories with Brain Regrowth (%)", color="#9467bd")
    ax2_twin.set_ylabel("Test MMSE MAE (0-30 pts)", color="#2ca02c")
    ax2.set_xticks(lambdas)
    ax2.set_title(r"B. Physics Weight $\lambda_{\mathrm{ODE}}$ Sensitivity")
    ax2.grid(True, linestyle="--", alpha=0.35)

    lines = [l1, l2[0]]
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True, fontsize=8.5)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 4 -> {save_path}")


def plot_learned_rates_and_horizon(
    horizon_summary: dict[str, dict[str, list[float]]],
    rates_by_group: dict[str, list[float]],
    save_path: str | Path = "figures/fig5_learned_rates_and_horizon.png",
) -> None:
    """Plot 5: Forecast error vs time horizon (left) + Learned PINN k_v(x) by group (right)."""
    save_path = Path(save_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)

    horizons = ["0-1.5y", "1.5-3.0y", ">3.0y"]
    x = np.arange(len(horizons))
    width = 0.25

    for offset, (m_key, label, color) in enumerate(
        [
            ("pure_ode", "Pure ODE", "#1f77b4"),
            ("mlp", "Black-Box MLP", "#d62728"),
            (
                "pinn",
                f"Composite PINN ($\\lambda={PRIMARY_PINN_LAMBDA:.0f}$)",
                "#2ca02c",
            ),
        ]
    ):
        means = [np.mean(horizon_summary[m_key][h]) for h in horizons]
        stds = [np.std(horizon_summary[m_key][h]) for h in horizons]
        ax1.bar(
            x + (offset - 1) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            color=color,
            alpha=0.9,
            label=label,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons)
    ax1.set_xlabel("Forecast Time Horizon Since Visit 1")
    ax1.set_ylabel("MMSE MAE (0-30 pts)")
    ax1.set_title("A. Forecast Error vs. Prediction Horizon")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5)

    groups = ["Nondemented", "Converted", "Demented"]
    box_data = [rates_by_group[g] for g in groups]
    bp = ax2.boxplot(
        box_data,
        tick_labels=groups,
        patch_artist=True,
        widths=0.45,
        showfliers=False,
    )
    box_colors = ["#6baed6", "#fd8d3c", "#e34a33"]
    for patch, color in zip(bp["boxes"], box_colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax2.set_ylabel(r"Learned Patient Atrophy Rate $k_v(x)$ ($\mathrm{yr}^{-1}$)")
    ax2.set_title("B. PINN-Discovered Atrophy Rates (Group Blind)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Plot 5 -> {save_path}")


def main() -> None:
    """Execute complete 5-fold benchmark, statistical tests, and Plots 2-5."""
    device = get_device()
    print(f"=== Running Complete Project 1 Benchmark Suite (Device: {device}) ===\n")

    df = load_and_clean_oasis(Path("data/raw/oasis_longitudinal.csv"))
    splits = load_splits(Path("data/processed/splits.json"))

    # Storage across 5 folds
    lambda_grid = [0.0, 1.0, 5.0, 10.0]
    lambda_sweep: dict[float, dict[str, list[float]]] = {
        lam: {
            "nwbv_mae": [],
            "mmse_mae": [],
            "conv_mmse_mae": [],
            "regrowth": [],
            "bounds": [],
        }
        for lam in lambda_grid
    }
    pure_ode_scores = {"nwbv_mae": [], "mmse_mae": [], "conv_mmse_mae": []}

    subgroup_summary: dict[str, dict[str, list[float]]] = {
        m: {g: [] for g in ("Nondemented", "Converted", "Demented")}
        for m in ("pure_ode", "mlp", "pinn")
    }
    horizon_summary: dict[str, dict[str, list[float]]] = {
        m: {h: [] for h in ("0-1.5y", "1.5-3.0y", ">3.0y")}
        for m in ("pure_ode", "mlp", "pinn")
    }
    rates_by_group: dict[str, list[float]] = {
        g: [] for g in ("Nondemented", "Converted", "Demented")
    }

    fold0_artifacts = {}

    # 1. Full-cohort 5-fold benchmark + lambda_ODE sweep
    for fold in range(5):
        fd = prepare_fold_data(df, splits, fold=fold, train_fraction=1.0)

        # Model 1: Pure ODE
        ode_params = fit_pure_ode(fd)
        ode_preds = predict_cohort_ode(
            fd.t_test, fd.v0_test, fd.c0_test, fd.test_subject_ids, ode_params
        )
        m_ode = compute_masked_metrics(fd.y_test, ode_preds, fd.y_mask_test, fd.t_test)
        sub_ode = compute_subgroup_metrics(
            fd.y_test, ode_preds, fd.y_mask_test, fd.t_test, fd.test_groups
        )
        hor_ode = compute_horizon_metrics(
            fd.y_test, ode_preds, fd.y_mask_test, fd.t_test
        )

        pure_ode_scores["nwbv_mae"].append(m_ode["nwbv_mae"])
        pure_ode_scores["mmse_mae"].append(m_ode["mmse_mae"])
        pure_ode_scores["conv_mmse_mae"].append(sub_ode["Converted"]["mmse_mae"])
        for g in ("Nondemented", "Converted", "Demented"):
            subgroup_summary["pure_ode"][g].append(sub_ode[g]["mmse_mae"])
        for h, vals in hor_ode.items():
            horizon_summary["pure_ode"][h].append(vals["mmse_mae"])

        # Models 2 & 3 across lambda_ODE grid
        for lam in lambda_grid:
            cfg = TrainConfig(lambda_ode=lam)
            model = train_trajectory_model(fd, cfg, device=device)
            preds = predict_trajectory_model(
                model, fd.X_test, fd.t_test, fd.v0_test, fd.c0_test, device=device
            )
            m = compute_masked_metrics(fd.y_test, preds, fd.y_mask_test, fd.t_test)
            sub = compute_subgroup_metrics(
                fd.y_test, preds, fd.y_mask_test, fd.t_test, fd.test_groups
            )
            plaus = evaluate_biological_plausibility(model, fd)

            lambda_sweep[lam]["nwbv_mae"].append(m["nwbv_mae"])
            lambda_sweep[lam]["mmse_mae"].append(m["mmse_mae"])
            lambda_sweep[lam]["conv_mmse_mae"].append(sub["Converted"]["mmse_mae"])
            lambda_sweep[lam]["regrowth"].append(plaus["regrowth_violation_pct"])
            lambda_sweep[lam]["bounds"].append(plaus["bounds_violation_pct"])

            if lam == 0.0:
                hor_mlp = compute_horizon_metrics(
                    fd.y_test, preds, fd.y_mask_test, fd.t_test
                )
                for g in ("Nondemented", "Converted", "Demented"):
                    subgroup_summary["mlp"][g].append(sub[g]["mmse_mae"])
                for h, vals in hor_mlp.items():
                    horizon_summary["mlp"][h].append(vals["mmse_mae"])
                if fold == 0:
                    fold0_artifacts["mlp"] = model

            if lam == PRIMARY_PINN_LAMBDA:
                hor_pinn = compute_horizon_metrics(
                    fd.y_test, preds, fd.y_mask_test, fd.t_test
                )
                for g in ("Nondemented", "Converted", "Demented"):
                    subgroup_summary["pinn"][g].append(sub[g]["mmse_mae"])
                for h, vals in hor_pinn.items():
                    horizon_summary["pinn"][h].append(vals["mmse_mae"])

                grps_sub, kv_sub, _ = extract_test_subject_rates(model, fd)
                for g_val, kv_val in zip(grps_sub, kv_sub, strict=True):
                    rates_by_group[str(g_val)].append(float(kv_val))
                if fold == 0:
                    fold0_artifacts["pinn"] = model

        if fold == 0:
            fold0_artifacts["fd"] = fd
            fold0_artifacts["ode_params"] = ode_params

    # 2. Low-Data Regime Benchmark (30%, 60%, 100% training subjects)
    fractions = [0.30, 0.60, 1.00]
    low_data_results: dict[float, dict[str, dict[str, list[float]]]] = {
        f: {m: {"nwbv_mae": [], "mmse_mae": []} for m in ("pure_ode", "mlp", "pinn")}
        for f in fractions
    }

    for frac in fractions:
        if frac == 1.00:
            low_data_results[frac]["pure_ode"]["nwbv_mae"] = pure_ode_scores["nwbv_mae"]
            low_data_results[frac]["pure_ode"]["mmse_mae"] = pure_ode_scores["mmse_mae"]
            low_data_results[frac]["mlp"]["nwbv_mae"] = lambda_sweep[0.0]["nwbv_mae"]
            low_data_results[frac]["mlp"]["mmse_mae"] = lambda_sweep[0.0]["mmse_mae"]
            low_data_results[frac]["pinn"]["nwbv_mae"] = lambda_sweep[
                PRIMARY_PINN_LAMBDA
            ]["nwbv_mae"]
            low_data_results[frac]["pinn"]["mmse_mae"] = lambda_sweep[
                PRIMARY_PINN_LAMBDA
            ]["mmse_mae"]
            continue

        for fold in range(5):
            fd_sub = prepare_fold_data(df, splits, fold=fold, train_fraction=frac)

            p_ode = fit_pure_ode(fd_sub)
            pr_ode = predict_cohort_ode(
                fd_sub.t_test,
                fd_sub.v0_test,
                fd_sub.c0_test,
                fd_sub.test_subject_ids,
                p_ode,
            )
            m_o = compute_masked_metrics(
                fd_sub.y_test, pr_ode, fd_sub.y_mask_test, fd_sub.t_test
            )
            low_data_results[frac]["pure_ode"]["nwbv_mae"].append(m_o["nwbv_mae"])
            low_data_results[frac]["pure_ode"]["mmse_mae"].append(m_o["mmse_mae"])

            for m_key, lam in [("mlp", 0.0), ("pinn", PRIMARY_PINN_LAMBDA)]:
                mdl = train_trajectory_model(
                    fd_sub, TrainConfig(lambda_ode=lam), device=device
                )
                pr = predict_trajectory_model(
                    mdl,
                    fd_sub.X_test,
                    fd_sub.t_test,
                    fd_sub.v0_test,
                    fd_sub.c0_test,
                    device=device,
                )
                mm = compute_masked_metrics(
                    fd_sub.y_test, pr, fd_sub.y_mask_test, fd_sub.t_test
                )
                low_data_results[frac][m_key]["nwbv_mae"].append(mm["nwbv_mae"])
                low_data_results[frac][m_key]["mmse_mae"].append(mm["mmse_mae"])

    # 3. Statistical Significance Tests (Black-Box MLP vs Composite PINN)
    stats_tests = {
        "nwbv_mae_mlp_vs_pinn": run_paired_significance(
            lambda_sweep[0.0]["nwbv_mae"],
            lambda_sweep[PRIMARY_PINN_LAMBDA]["nwbv_mae"],
        ),
        "mmse_mae_mlp_vs_pinn": run_paired_significance(
            lambda_sweep[0.0]["mmse_mae"],
            lambda_sweep[PRIMARY_PINN_LAMBDA]["mmse_mae"],
        ),
        "conv_mmse_mae_mlp_vs_pinn": run_paired_significance(
            lambda_sweep[0.0]["conv_mmse_mae"],
            lambda_sweep[PRIMARY_PINN_LAMBDA]["conv_mmse_mae"],
        ),
        "regrowth_mlp_vs_pinn": run_paired_significance(
            lambda_sweep[0.0]["regrowth"],
            lambda_sweep[PRIMARY_PINN_LAMBDA]["regrowth"],
        ),
    }

    # Print clean console summary
    print("--- Lambda_ODE Sensitivity Sweep (5-Fold Mean ± Std) ---")
    for lam in lambda_grid:
        s = lambda_sweep[lam]
        print(
            f"lambda={lam:4.1f} | nWBV MAE={np.mean(s['nwbv_mae']):.4f} "
            f"| MMSE MAE={np.mean(s['mmse_mae']):.2f} "
            f"| Conv MMSE={np.mean(s['conv_mmse_mae']):.2f} "
            f"| Regrowth Viol={np.mean(s['regrowth']):4.1f}%"
        )

    print("\n--- Low-Data Sample Efficiency (MMSE MAE, 0-30 pts) ---")
    for frac in fractions:
        r = low_data_results[frac]
        print(
            f"Train {int(frac * 100):3d}% | Pure ODE={np.mean(r['pure_ode']['mmse_mae']):.2f} "
            f"| Black-Box MLP={np.mean(r['mlp']['mmse_mae']):.2f} "
            f"| Composite PINN={np.mean(r['pinn']['mmse_mae']):.2f}"
        )

    print("\n--- Paired Significance Tests (Black-Box MLP -> Composite PINN) ---")
    for metric_name, res in stats_tests.items():
        print(
            f"{metric_name:26s} | diff={res['mean_diff']:+.4f} "
            f"| t={res['t_stat']:+.2f} (p={res['p_ttest']:.4f}) "
            f"| Wilcoxon p={res['p_wilcoxon']:.4f}"
        )

    # Save JSON summary for README & LaTeX report
    summary_payload = {
        "primary_pinn_lambda": PRIMARY_PINN_LAMBDA,
        "pure_ode": {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in pure_ode_scores.items()
        },
        "lambda_sweep": {
            str(lam): {
                k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                for k, v in metrics.items()
            }
            for lam, metrics in lambda_sweep.items()
        },
        "low_data": {
            str(frac): {
                m_key: {
                    k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                    for k, v in m_vals.items()
                }
                for m_key, m_vals in models.items()
            }
            for frac, models in low_data_results.items()
        },
        "paired_tests": stats_tests,
    }
    out_json = Path("data/processed/benchmark_results.json")
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)
    print(f"\nSaved full benchmark results -> {out_json}")

    # 4. Generate Plots 2, 3, 4, and 5
    plot_patient_trajectories(
        fold0_artifacts["fd"],
        fold0_artifacts["ode_params"],
        fold0_artifacts["mlp"],
        fold0_artifacts["pinn"],
    )
    plot_low_data_benchmark(low_data_results)
    plot_subgroup_and_plausibility(subgroup_summary, lambda_sweep)
    plot_learned_rates_and_horizon(horizon_summary, rates_by_group)


if __name__ == "__main__":
    main()
