"""Unit tests for evaluation metrics, horizon stratification, and statistical tests."""

import numpy as np

from alz_composite_ai.evaluate import (
    compute_horizon_metrics,
    compute_subgroup_metrics,
    run_paired_significance,
)


def test_subgroup_and_horizon_stratification():
    """Subgroup and time-horizon slicers must ignore t=0 and missing MMSE entries."""
    y_true = np.array(
        [
            [0.75, 0.90],
            [0.74, 0.80],
            [0.72, 0.00],  # missing MMSE
            [0.70, 0.70],
        ],
        dtype=np.float32,
    )
    y_pred = np.array(
        [
            [0.75, 0.90],
            [0.73, 0.85],
            [0.71, 0.50],
            [0.69, 0.65],
        ],
        dtype=np.float32,
    )
    y_mask = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
        dtype=np.float32,
    )
    t_vals = np.array([[0.0], [1.0], [2.2], [3.5]], dtype=np.float32)
    groups = np.array(["Nondemented", "Nondemented", "Converted", "Demented"])

    sub = compute_subgroup_metrics(y_true, y_pred, y_mask, t_vals, groups)
    assert "Nondemented" in sub
    assert np.isclose(sub["Nondemented"]["nwbv_mae"], 0.01)
    assert np.isclose(sub["Nondemented"]["mmse_mae"], 1.5)  # 0.05 * 30

    hor = compute_horizon_metrics(y_true, y_pred, y_mask, t_vals)
    assert set(hor.keys()) == {"0-1.5y", "1.5-3.0y", ">3.0y"}
    assert np.isclose(hor["0-1.5y"]["mmse_mae"], 1.5)
    assert np.isclose(hor[">3.0y"]["mmse_mae"], 1.5)


def test_paired_significance_returns_valid_pvalues():
    """Paired t-test and Wilcoxon test must detect consistent improvement."""
    baseline = [2.0, 2.1, 1.9, 2.2, 2.0]
    improved = [1.6, 1.7, 1.5, 1.8, 1.6]
    res = run_paired_significance(baseline, improved)
    assert res["mean_diff"] < 0.0
    assert 0.0 <= res["p_ttest"] < 0.05
    assert 0.0 <= res["p_wilcoxon"] <= 0.10
