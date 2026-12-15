"""Leakage-free longitudinal preprocessing for the OASIS-2 Alzheimer's cohort.

Dataset citation:
    Marcus, D. S., Fotenos, A. F., Csernansky, J. G., Morris, J. C., & Buckner, R. L.
    (2010). Open Access Series of Imaging Studies: Longitudinal MRI Data in Nondemented
    and Demented Older Adults. Journal of Cognitive Neuroscience, 22(12), 2677-2684.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

# Continuous baseline covariates standardized per fold (fit on train subjects ONLY)
SCALED_COVARIATES: tuple[str, ...] = ("Age_0", "EDUC_0", "SES_0", "eTIV_0", "ASF_0")

# Features already naturally bounded in [0, 1] (left unscaled)
UNSCALED_FEATURES: tuple[str, ...] = ("sex_male", "V_0", "C_0")

# Complete ordered input feature list fed to models (strictly excludes CDR & Group)
FEATURE_COLUMNS: tuple[str, ...] = SCALED_COVARIATES + UNSCALED_FEATURES

# Columns explicitly forbidden from ever entering feature matrices
FORBIDDEN_COLUMNS: tuple[str, ...] = ("CDR", "Group", "MRI ID", "Hand")


@dataclass
class FoldData:
    """Container for a single leak-free cross-validation fold."""

    fold: int
    train_fraction: float
    feature_names: tuple[str, ...]

    # Training arrays (all visits of train subjects)
    X_train: np.ndarray  # shape (N_train, 8)
    t_train: np.ndarray  # shape (N_train, 1) — years since Visit 1
    y_train: np.ndarray  # shape (N_train, 2) — [V, C], NaNs replaced with 0.0
    y_mask_train: np.ndarray  # shape (N_train, 2) — 1.0 if observed, 0.0 if missing
    v0_train: np.ndarray  # shape (N_train, 1) — baseline nWBV
    c0_train: np.ndarray  # shape (N_train, 1) — baseline MMSE / 30
    train_subject_ids: np.ndarray
    train_groups: np.ndarray

    # Test arrays (all visits of unseen test subjects)
    X_test: np.ndarray
    t_test: np.ndarray
    y_test: np.ndarray
    y_mask_test: np.ndarray
    v0_test: np.ndarray
    c0_test: np.ndarray
    test_subject_ids: np.ndarray
    test_groups: np.ndarray

    # Fitted preprocessing artifacts (strictly from train subjects)
    scaler: StandardScaler
    ses_median: float


def load_and_clean_oasis(csv_path: str | Path) -> pd.DataFrame:
    """Load OASIS-2 CSV, drop leakage/constant columns, and build longitudinal timelines."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"OASIS-2 file not found at '{csv_path}'. "
            "Place oasis_longitudinal.csv in data/raw/."
        )

    df = pd.read_csv(csv_path)

    # 1. Drop non-informative identifiers, constant columns (Hand='R'), and CDR leakage
    drop_cols = [c for c in ("MRI ID", "Hand", "CDR") if c in df.columns]
    df = df.drop(columns=drop_cols).copy()

    # 2. Sort chronologically per subject and verify Visit 1 starts at t = 0
    df = df.sort_values(["Subject ID", "Visit"]).reset_index(drop=True)
    visit1_delays = df.loc[df["Visit"] == 1, "MR Delay"]
    if not (visit1_delays == 0).all():
        raise ValueError("Expected MR Delay == 0 for all Visit 1 records.")

    # 3. Continuous time axis in years & binary sex encoding
    df["t_years"] = df["MR Delay"].astype(float) / 365.25
    df["sex_male"] = (df["M/F"] == "M").astype(float)

    # 4. Target state variables in [0, 1] + explicit observation masks
    df["V"] = df["nWBV"].astype(float)
    df["C"] = df["MMSE"].astype(float) / 30.0
    df["nwbv_mask"] = (~df["nWBV"].isna()).astype(float)
    df["mmse_mask"] = (~df["MMSE"].isna()).astype(float)

    # 5. Anchor all static covariates and initial states strictly to Visit 1 (t = 0)
    baseline = df.loc[
        df["Visit"] == 1,
        ["Subject ID", "Age", "EDUC", "SES", "eTIV", "ASF", "V", "C"],
    ].rename(
        columns={
            "Age": "Age_0",
            "EDUC": "EDUC_0",
            "SES": "SES_0",
            "eTIV": "eTIV_0",
            "ASF": "ASF_0",
            "V": "V_0",
            "C": "C_0",
        }
    )

    # Verify baseline targets (V_0, C_0) are never missing
    if (
        baseline[["V_0", "C_0", "Age_0", "EDUC_0", "eTIV_0", "ASF_0"]]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Unexpected missing values in Visit 1 baseline features.")

    df = df.merge(baseline, on="Subject ID", how="left", validate="many_to_one")
    return df


def create_subject_splits(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
    save_path: str | Path | None = None,
) -> dict[str, dict[str, list[str]]]:
    """Create reproducible subject-level stratified K-fold splits (zero patient leakage)."""
    subjects_df = (
        df.groupby("Subject ID", as_index=False)
        .first()[["Subject ID", "Group"]]
        .sort_values("Subject ID")
        .reset_index(drop=True)
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits: dict[str, dict[str, list[str]]] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(
        skf.split(subjects_df["Subject ID"], subjects_df["Group"])
    ):
        train_subs = subjects_df.iloc[tr_idx]["Subject ID"].tolist()
        test_subs = subjects_df.iloc[te_idx]["Subject ID"].tolist()
        splits[f"fold_{fold_idx}"] = {
            "train_subjects": train_subs,
            "test_subjects": test_subs,
        }

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)

    return splits


def load_splits(splits_path: str | Path) -> dict[str, dict[str, list[str]]]:
    """Load saved subject-level CV splits from JSON."""
    with Path(splits_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def prepare_fold_data(
    df: pd.DataFrame,
    splits: dict[str, dict[str, list[str]]],
    fold: int,
    train_fraction: float = 1.0,
    random_state: int = 42,
) -> FoldData:
    """Extract leak-free train/test arrays for one fold with train-only imputation & scaling.

    Args:
        df: Cleaned longitudinal DataFrame from `load_and_clean_oasis`.
        splits: Subject-level splits dict from `create_subject_splits` or `load_splits`.
        fold: Fold index (0 to n_splits - 1).
        train_fraction: Fraction of training subjects to retain (e.g., 0.3, 0.6, 1.0)
            for low-data regime benchmarks.
        random_state: Random seed used when subsampling `train_fraction < 1.0`.
    """
    fold_key = f"fold_{fold}"
    train_subs = list(splits[fold_key]["train_subjects"])
    test_subs = list(splits[fold_key]["test_subjects"])

    # Optional stratified subject-level subsampling for low-data benchmarks (30%, 60%)
    if not (0.0 < train_fraction <= 1.0):
        raise ValueError("train_fraction must be in (0.0, 1.0].")
    if train_fraction < 1.0:
        tr_meta = (
            df[df["Subject ID"].isin(train_subs)]
            .groupby("Subject ID", as_index=False)
            .first()[["Subject ID", "Group"]]
        )
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=train_fraction, random_state=random_state + fold
        )
        sub_idx, _ = next(sss.split(tr_meta["Subject ID"], tr_meta["Group"]))
        train_subs = tr_meta.iloc[sub_idx]["Subject ID"].tolist()

    train_df = df[df["Subject ID"].isin(train_subs)].copy()
    test_df = df[df["Subject ID"].isin(test_subs)].copy()

    # 1. Fit SES median strictly on unique training subjects (no Group/test leakage)
    train_baseline_ses = train_df.loc[train_df["Visit"] == 1, "SES_0"]
    ses_median = float(train_baseline_ses.median())
    train_df["SES_0"] = train_df["SES_0"].fillna(ses_median)
    test_df["SES_0"] = test_df["SES_0"].fillna(ses_median)

    # 2. Fit StandardScaler strictly on unique training subjects' baseline covariates
    scaler = StandardScaler()
    train_baseline_cov = train_df.loc[train_df["Visit"] == 1, list(SCALED_COVARIATES)]
    scaler.fit(train_baseline_cov.to_numpy(dtype=np.float64))

    def _build_arrays(
        subset: pd.DataFrame,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        scaled_part = scaler.transform(
            subset[list(SCALED_COVARIATES)].to_numpy(dtype=np.float64)
        )
        unscaled_part = subset[list(UNSCALED_FEATURES)].to_numpy(dtype=np.float64)
        X = np.hstack([scaled_part, unscaled_part]).astype(np.float32)

        t = subset[["t_years"]].to_numpy(dtype=np.float32)
        # Replace NaN targets with 0.0 so masked losses never hit 0.0 * NaN = NaN
        y = np.nan_to_num(subset[["V", "C"]].to_numpy(dtype=np.float32), nan=0.0)
        y_mask = subset[["nwbv_mask", "mmse_mask"]].to_numpy(dtype=np.float32)

        v0 = subset[["V_0"]].to_numpy(dtype=np.float32)
        c0 = subset[["C_0"]].to_numpy(dtype=np.float32)
        sub_ids = subset["Subject ID"].to_numpy()
        groups = subset["Group"].to_numpy()
        return X, t, y, y_mask, v0, c0, sub_ids, groups

    X_tr, t_tr, y_tr, m_tr, v0_tr, c0_tr, ids_tr, grp_tr = _build_arrays(train_df)
    X_te, t_te, y_te, m_te, v0_te, c0_te, ids_te, grp_te = _build_arrays(test_df)

    return FoldData(
        fold=fold,
        train_fraction=train_fraction,
        feature_names=FEATURE_COLUMNS,
        X_train=X_tr,
        t_train=t_tr,
        y_train=y_tr,
        y_mask_train=m_tr,
        v0_train=v0_tr,
        c0_train=c0_tr,
        train_subject_ids=ids_tr,
        train_groups=grp_tr,
        X_test=X_te,
        t_test=t_te,
        y_test=y_te,
        y_mask_test=m_te,
        v0_test=v0_te,
        c0_test=c0_te,
        test_subject_ids=ids_te,
        test_groups=grp_te,
        scaler=scaler,
        ses_median=ses_median,
    )


def sample_collocation_times(
    n_subjects: int,
    n_points_per_subject: int = 30,
    t_max: float = 5.0,
    seed: int = 42,
) -> np.ndarray:
    """Sample continuous virtual time points in [0, t_max] for PINN ODE residual loss."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, t_max, size=(n_subjects, n_points_per_subject, 1)).astype(
        np.float32
    )


def main() -> None:
    """Run preprocessing CLI: clean OASIS-2 and save deterministic 5-fold splits."""
    raw_path = Path("data/raw/oasis_longitudinal.csv")
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_oasis(raw_path)
    clean_csv = processed_dir / "oasis_longitudinal_clean.csv"
    df.to_csv(clean_csv, index=False)

    splits_path = processed_dir / "splits.json"
    splits = create_subject_splits(
        df, n_splits=5, random_state=42, save_path=splits_path
    )

    print(
        f"Loaded & cleaned {len(df)} visits across {df['Subject ID'].nunique()} unique subjects."
    )
    print(f"Saved cleaned table -> {clean_csv}")
    print(f"Saved 5-fold subject splits -> {splits_path}\n")

    for fold_idx in range(5):
        fd = prepare_fold_data(df, splits, fold=fold_idx)
        te_subs = pd.Series(fd.test_groups).groupby(fd.test_subject_ids).first()
        counts = te_subs.value_counts().to_dict()
        print(
            f"Fold {fold_idx} | Train visits: {len(fd.X_train):3d} "
            f"| Test visits: {len(fd.X_test):2d} "
            f"| Test subjects: {counts} "
            f"| Train SES median: {fd.ses_median:.1f}"
        )


if __name__ == "__main__":
    main()
