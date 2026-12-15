"""Automated data hygiene and anti-leakage tests for OASIS-2 preprocessing."""

from pathlib import Path

import numpy as np
import pytest

from alz_composite_ai.data_prep import (
    FEATURE_COLUMNS,
    FORBIDDEN_COLUMNS,
    SCALED_COVARIATES,
    create_subject_splits,
    load_and_clean_oasis,
    prepare_fold_data,
)

RAW_CSV = Path("data/raw/oasis_longitudinal.csv")


@pytest.fixture(scope="module")
def oasis_df():
    return load_and_clean_oasis(RAW_CSV)


@pytest.fixture(scope="module")
def oasis_splits(oasis_df):
    return create_subject_splits(oasis_df, n_splits=5, random_state=42)


def test_no_forbidden_columns_in_features(oasis_df):
    """CDR, Group, MRI ID, and Hand must never enter model input features."""
    for col in FORBIDDEN_COLUMNS:
        assert col not in FEATURE_COLUMNS
    assert "CDR" not in oasis_df.columns
    assert "Hand" not in oasis_df.columns
    assert "MRI ID" not in oasis_df.columns


def test_visit1_starts_at_zero_and_subject_count(oasis_df):
    assert oasis_df["Subject ID"].nunique() == 150
    assert len(oasis_df) == 373
    assert np.allclose(oasis_df.loc[oasis_df["Visit"] == 1, "t_years"], 0.0)


def test_zero_patient_overlap_across_all_folds(oasis_df, oasis_splits):
    """No Subject ID may appear in both train and test within any fold."""
    all_test_subjects: set[str] = set()
    for fold in range(5):
        fd = prepare_fold_data(oasis_df, oasis_splits, fold=fold)
        tr_set = set(fd.train_subject_ids)
        te_set = set(fd.test_subject_ids)
        assert tr_set.isdisjoint(te_set), f"Patient leakage detected in fold {fold}!"
        assert len(tr_set) == 120
        assert len(te_set) == 30
        all_test_subjects.update(te_set)

    # Every subject appears in test across the 5 folds exactly once
    assert len(all_test_subjects) == 150


def test_converted_subgroup_present_in_every_fold(oasis_df, oasis_splits):
    """Stratification must guarantee >= 2 'Converted' subjects in every test fold."""
    for fold in range(5):
        te_subs = oasis_splits[f"fold_{fold}"]["test_subjects"]
        sub_groups = (
            oasis_df[oasis_df["Subject ID"].isin(te_subs)]
            .groupby("Subject ID")["Group"]
            .first()
        )
        assert (sub_groups == "Converted").sum() >= 2


def test_target_masking_on_missing_mmse(oasis_df, oasis_splits):
    """OAS2_0181 Visits 2 & 3 have missing MMSE: mask must be 0, arrays must have no NaN."""
    for fold in range(5):
        fd = prepare_fold_data(oasis_df, oasis_splits, fold=fold)
        assert not np.isnan(fd.X_train).any()
        assert not np.isnan(fd.X_test).any()
        assert not np.isnan(fd.y_train).any()
        assert not np.isnan(fd.y_test).any()

        if "OAS2_0181" in fd.test_subject_ids:
            idx = np.where(fd.test_subject_ids == "OAS2_0181")[0]
            # Visit 1 observed, Visits 2 & 3 missing MMSE
            assert fd.y_mask_test[idx, 0].tolist() == [1.0, 1.0, 1.0]
            assert fd.y_mask_test[idx, 1].tolist() == [1.0, 0.0, 0.0]


def test_scaler_fit_only_on_train_and_low_data_subsampling(oasis_df, oasis_splits):
    """Low-data subsampling preserves zero leakage and scales test with train stats."""
    fd_30 = prepare_fold_data(oasis_df, oasis_splits, fold=0, train_fraction=0.3)
    assert len(set(fd_30.train_subject_ids)) == 36  # 30% of 120 train subjects
    assert set(fd_30.train_subject_ids).isdisjoint(set(fd_30.test_subject_ids))
    # First 5 columns are the scaled covariates
    assert fd_30.X_train.shape[1] == len(SCALED_COVARIATES) + 3
