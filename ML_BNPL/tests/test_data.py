"""Tests for the simulated BNPL data generator (gen_data.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gen_data as g  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return g.generate(n=30_000, seed=42)


def test_seed_reproducible():
    a = g.generate(n=3000, seed=42)
    b = g.generate(n=3000, seed=42)
    c = g.generate(n=3000, seed=43)
    pd.testing.assert_frame_equal(a, b)
    assert not a[g.ALL_FEATURES].equals(c[g.ALL_FEATURES])


def test_csv_matches_generator(df):
    path = ROOT / "bnpl_dataset.csv"
    if not path.exists():
        pytest.skip("run gen_data.py first")
    disk = pd.read_csv(path)
    assert len(disk) == 30_000
    assert np.isclose(disk[g.TARGET].mean(), df[g.TARGET].mean())


def test_shape_and_columns(df):
    assert len(df) == 30_000
    assert set(g.ALL_FEATURES + [g.TARGET, "customer_id"]) == set(df.columns)
    assert df["customer_id"].is_unique


def test_latent_not_exported(df):
    assert not any("discipline" in c for c in df.columns)
    assert not any(c.startswith("_") for c in df.columns)


def test_default_rate_in_range(df):
    rate = df[g.TARGET].mean()
    assert 0.08 <= rate <= 0.12, rate
    assert set(df[g.TARGET].unique()) == {0, 1}


def test_missing_rate_in_range(df):
    rate = df[g.ALL_FEATURES].isna().mean().mean()
    assert 0.03 <= rate <= 0.05, rate
    assert df[g.TARGET].isna().sum() == 0


def test_mnar_income():
    """Income is missing more often for low earners (MNAR)."""
    full = g.generate(n=30_000, seed=42, inject_missing=False, inject_outliers=False)
    miss = g.generate(n=30_000, seed=42, inject_outliers=False)
    m = miss["monthly_income"].isna()
    assert full.loc[m, "monthly_income"].median() < full.loc[~m, "monthly_income"].median()


def test_outlier_rate(df):
    k = len(df.attrs["outlier_idx"])
    assert abs(k / len(df) - 0.008) < 0.001


def test_value_ranges(df):
    assert df["age"].between(18, 65).all()
    assert set(df["occupation"].unique()) <= set(g.OCCUPATIONS)
    assert set(df["city_tier"].unique()) <= {1, 2, 3}
    assert (df["monthly_income"].dropna() > 0).all()
    assert df["account_age_months"].between(1, 72).all()
    assert (df["num_orders_6m"] >= 0).all()
    assert df["credit_utilization"].dropna().between(0, 1.1).all()
    assert df["debt_to_income"].dropna().between(0, 3).all()
    for c in ["long_tenor_ratio", "night_activity_ratio", "noise_uniform"]:
        assert df[c].dropna().between(0, 1).all()
    assert df["avg_days_late"].between(0, 90).all()
    assert ((df["num_late_payments_6m"] == 0) == (df["avg_days_late"] == 0)).all()
    for c in ["num_late_payments_6m", "phone_changes_12m", "autodebit_failures_6m"]:
        assert (df[c] >= 0).all()


@pytest.mark.parametrize("col,sign", [
    ("num_late_payments_6m", 1), ("avg_days_late", 1), ("debt_to_income", 1),
    ("credit_utilization", 1), ("long_tenor_ratio", 1), ("autodebit_failures_6m", 1),
    ("phone_changes_12m", 1), ("night_activity_ratio", 1),
    ("monthly_income", -1), ("account_age_months", -1), ("age", -1),
])
def test_business_correlation_sign(df, col, sign):
    sub = df[[col, g.TARGET]].dropna()
    rho = spearmanr(sub[col], sub[g.TARGET]).correlation
    assert np.sign(rho) == sign, (col, rho)


def test_noise_columns_uncorrelated(df):
    for c in ["noise_uniform", "noise_normal"]:
        assert abs(spearmanr(df[c], df[g.TARGET]).correlation) < 0.02
        auc = roc_auc_score(df[g.TARGET], df[c])
        assert abs(auc - 0.5) < 0.02
        others = df[g.NUMERIC].drop(columns=[c]).corrwith(df[c], method="spearman").abs()
        assert others.max() < 0.03


def test_no_single_feature_leakage(df):
    y = df[g.TARGET]
    for c in g.NUMERIC:
        x = df[c].fillna(df[c].median())
        auc = roc_auc_score(y, x)
        assert max(auc, 1 - auc) < 0.78, (c, auc)
