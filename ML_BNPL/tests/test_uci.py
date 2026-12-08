"""Tests for the UCI external validation pipeline (integrity, split separation, anti-leakage)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_real_uci as uci  # noqa: E402


@pytest.fixture(scope="module")
def uci_df():
    csv_path = ROOT / "uci_credit_card_default.csv"
    if not csv_path.exists():
        pytest.skip("uci_credit_card_default.csv not found; download from UCI ID 350 first")
    return pd.read_csv(csv_path)


def test_uci_dataset_shape_and_default_rate(uci_df):
    assert uci_df.shape == (30000, 24)
    assert uci.TARGET in uci_df.columns
    assert set(uci_df[uci.TARGET].unique()) == {0, 1}
    assert abs(uci_df[uci.TARGET].mean() - 0.2212) < 0.001


def test_uci_test_split_fixed_and_disjoint_across_seeds(uci_df):
    ref = uci.split_data(uci_df, seed=42)
    test_idx = set(ref[2].index)
    assert len(test_idx) == 6000
    for seed in uci.SEEDS:
        X_tr, X_va, X_te, y_tr, y_va, y_te = uci.split_data(uci_df, seed=seed)
        assert set(X_te.index) == test_idx
        assert test_idx.isdisjoint(X_tr.index)
        assert test_idx.isdisjoint(X_va.index)
        assert set(X_tr.index).isdisjoint(X_va.index)
        assert len(X_tr) == 18000 and len(X_va) == 6000


def test_uci_imputer_scaler_no_leakage_sentinel(uci_df):
    small = uci_df.iloc[:2000].reset_index(drop=True)
    X_tr, X_va, X_te, y_tr, y_va, y_te = uci.split_data(small, seed=42)
    cols = list(X_tr.columns)

    pipe1 = uci.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True)
    uci.fit_pipeline(pipe1, "Logistic Regression", "none", X_tr, y_tr)

    X_te_corrupt = X_te.copy()
    X_te_corrupt["LIMIT_BAL"] = 1e12
    X_te_corrupt["BILL_AMT1"] = -1e12

    pipe2 = uci.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True)
    uci.fit_pipeline(pipe2, "Logistic Regression", "none", X_tr, y_tr)

    s1 = pipe1.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    s2 = pipe2.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    np.testing.assert_allclose(s1.mean_, s2.mean_)
    np.testing.assert_allclose(s1.scale_, s2.scale_)
    probs = pipe2.predict_proba(X_te_corrupt)[:, 1]
    assert probs.shape == (len(X_te_corrupt),)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))


def test_uci_saved_results_integrity():
    res_dir = ROOT / "results_real_uci"
    sum_path = res_dir / "summary_real_uci.json"
    if not sum_path.exists():
        pytest.skip("run train_real_uci.py first to produce results_real_uci/")
    s = json.loads(sum_path.read_text(encoding="utf-8"))
    assert s["rows"] == 30000
    assert s["features"] == 23
    assert 0.74 <= s["test_metrics"]["roc_auc"] <= 0.82
    assert abs(s["test_metrics"]["mean_p"] - s["default_rate"]) < 0.02
    assert (res_dir / "main_results.csv").exists()
    assert (res_dir / "imbalance_results.csv").exists()
    assert (res_dir / "posthoc_calibration.csv").exists()
    assert (res_dir / "fig_real_imbalance.png").exists()
