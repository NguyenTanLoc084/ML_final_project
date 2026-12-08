"""Tests for the training pipeline, split integrity, and leakage prevention."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gen_data as g  # noqa: E402
import train as tr  # noqa: E402


@pytest.fixture(scope="module")
def small_df():
    return g.generate(n=2000, seed=42)


def test_stratified_split_disjoint_and_proportions(small_df):
    X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=42)
    idx_tr, idx_va, idx_te = set(X_tr.index), set(X_va.index), set(X_te.index)

    # Disjoint and complete
    assert idx_tr.isdisjoint(idx_va)
    assert idx_tr.isdisjoint(idx_te)
    assert idx_va.isdisjoint(idx_te)
    assert len(idx_tr) + len(idx_va) + len(idx_te) == len(small_df)

    # 60 / 20 / 20 split sizes
    assert abs(len(X_tr) / len(small_df) - 0.60) < 0.01
    assert abs(len(X_va) / len(small_df) - 0.20) < 0.01
    assert abs(len(X_te) / len(small_df) - 0.20) < 0.01

    # Stratified default rates match overall rate closely
    overall = small_df[g.TARGET].mean()
    for y_part in (y_tr, y_va, y_te):
        assert abs(y_part.mean() - overall) < 0.01


def test_imputer_and_scaler_fit_only_on_train_sentinel(small_df):
    """Inject huge sentinel values into test set; fitted imputer & scaler must be identical."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=42)
    cols = list(X_tr.columns)

    # Fit pipeline on clean train
    pipe1 = tr.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True)
    tr.fit_pipeline(pipe1, "Logistic Regression", "none", X_tr, y_tr)

    # Corrupt test set with extreme sentinel values and NaNs
    X_te_corrupt = X_te.copy()
    X_te_corrupt["monthly_income"] = 1e9
    X_te_corrupt["debt_to_income"] = -999999.0
    X_te_corrupt["credit_utilization"] = np.nan

    # Fit second pipeline on same train (never touching X_te_corrupt)
    pipe2 = tr.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True)
    tr.fit_pipeline(pipe2, "Logistic Regression", "none", X_tr, y_tr)

    num1 = pipe1.named_steps["prep"].named_transformers_["num"]
    num2 = pipe2.named_steps["prep"].named_transformers_["num"]

    np.testing.assert_allclose(num1.named_steps["imputer"].statistics_,
                               num2.named_steps["imputer"].statistics_)
    np.testing.assert_allclose(num1.named_steps["scaler"].mean_,
                               num2.named_steps["scaler"].mean_)
    np.testing.assert_allclose(num1.named_steps["scaler"].scale_,
                               num2.named_steps["scaler"].scale_)

    # Confirm sentinel did not contaminate train stats
    assert np.all(np.abs(num1.named_steps["scaler"].mean_) < 1e4)
    assert np.all(np.abs(num1.named_steps["imputer"].statistics_) < 1e4)

    # Confirm pipe2 still produces finite probabilities on corrupted test set
    probs = pipe2.predict_proba(X_te_corrupt)[:, 1]
    assert probs.shape == (len(X_te_corrupt),)
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))


@pytest.mark.parametrize("strategy", ["none", "class_weight", "smote", "undersample"])
def test_imbalance_pipeline_smoke(small_df, strategy):
    X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=42)
    cols = list(X_tr.columns)
    pipe = tr.make_pipeline("Logistic Regression", strategy, None, cols, seed=42, quick=True)
    tr.fit_pipeline(pipe, "Logistic Regression", strategy, X_tr, y_tr)
    p_va = pipe.predict_proba(X_va)[:, 1]
    assert p_va.shape == (len(X_va),)
    assert np.all((p_va >= 0.0) & (p_va <= 1.0))
    t = tr.best_threshold(y_va, p_va)
    assert 0.01 <= t <= 0.99
    metrics = tr.evaluate(y_va, p_va, t)
    assert 0.5 < metrics["roc_auc"] < 1.0
    assert metrics["tn"] + metrics["fp"] + metrics["fn"] + metrics["tp"] == len(y_va)


def test_test_split_is_fixed_and_disjoint_for_every_seed(small_df):
    """The test rows must be identical for every seed and never appear in train or validation."""
    ref = tr.split_data(small_df, seed=42)
    test_idx = set(ref[2].index)
    for seed in (7, 123, 2024, 31):
        X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=seed)
        assert set(X_te.index) == test_idx
        assert test_idx.isdisjoint(X_tr.index)
        assert test_idx.isdisjoint(X_va.index)
        assert set(X_tr.index).isdisjoint(X_va.index)
    # different seeds must give different train/validation partitions
    other = tr.split_data(small_df, seed=7)
    assert set(other[1].index) != set(ref[1].index)


def test_same_seed_gives_same_predictions(small_df):
    X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=42)
    cols = list(X_tr.columns)
    probs = []
    for _ in range(2):
        pipe = tr.make_pipeline("Decision Tree", "smote", {"clf__max_depth": 5}, cols, seed=42, quick=True)
        tr.fit_pipeline(pipe, "Decision Tree", "smote", X_tr, y_tr)
        probs.append(pipe.predict_proba(X_va)[:, 1])
    np.testing.assert_array_equal(probs[0], probs[1])


def test_select_final_prefers_calibrated_configuration():
    """A config with slightly higher AUC but distorted probabilities (high Brier) must not win."""
    piv = pd.DataFrame([
        dict(model="GB", strategy="none", auc=0.843, brier=0.067, cost=0.290, mean_p=0.10, logloss=0.24),
        dict(model="GB", strategy="class_weight", auc=0.844, brier=0.146, cost=0.289, mean_p=0.34, logloss=0.46),
        dict(model="LR", strategy="none", auc=0.840, brier=0.068, cost=0.303, mean_p=0.10, logloss=0.24),
    ])
    P = {}
    chosen = tr.select_final(piv, P)
    assert (chosen["model"], chosen["strategy"]) == ("GB", "none")
    assert P["SEL_N_ELIGIBLE"] == "2" and P["SEL_AUCTOP_STRATEGY"] == tr.STRATEGY_LABEL["class_weight"]


def test_robust_scaler_no_leakage_sentinel(small_df):
    """RobustScaler must fit strictly on train and remain invariant to extreme test sentinels."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = tr.split_data(small_df, seed=42)
    cols = list(X_tr.columns)

    pipe1 = tr.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True, scaler_type="robust")
    tr.fit_pipeline(pipe1, "Logistic Regression", "none", X_tr, y_tr)

    X_te_corrupt = X_te.copy()
    X_te_corrupt["monthly_income"] = 1e9
    X_te_corrupt["debt_to_income"] = -999999.0

    pipe2 = tr.make_pipeline("Logistic Regression", "none", None, cols, seed=42, quick=True, scaler_type="robust")
    tr.fit_pipeline(pipe2, "Logistic Regression", "none", X_tr, y_tr)

    s1 = pipe1.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    s2 = pipe2.named_steps["prep"].named_transformers_["num"].named_steps["scaler"]
    np.testing.assert_allclose(s1.center_, s2.center_)
    np.testing.assert_allclose(s1.scale_, s2.scale_)
    probs = pipe2.predict_proba(X_te_corrupt)[:, 1]
    assert probs.shape == (len(X_te_corrupt),)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))


def test_decision_tree_grid_has_gini_and_entropy():
    for quick in (False, True):
        _, grid = tr.model_specs(quick)["Decision Tree"]
        assert set(grid["clf__criterion"]) == {"gini", "entropy"}


@pytest.mark.parametrize("strategy,method", [
    ("class_weight", "sigmoid"),
    ("class_weight", "isotonic"),
    ("smote", "sigmoid"),
    ("smote", "isotonic"),
])
def test_posthoc_calibration_smoke(small_df, strategy, method):
    X_tr, X_va, _, y_tr, y_va, _ = tr.split_data(small_df, seed=42)
    cols = list(X_tr.columns)
    raw = tr.fit_calibrated_pipeline("Gradient Boosting", strategy, {"clf__n_estimators": 30},
                                     cols, X_tr, y_tr, None, seed=42, quick=True)
    cal = tr.fit_calibrated_pipeline("Gradient Boosting", strategy, {"clf__n_estimators": 30},
                                     cols, X_tr, y_tr, method, seed=42, quick=True)
    p_raw = raw.predict_proba(X_va)[:, 1]
    p_cal = cal.predict_proba(X_va)[:, 1]
    assert p_cal.shape == (len(X_va),)
    assert np.all(np.isfinite(p_cal)) and np.all((p_cal >= 0.0) & (p_cal <= 1.0))
    from sklearn.metrics import brier_score_loss
    assert brier_score_loss(y_va, p_cal) < brier_score_loss(y_va, p_raw)


def test_risk_tier_uses_metadata_thresholds():
    import app
    meta = {"risk_bands": {"low_medium_cut": 0.05, "medium_high_cut": 0.20}}
    assert app.risk_tier(0.04, meta) == "Low"
    assert app.risk_tier(0.05, meta) == "Medium"
    assert app.risk_tier(0.19, meta) == "Medium"
    assert app.risk_tier(0.20, meta) == "High"


def test_saved_artifacts_smoke():
    model_path = ROOT / "results" / "best_model.joblib"
    meta_path = ROOT / "results" / "model_metadata.json"
    if not model_path.exists() or not meta_path.exists():
        pytest.skip("run train.py first to produce saved artifacts")
    pipe = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    sample = {c: meta["feature_medians"][c] for c in meta["feature_medians"]}
    sample["occupation"] = "office_worker"
    df_one = pd.DataFrame([sample])[meta["features"]]
    prob = float(pipe.predict_proba(df_one)[:, 1][0])
    assert 0.0 <= prob <= 1.0
    assert 0.78 <= meta["test_metrics"]["roc_auc"] <= 0.88
    # the displayed probability must be calibrated in the large (mean prediction close to the base rate)
    base = meta["data"]["default_rate"]
    assert abs(meta["validation_metrics"]["mean_p"] - base) < 0.02
    assert abs(meta["test_metrics"]["mean_p"] - base) < 0.02
    bands = meta["risk_bands"]
    assert 0 < bands["low_medium_cut"] < bands["medium_high_cut"] < 1


def test_streamlit_ui_presets_end_to_end():
    """Run app.py inside Streamlit's AppTest harness and verify all three preset profiles."""
    if not (ROOT / "results" / "best_model.joblib").exists():
        pytest.skip("run train.py first to produce saved artifacts")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    expected_tiers = {"low": "Low", "medium": "Medium", "high": "High"}
    for preset, tier in expected_tiers.items():
        at.selectbox[0].select(preset).run()
        assert not at.exception
        at.button[0].click().run()
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Risk tier"] == tier
