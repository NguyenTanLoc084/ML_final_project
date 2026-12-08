"""BNPL default-risk scoring app (Streamlit UI and CLI).

The model was trained on SIMULATED data (gen_data.py, seed 42). Output is for demonstration only.

Usage:
    streamlit run app.py                         # web UI
    python app.py --cli --sample low             # CLI with a preset profile (low | medium | high)
    python app.py --cli --age 24 --occupation student --monthly_income 5 --credit_utilization 0.85
    python app.py --cli --sample medium --monthly_income 6   # explicit flags override the preset

Missing inputs are replaced by training medians (occupation: office_worker), the same way the
training pipeline imputes them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
MODEL_PATH = RESULTS / "best_model.joblib"
META_PATH = RESULTS / "model_metadata.json"

PROFILE_FIELDS = [
    ("age", int), ("occupation", str), ("city_tier", int), ("num_dependents", float),
    ("monthly_income", float), ("account_age_months", int), ("num_orders_6m", int),
    ("credit_limit", float), ("total_outstanding", float), ("debt_to_income", float),
    ("credit_utilization", float), ("num_late_payments_6m", int), ("avg_days_late", float),
    ("long_tenor_ratio", float), ("phone_changes_12m", int), ("night_activity_ratio", float),
    ("autodebit_failures_6m", int),
]

SAMPLES = {
    "low": dict(age=34, occupation="office_worker", city_tier=1, num_dependents=1, monthly_income=18.0,
                account_age_months=30, num_orders_6m=3, credit_limit=25.0, total_outstanding=4.0,
                debt_to_income=0.15, credit_utilization=0.16, num_late_payments_6m=0, avg_days_late=0.0,
                long_tenor_ratio=0.10, phone_changes_12m=0, night_activity_ratio=0.04,
                autodebit_failures_6m=0),
    "medium": dict(age=27, occupation="freelancer", city_tier=2, num_dependents=0, monthly_income=10.0,
                   account_age_months=12, num_orders_6m=5, credit_limit=12.0, total_outstanding=6.5,
                   debt_to_income=0.50, credit_utilization=0.55, num_late_payments_6m=1, avg_days_late=5.0,
                   long_tenor_ratio=0.40, phone_changes_12m=1, night_activity_ratio=0.12,
                   autodebit_failures_6m=1),
    "high": dict(age=21, occupation="student", city_tier=3, num_dependents=0, monthly_income=4.0,
                 account_age_months=3, num_orders_6m=8, credit_limit=5.0, total_outstanding=4.8,
                 debt_to_income=1.2, credit_utilization=0.96, num_late_payments_6m=3, avg_days_late=20.0,
                 long_tenor_ratio=0.70, phone_changes_12m=2, night_activity_ratio=0.25,
                 autodebit_failures_6m=2),
}


def load_artifacts():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(f"Missing model artifacts in {RESULTS}. Run `python train.py` first.")
    return joblib.load(MODEL_PATH), json.loads(META_PATH.read_text(encoding="utf-8"))


def risk_tier(prob: float, meta: dict) -> str:
    """Tier boundaries come from model_metadata.json (derived on the validation split)."""
    bands = meta["risk_bands"]
    if prob >= bands["medium_high_cut"]:
        return "High"
    if prob >= bands["low_medium_cut"]:
        return "Medium"
    return "Low"


def score_customer(profile: dict, pipe, meta: dict) -> dict:
    """Return default probability, risk tier, decision and suggested BNPL limit for one customer."""
    row = {}
    for feat in meta["features"]:
        v = profile.get(feat)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            row[feat] = v
        elif feat == "occupation":
            row[feat] = "office_worker"
        elif feat == "noise_uniform":
            row[feat] = 0.5            # pure-noise columns carry no information
        elif feat == "noise_normal":
            row[feat] = 0.0
        else:
            row[feat] = meta["feature_medians"].get(feat, np.nan)
    df_one = pd.DataFrame([row])[meta["features"]]
    prob = float(pipe.predict_proba(df_one)[:, 1][0])
    tier = risk_tier(prob, meta)
    income = float(row["monthly_income"])
    base_limit = min(1.5 * max(income, 0.0), 50.0)
    limit = round(base_limit * float(meta["limit_policy"]["multipliers"][tier]), 2)
    decision = {"Low": "Approve", "Medium": "Approve with reduced limit",
                "High": "Decline or manual review"}[tier]
    return {"default_probability": round(prob, 4), "risk_tier": tier, "decision": decision,
            "recommended_bnpl_limit_million_vnd": limit,
            "thresholds": {"low_medium": round(meta["risk_bands"]["low_medium_cut"], 4),
                           "medium_high": round(meta["risk_bands"]["medium_high_cut"], 4)},
            "model": f"{meta['model']} ({meta['strategy']})"}


def run_cli(args):
    pipe, meta = load_artifacts()
    profile = dict(SAMPLES[args.sample]) if args.sample else {}
    for name, _ in PROFILE_FIELDS:
        v = getattr(args, name)
        if v is not None:
            profile[name] = v
    print(json.dumps({"input": profile, "output": score_customer(profile, pipe, meta)}, indent=2))


def run_streamlit():
    import streamlit as st

    st.set_page_config(page_title="BNPL default-risk scoring", layout="wide")
    st.title("BNPL default-risk scoring")
    st.caption("Model trained on simulated data (gen_data.py, seed 42). For demonstration only.")
    pipe, meta = load_artifacts()
    med = meta["feature_medians"]
    preset = st.selectbox("Start from a preset profile", ["(none)", "low", "medium", "high"])
    p = SAMPLES.get(preset, {})

    def d(key, default):
        return p.get(key, default)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Demographics")
        age = st.number_input("Age", 18, 65, int(d("age", round(med["age"]))))
        occ_list = meta["occupations"]
        occupation = st.selectbox("Occupation", occ_list, index=occ_list.index(d("occupation", "office_worker")))
        city_tier = st.selectbox("City tier", [1, 2, 3], index=int(d("city_tier", 1)) - 1)
        num_dependents = st.number_input("Dependents", 0, 6, int(d("num_dependents", 0)))
        monthly_income = st.number_input("Monthly income (million VND)", 0.5, 200.0,
                                         float(d("monthly_income", round(med["monthly_income"], 1))), 0.5)
    with c2:
        st.subheader("BNPL behaviour")
        account_age_months = st.number_input("Account age (months)", 1, 72, int(d("account_age_months", round(med["account_age_months"]))))
        num_orders_6m = st.number_input("Orders in last 6 months", 0, 60, int(d("num_orders_6m", round(med["num_orders_6m"]))))
        credit_limit = st.number_input("Current BNPL limit (million VND)", 1.0, 120.0, float(d("credit_limit", round(med["credit_limit"], 1))), 0.5)
        total_outstanding = st.number_input("Outstanding balance (million VND)", 0.0, 200.0, float(d("total_outstanding", round(med["total_outstanding"], 1))), 0.5)
        debt_to_income = st.slider("Debt-to-income ratio", 0.0, 3.0, float(d("debt_to_income", round(med["debt_to_income"], 2))), 0.05)
        credit_utilization = st.slider("Credit utilization", 0.0, 1.1, float(d("credit_utilization", round(med["credit_utilization"], 2))), 0.01)
        num_late_payments_6m = st.number_input("Late payments (6 months)", 0, 12, int(d("num_late_payments_6m", 0)))
        avg_days_late = st.number_input("Average days late", 0.0, 90.0, float(d("avg_days_late", 0.0)), 1.0)
        long_tenor_ratio = st.slider("Share of long-tenor orders", 0.0, 1.0, float(d("long_tenor_ratio", round(med["long_tenor_ratio"], 2))), 0.01)
    with c3:
        st.subheader("Device and account")
        phone_changes_12m = st.number_input("Phone number changes (12 months)", 0, 8, int(d("phone_changes_12m", 0)))
        night_activity_ratio = st.slider("Night activity share (00:00-05:00)", 0.0, 1.0, float(d("night_activity_ratio", round(med["night_activity_ratio"], 2))), 0.01)
        autodebit_failures_6m = st.number_input("Failed auto-debits (6 months)", 0, 10, int(d("autodebit_failures_6m", 0)))

    if st.button("Score customer", type="primary"):
        profile = dict(age=age, occupation=occupation, city_tier=city_tier, num_dependents=num_dependents,
                       monthly_income=monthly_income, account_age_months=account_age_months,
                       num_orders_6m=num_orders_6m, credit_limit=credit_limit,
                       total_outstanding=total_outstanding, debt_to_income=debt_to_income,
                       credit_utilization=credit_utilization, num_late_payments_6m=num_late_payments_6m,
                       avg_days_late=avg_days_late, long_tenor_ratio=long_tenor_ratio,
                       phone_changes_12m=phone_changes_12m, night_activity_ratio=night_activity_ratio,
                       autodebit_failures_6m=autodebit_failures_6m)
        res = score_customer(profile, pipe, meta)
        m1, m2, m3 = st.columns(3)
        m1.metric("90-day default probability", f"{100 * res['default_probability']:.1f}%")
        m2.metric("Risk tier", res["risk_tier"])
        m3.metric("Suggested BNPL limit", f"{res['recommended_bnpl_limit_million_vnd']:.1f} million VND")
        st.info(f"Decision: {res['decision']}. Tier boundaries: Low below {res['thresholds']['low_medium']:.3f}, "
                f"High from {res['thresholds']['medium_high']:.3f}. Model: {res['model']}.")


def parse_args():
    ap = argparse.ArgumentParser(description="BNPL default-risk scoring")
    ap.add_argument("--cli", action="store_true", help="run in the terminal instead of Streamlit")
    ap.add_argument("--sample", choices=list(SAMPLES), help="preset profile to start from")
    for name, typ in PROFILE_FIELDS:
        ap.add_argument(f"--{name}", type=typ, default=None)
    return ap.parse_known_args()[0]


if __name__ == "__main__":
    a = parse_args()
    run_cli(a) if a.cli else run_streamlit()
