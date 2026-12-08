"""Synthetic data generator for the BNPL default-risk project.

All rows in the primary BNPL dataset (`bnpl_dataset.csv`) are SIMULATED.
No external dataset is used for primary BNPL training, tuning, or model selection.
(The public UCI Credit Card Default dataset is used separately only for external methodological validation.)
The generator is a structural data-generating process (DGP):

    demographics -> latent financial_discipline -> BNPL behaviour / device signals
                 -> logistic default model (linear + interactions + latent + noise)
                 -> Bernoulli label default_90d

Marginal shapes are loosely calibrated to public BNPL industry statistics
(CFPB 2022, 2023, 2025; Federal Reserve SHED 2024; Affirm investor data).
See data_dictionary.md and the report (Section "Proposed") for details.

Usage:
    python gen_data.py                      # 30,000 rows, seed 42
    python gen_data.py --n 5000 --seed 7 --out small.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

SEED = 42
N_ROWS = 30_000
TARGET = "default_90d"

OCCUPATIONS = ["student", "office_worker", "manual_worker", "freelancer",
               "business_owner", "unemployed"]
# median monthly income in million VND, before age / city effects
OCC_MEDIAN_INCOME = {"student": 4.0, "office_worker": 14.0, "manual_worker": 8.5,
                     "freelancer": 11.0, "business_owner": 20.0, "unemployed": 3.5}

FEATURE_GROUPS = {
    "demographic": ["age", "occupation", "city_tier", "num_dependents", "monthly_income"],
    "bnpl_behaviour": ["account_age_months", "num_orders_6m", "credit_limit",
                       "total_outstanding", "debt_to_income", "credit_utilization",
                       "num_late_payments_6m", "avg_days_late", "long_tenor_ratio"],
    "device_account": ["phone_changes_12m", "night_activity_ratio", "autodebit_failures_6m"],
    "noise": ["noise_uniform", "noise_normal"],
}
CATEGORICAL = ["occupation"]
ALL_FEATURES = [c for g in FEATURE_GROUPS.values() for c in g]
NUMERIC = [c for c in ALL_FEATURES if c not in CATEGORICAL]

# Missing-value design: column -> (mechanism, target missing rate)
MISSING_PLAN = {
    "monthly_income": ("MNAR", 0.12),        # low earners hide income
    "debt_to_income": ("MAR", 0.10),         # depends on occupation
    "credit_utilization": ("MAR", 0.09),     # depends on account age
    "long_tenor_ratio": ("MAR", 0.13),       # depends on number of orders
    "night_activity_ratio": ("MAR", 0.13),   # depends on account age
    "num_dependents": ("MAR", 0.10),         # depends on age
}
OUTLIER_RATE = 0.008


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-12)


def _intercept_for_rate(score: np.ndarray, rate: float) -> float:
    """Find b such that mean(sigmoid(b + score)) == rate (bisection)."""
    lo, hi = -30.0, 30.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if expit(mid + score).mean() > rate:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def _beta_mean(rng, mean, k, n):
    mean = np.clip(mean, 0.01, 0.99)
    return rng.beta(mean * k, (1 - mean) * k, n)


def generate(n: int = N_ROWS, seed: int = SEED, noise_scale: float = 1.0,
             target_default_rate: float = 0.10, inject_missing: bool = True,
             inject_outliers: bool = True, return_latent: bool = False) -> pd.DataFrame:
    """Generate the simulated BNPL dataset.

    noise_scale scales the unexplained Gaussian noise in the default logit
    (used by the robustness experiment). target_default_rate sets the
    expected share of defaulters through the logit intercept.
    """
    rng = np.random.default_rng(seed)

    # ---------------- 1. demographics ----------------
    # Young-skewed age (BNPL users are concentrated below 35, CFPB 2023).
    age = np.clip(18 + rng.gamma(2.2, 6.0, n), 18, 65).round().astype(int)

    p_student = np.where(age <= 22, 0.55, np.where(age <= 25, 0.20, 0.01))
    base = np.array([0.38, 0.22, 0.18, 0.12, 0.10])  # office, manual, freelancer, business, unemployed
    w = np.tile(base, (n, 1))
    w[:, 3] *= np.clip(1 + (age - 30) / 25, 0.3, 2.5)  # business owners are older
    w = w / w.sum(1, keepdims=True) * (1 - p_student)[:, None]
    probs = np.column_stack([p_student, w])
    u = rng.random(n)[:, None]
    occ_idx = (u > probs.cumsum(1)).sum(1).clip(0, 5)
    occ_order = ["student", "office_worker", "manual_worker", "freelancer",
                 "business_owner", "unemployed"]
    occupation = np.array(occ_order)[occ_idx]

    city_tier = rng.choice([1, 2, 3], size=n, p=[0.45, 0.35, 0.20])
    lam_dep = np.where(occupation == "student", 0.05, 0.15 + 0.06 * np.clip(age - 24, 0, 20))
    num_dependents = np.clip(rng.poisson(lam_dep), 0, 6)

    # latent financial discipline (NEVER written to the CSV)
    discipline = _z(0.15 * (age - 31) / 10 + rng.normal(0, 1, n))

    med = np.array([OCC_MEDIAN_INCOME[o] for o in occupation])
    city_eff = np.select([city_tier == 1, city_tier == 3], [0.15, -0.15], 0.0)
    log_income = (np.log(med) + 0.025 * (age - 25) - 0.0006 * (age - 25) ** 2
                  + city_eff + 0.10 * discipline + rng.normal(0, 0.45, n))
    monthly_income = np.round(np.exp(log_income), 2)          # million VND / month
    zli = _z(log_income)

    # ---------------- 2. BNPL behaviour ----------------
    account_age = np.clip(rng.gamma(1.6, 11.0, n) * np.exp(0.10 * discipline), 1, 72).round().astype(int)
    lam_orders = np.exp(1.15 + 0.30 * (age < 30) - 0.20 * discipline + 0.006 * account_age)
    num_orders = np.clip(rng.poisson(lam_orders), 0, 40)

    credit_limit = np.clip(monthly_income * (0.8 + 0.6 * rng.random(n))
                           * (1 + account_age / 48) * np.exp(0.15 * discipline), 1, 120).round(2)
    util = expit(-0.6 - 0.45 * discipline + 0.30 * np.log1p(num_orders) - 0.15 * zli
                 + rng.normal(0, 0.8, n)) * 1.1
    util = np.where(num_orders == 0, util * 0.2, util)
    credit_utilization = np.round(np.clip(util, 0, 1.1), 4)
    total_outstanding = np.round(credit_utilization * credit_limit, 2)

    other_debt = monthly_income * rng.beta(1.5, 7, n) * np.exp(-0.20 * discipline)
    debt_to_income = np.round(np.clip((total_outstanding / 3 + other_debt) / monthly_income, 0, 3), 4)

    long_tenor_ratio = np.round(_beta_mean(rng, expit(-0.6 - 0.45 * discipline - 0.30 * zli), 5, n), 4)

    lam_late = np.exp(-1.95 - 0.70 * discipline + 0.35 * credit_utilization + 0.15 * np.log1p(num_orders))
    num_late = np.clip(rng.poisson(lam_late), 0, 12)
    days = rng.gamma(2.0, 5.0 * np.exp(-0.30 * discipline), n) + 1
    avg_days_late = np.where(num_late > 0, np.clip(days, 1, 90), 0.0).round(1)

    # ---------------- 3. device / account ----------------
    phone_changes = np.clip(rng.poisson(0.25 * np.exp(-0.35 * discipline + 0.30 * (age < 25))), 0, 8)
    night_ratio = np.round(_beta_mean(rng, expit(-2.2 - 0.30 * discipline + 0.40 * (age < 25)), 8, n), 4)
    autodebit_fail = np.clip(rng.poisson(0.30 * np.exp(-0.45 * discipline - 0.40 * zli)), 0, 10)

    # ---------------- 4. pure noise ----------------
    noise_uniform = rng.uniform(0, 1, n).round(4)
    noise_normal = rng.normal(0, 1, n).round(4)

    # ---------------- 5. default label ----------------
    zl, zd, zdt, zu = _z(num_late), _z(avg_days_late), _z(debt_to_income), _z(credit_utilization)
    zt, za, zp, zn = _z(long_tenor_ratio), _z(autodebit_fail), _z(phone_changes), _z(night_ratio)
    linear = (0.45 * zl + 0.25 * zd + 0.35 * zdt + 0.30 * zu + 0.20 * zt + 0.25 * za
              + 0.15 * zp + 0.15 * zn - 0.25 * zli - 0.20 * _z(account_age)
              + 0.10 * _z(num_dependents) + 0.08 * _z(num_orders) - 0.10 * _z(age))
    interactions = 0.40 * zdt * zu + 0.40 * zl * zt + 0.40 * zp * za
    eps = noise_scale * rng.normal(0, 2.1, n)
    score = linear + interactions - 0.80 * discipline + eps
    b0 = _intercept_for_rate(score, target_default_rate)
    p_default = expit(b0 + score)
    y = rng.binomial(1, p_default)

    df = pd.DataFrame({
        "customer_id": [f"C{seed:03d}{i:06d}" for i in range(n)],
        "age": age, "occupation": occupation, "city_tier": city_tier,
        "num_dependents": num_dependents.astype(float), "monthly_income": monthly_income,
        "account_age_months": account_age, "num_orders_6m": num_orders,
        "credit_limit": credit_limit, "total_outstanding": total_outstanding,
        "debt_to_income": debt_to_income, "credit_utilization": credit_utilization,
        "num_late_payments_6m": num_late, "avg_days_late": avg_days_late,
        "long_tenor_ratio": long_tenor_ratio, "phone_changes_12m": phone_changes,
        "night_activity_ratio": night_ratio, "autodebit_failures_6m": autodebit_fail,
        "noise_uniform": noise_uniform, "noise_normal": noise_normal,
        TARGET: y,
    })

    # ---------------- 6. missing values ----------------
    if inject_missing:
        drivers = {
            "monthly_income": -1.2 * zli,                                   # MNAR on its own value
            "debt_to_income": np.isin(occupation, ["freelancer", "unemployed", "student"]) * 1.2,
            "credit_utilization": -0.8 * _z(account_age),
            "long_tenor_ratio": -0.9 * _z(np.log1p(num_orders)),
            "night_activity_ratio": -0.7 * _z(account_age),
            "num_dependents": -0.6 * _z(age),
        }
        for col, (_, rate) in MISSING_PLAN.items():
            s = drivers[col]
            b = _intercept_for_rate(s, rate)
            mask = rng.random(n) < expit(b + s)
            df.loc[mask, col] = np.nan

    # ---------------- 7. outliers (recording errors) ----------------
    if inject_outliers:
        k = int(round(OUTLIER_RATE * n))
        idx = rng.choice(n, size=k, replace=False)
        parts = np.array_split(idx, 3)
        df.loc[parts[0], "monthly_income"] *= rng.uniform(6, 12, len(parts[0]))
        df.loc[parts[1], "total_outstanding"] *= rng.uniform(4, 8, len(parts[1]))
        df.loc[parts[2], "num_orders_6m"] += rng.integers(25, 50, len(parts[2]))
        df.attrs["outlier_idx"] = idx

    if return_latent:
        df["_financial_discipline"] = discipline
        df["_p_default"] = p_default
        df["_signal"] = linear + interactions - 0.80 * discipline
    return df


def write_dictionary(df: pd.DataFrame, path: Path) -> None:
    desc = {
        "customer_id": "Synthetic customer identifier (not a feature).",
        "age": "Age in years (18-65), right-skewed towards young adults.",
        "occupation": "Occupation category (student, office_worker, manual_worker, freelancer, business_owner, unemployed).",
        "city_tier": "City tier where the user lives (1 = large city, 3 = small town).",
        "num_dependents": "Number of financial dependents. MAR missing (depends on age).",
        "monthly_income": "Declared monthly income, million VND, log-normal by occupation, age and city. MNAR missing (low earners hide income).",
        "account_age_months": "Months since the BNPL account was opened.",
        "num_orders_6m": "Number of BNPL orders in the last 6 months.",
        "credit_limit": "Current BNPL credit limit, million VND.",
        "total_outstanding": "Total outstanding BNPL balance, million VND.",
        "debt_to_income": "Monthly debt obligations divided by monthly income. MAR missing (depends on occupation).",
        "credit_utilization": "Outstanding balance divided by credit limit (0-1.1). MAR missing (depends on account age).",
        "num_late_payments_6m": "Number of late instalments in the last 6 months.",
        "avg_days_late": "Average days past due for late instalments (0 if never late).",
        "long_tenor_ratio": "Share of orders using a long instalment plan (6-12 months). MAR missing (depends on number of orders).",
        "phone_changes_12m": "Number of phone number / SIM changes in the last 12 months.",
        "night_activity_ratio": "Share of app sessions between 00:00 and 05:00. MAR missing (depends on account age).",
        "autodebit_failures_6m": "Number of failed automatic debit attempts in the last 6 months.",
        "noise_uniform": "Pure noise, Uniform(0,1), independent of everything.",
        "noise_normal": "Pure noise, Normal(0,1), independent of everything.",
        TARGET: "Label: 1 if the user reached 90+ days past due within the observation window (simulated Bernoulli).",
    }
    group_of = {c: g for g, cols in FEATURE_GROUPS.items() for c in cols}
    lines = ["# Data dictionary: `bnpl_dataset.csv`", "",
             "**All rows in the primary BNPL dataset (`bnpl_dataset.csv`) are simulated by `gen_data.py` (seed 42). No external dataset is used for primary BNPL training or model selection (the public UCI dataset is used separately only for external validation).**", "",
             f"Rows: {len(df):,}. Default rate: {df[TARGET].mean():.2%}. "
             f"Missing cells (feature columns): {df[ALL_FEATURES].isna().mean().mean():.2%}. "
             f"Outlier rows: {OUTLIER_RATE:.1%}.", "",
             "The latent variable `financial_discipline ~ N(0,1)` drives behaviour and default risk "
             "but is intentionally NOT included in the file.", "",
             "| Column | Group | Type | Missing % | Min | Max | Description |",
             "|---|---|---|---|---|---|---|"]
    for c in df.columns:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s):
            t, mn, mx = "categorical", "-", "-"
        else:
            t = "int" if pd.api.types.is_integer_dtype(s) else "float"
            mn, mx = f"{s.min():.3g}", f"{s.max():.3g}"
        lines.append(f"| `{c}` | {group_of.get(c, '-')} | {t} | {s.isna().mean():.1%} | {mn} | {mx} | {desc[c]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_ROWS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", default="bnpl_dataset.csv")
    args = ap.parse_args()
    df = generate(args.n, args.seed)
    df.to_csv(args.out, index=False)
    write_dictionary(df, Path("data_dictionary.md"))
    summary = {"rows": len(df), "default_rate": round(float(df[TARGET].mean()), 4),
               "missing_rate": round(float(df[ALL_FEATURES].isna().mean().mean()), 4),
               "outlier_rows": int(round(OUTLIER_RATE * len(df)))}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
