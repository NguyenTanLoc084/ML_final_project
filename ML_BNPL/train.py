"""Full experiment pipeline for the BNPL default-risk project.

One command reproduces every table and figure in results/:

    python train.py                          # full run (5 seeds), writes to results/
    python train.py --quick                  # fast smoke run (small data, 2 seeds, tiny grids)
    python train.py --results-dir other_dir  # write outputs somewhere else

Protocol
--------
* 60/20/20 stratified split. The 20% test part is fixed (seed 42) for every repetition; the
  seed only changes the train/validation partition of the other 80%.
* Hyper-parameters tuned by 5-fold stratified CV on the TRAIN part only.
* All preprocessing and resampling live inside an imblearn Pipeline, so they are
  fitted on training folds only.
* Decision threshold chosen on VALIDATION by minimising cost = 5*FN + 1*FP.
* Final model chosen on VALIDATION only (calibration filter, then lowest cost); the TEST part
  is evaluated after that choice and is never used for any decision.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from imblearn.over_sampling import SMOTE  # noqa: E402
from imblearn.pipeline import Pipeline  # noqa: E402
from imblearn.under_sampling import RandomUnderSampler  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin, clone  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV, calibration_curve  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,  # noqa: E402
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             confusion_matrix, f1_score, log_loss,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,  # noqa: E402
                                     learning_curve, train_test_split,
                                     validation_curve)
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline as SkPipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

import gen_data as g  # noqa: E402

warnings.filterwarnings("ignore")

RESULTS = Path("results")
DATA_PATH = Path("bnpl_dataset.csv")
SEEDS = [42, 7, 123, 2024, 31]
MAIN_SEED = 42
TEST_SEED = 42            # fixed outer test split, identical for every seed
BRIER_TOLERANCE = 1.10    # model-selection filter: Brier within 10% of the best configuration
LOW_QUANTILE = 0.50       # Low risk tier = below this quantile of validation scores
COST_FN, COST_FP = 5.0, 1.0
STRATEGIES = ["none", "class_weight", "smote", "undersample"]
STRATEGY_LABEL = {
    "none": "Không xử lý (None)",
    "class_weight": "Trọng số lớp (Class weight)",
    "smote": "SMOTE",
    "undersample": "Giảm mẫu (Undersampling)",
}
STRATEGY_SHORT = {
    "none": "Không xử lý",
    "class_weight": "Trọng số lớp",
    "smote": "SMOTE",
    "undersample": "Giảm mẫu",
}
GROUP_LABEL = {
    "demographic": "Nhân khẩu học",
    "bnpl_behaviour": "Hành vi BNPL",
    "device_account": "Thiết bị & tài khoản",
    "noise": "Biến nhiễu",
}
RISK_LABEL = {"Low": "Thấp", "Medium": "Trung bình", "High": "Cao"}
CLASS_WEIGHT_MODELS = {"Logistic Regression", "Decision Tree", "Random Forest"}
SAMPLE_WEIGHT_MODELS = {"AdaBoost", "Gradient Boosting"}
DPI = 300

MODEL_ORDER = ["Logistic Regression", "kNN", "Decision Tree", "Gaussian NB",
               "AdaBoost", "Gradient Boosting", "Random Forest"]


def configure_plot_style():
    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False


class BalancedSampleWeightEstimator(ClassifierMixin, BaseEstimator):
    """Wrapper passing balanced sample weights into pipeline clf step for CalibratedClassifierCV."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator)
        sw = compute_sample_weight("balanced", y)
        self.estimator_.fit(X, y, clf__sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


def model_specs(quick: bool = False):
    """Return {name: (estimator factory, CV grid)}."""
    if quick:
        return {
            "Logistic Regression": (lambda: LogisticRegression(solver="liblinear", max_iter=5000),
                                    {"clf__l1_ratio": [0.0, 1.0], "clf__C": [0.1, 1.0]}),
            "kNN": (lambda: KNeighborsClassifier(), {"clf__n_neighbors": [25]}),
            "Decision Tree": (lambda: DecisionTreeClassifier(),
                              {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [4, 6]}),
            "Gaussian NB": (lambda: GaussianNB(), {"clf__var_smoothing": [1e-9]}),
            "AdaBoost": (lambda: AdaBoostClassifier(), {"clf__n_estimators": [50]}),
            "Gradient Boosting": (lambda: GradientBoostingClassifier(), {"clf__n_estimators": [60]}),
            "Random Forest": (lambda: RandomForestClassifier(n_jobs=1), {"clf__n_estimators": [60],
                                                                        "clf__min_samples_leaf": [10]}),
        }
    return {
        "Logistic Regression": (lambda: LogisticRegression(solver="liblinear", max_iter=5000),
                                {"clf__l1_ratio": [0.0, 1.0], "clf__C": [0.01, 0.1, 1.0, 10.0]}),
        "kNN": (lambda: KNeighborsClassifier(),
                {"clf__n_neighbors": [25, 75, 151], "clf__weights": ["uniform", "distance"]}),
        "Decision Tree": (lambda: DecisionTreeClassifier(),
                          {"clf__criterion": ["gini", "entropy"],
                           "clf__max_depth": [3, 5, 7, 10], "clf__min_samples_leaf": [20, 100]}),
        "Gaussian NB": (lambda: GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
        "AdaBoost": (lambda: AdaBoostClassifier(),
                     {"clf__n_estimators": [100, 300], "clf__learning_rate": [0.1, 0.5, 1.0]}),
        "Gradient Boosting": (lambda: GradientBoostingClassifier(subsample=0.8),
                              {"clf__n_estimators": [150, 300], "clf__max_depth": [2, 3],
                               "clf__learning_rate": [0.05, 0.1]}),
        "Random Forest": (lambda: RandomForestClassifier(n_estimators=300, n_jobs=1),
                          {"clf__max_depth": [8, 14, None], "clf__min_samples_leaf": [5, 20],
                           "clf__max_features": ["sqrt"]}),
    }


# ----------------------------------------------------------------------------- helpers
def feature_lists(columns):
    cat = [c for c in g.CATEGORICAL if c in columns]
    num = [c for c in columns if c not in cat]
    return num, cat


def build_preprocessor(numeric, categorical, scaler_type="standard"):
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    num = SkPipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                      ("scaler", scaler)])
    transformers = [("num", num, numeric)]
    if categorical:
        cat = SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        transformers.append(("cat", cat, categorical))
    return ColumnTransformer(transformers)


def make_pipeline(name, strategy, params, columns, seed, quick=False, scaler_type="standard"):
    factory, _ = model_specs(quick)[name]
    num, cat = feature_lists(columns)
    steps = [("prep", build_preprocessor(num, cat, scaler_type=scaler_type))]
    if strategy == "smote":
        steps.append(("sampler", SMOTE(random_state=seed)))
    elif strategy == "undersample":
        steps.append(("sampler", RandomUnderSampler(random_state=seed)))
    clf = factory()
    if "random_state" in clf.get_params():
        clf.set_params(random_state=seed)
    steps.append(("clf", clf))
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    if strategy == "class_weight" and name in CLASS_WEIGHT_MODELS:
        pipe.set_params(clf__class_weight="balanced")
    return pipe


def strategy_supported(name, strategy):
    if strategy != "class_weight":
        return True
    return name in CLASS_WEIGHT_MODELS or name in SAMPLE_WEIGHT_MODELS


def fit_pipeline(pipe, name, strategy, X, y):
    if strategy == "class_weight" and name in SAMPLE_WEIGHT_MODELS:
        pipe.fit(X, y, clf__sample_weight=compute_sample_weight("balanced", y))
    else:
        pipe.fit(X, y)
    return pipe


def split_data(df, seed):
    """60/20/20 stratified split.

    The 20% test part is FIXED (random_state=TEST_SEED for every seed), so a test row is never
    used for training, tuning or model selection under any seed. The seed only changes how the
    remaining 80% is divided into train (60% of all rows) and validation (20% of all rows).
    """
    X = df[[c for c in df.columns if c not in (g.TARGET, "customer_id")]]
    y = df[g.TARGET].to_numpy()
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, stratify=y,
                                                random_state=TEST_SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp,
                                              random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def cost_curve(y, p, grid=None):
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2) if grid is None else grid
    costs = np.array([COST_FN * np.sum((p < t) & (y == 1)) + COST_FP * np.sum((p >= t) & (y == 0))
                      for t in grid])
    return grid, costs


def best_threshold(y, p):
    grid, costs = cost_curve(y, p)
    i = int(np.argmin(costs))
    return float(grid[i])


def evaluate(y, p, t):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "f1": f1_score(y, pred), "ks": ks_2samp(p[y == 1], p[y == 0]).statistic,
        "log_loss": log_loss(y, pc), "brier": brier_score_loss(y, p), "mean_p": float(np.mean(p)),
        "threshold": t, "cost": COST_FN * fn + COST_FP * fp,
        "cost_per_customer": (COST_FN * fn + COST_FP * fp) / len(y),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tune(name, X_tr, y_tr, seed, quick):
    _, grid = model_specs(quick)[name]
    pipe = make_pipeline(name, "none", None, list(X_tr.columns), seed, quick)
    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="roc_auc", n_jobs=-1, refit=True)
    t0 = time.time()
    gs.fit(X_tr, y_tr)
    return gs, time.time() - t0


def run_config(name, strategy, params, data, seed, quick, cols=None, eval_test=False, scaler_type="standard"):
    """Fit one configuration on train, pick threshold on val, return metrics."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    cols = list(X_tr.columns) if cols is None else cols
    pipe = make_pipeline(name, strategy, params, cols, seed, quick, scaler_type=scaler_type)
    t0 = time.time()
    fit_pipeline(pipe, name, strategy, X_tr[cols], y_tr)
    fit_time = time.time() - t0
    p_va = pipe.predict_proba(X_va[cols])[:, 1]
    t = best_threshold(y_va, p_va)
    out = {"model": name, "strategy": strategy, "seed": seed, "fit_time": fit_time,
           **{f"val_{k}": v for k, v in evaluate(y_va, p_va, t).items()}}
    out["train_roc_auc"] = roc_auc_score(y_tr, pipe.predict_proba(X_tr[cols])[:, 1])
    if eval_test:
        p_te = pipe.predict_proba(X_te[cols])[:, 1]
        out.update({f"test_{k}": v for k, v in evaluate(y_te, p_te, t).items()})
    return out


def ms(series, d=3):
    return f"{series.mean():.{d}f} \u00b1 {series.std(ddof=1):.{d}f}"


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def table_spec(df, align, header=None):
    """Plain table description (header, rows, column alignment) saved to results/tables.json."""
    header = header or list(df.columns)
    return {"header": [str(h) for h in header], "align": align,
            "rows": [[str(v) for v in r] for r in df.values.tolist()]}


def tex_escape(s):
    """Kept as a no-op name: feature names are stored verbatim (no LaTeX escaping needed)."""
    return str(s)


# ----------------------------------------------------------------------------- stages
def stage_eda(df, P):
    y = df[g.TARGET]
    P["N_ROWS"] = f"{len(df):,}"
    P["N_FEATURES"] = str(len(g.ALL_FEATURES))
    P["DEFAULT_RATE"] = f"{100 * y.mean():.2f}"
    P["N_DEFAULT"] = f"{int(y.sum()):,}"
    P["MISSING_RATE"] = f"{100 * df[g.ALL_FEATURES].isna().mean().mean():.2f}"
    P["INCOME_MISSING"] = f"{100 * df['monthly_income'].isna().mean():.1f}"
    P["OUTLIER_ROWS"] = str(int(round(g.OUTLIER_RATE * len(df))))
    P["AGE_MEAN"] = f"{df['age'].mean():.1f}"
    P["AGE_U35"] = f"{100 * (df['age'] < 35).mean():.1f}"
    P["INCOME_MEDIAN"] = f"{df['monthly_income'].median():.1f}"
    P["P_LATE"] = f"{100 * (df['num_late_payments_6m'] > 0).mean():.1f}"
    P["MULTI_ORDER_SHARE"] = f"{100 * (df['num_orders_6m'] >= 2).mean():.1f}"
    # default rate among users who were late vs never late
    late = df["num_late_payments_6m"] > 0
    P["DR_LATE"] = f"{100 * y[late].mean():.1f}"
    P["DR_NOTLATE"] = f"{100 * y[~late].mean():.1f}"

    # Directional check against published figures (Federal Reserve SHED 2023, Table 25)
    ag = pd.cut(df["age"], bins=[17, 29, 44, 59, 200], labels=["18-29", "30-44", "45-59", "60+"])
    late_flag = (df["num_late_payments_6m"] > 0)
    fed_age = {"18-29": 23, "30-44": 20, "45-59": 19, "60+": 8}
    rows = []
    for lab in ["18-29", "30-44", "45-59", "60+"]:
        m = (ag == lab).to_numpy()
        rows.append([f"Độ tuổi {lab}", f"{100 * m.mean():.1f}", f"{100 * late_flag[m].mean():.1f}",
                     str(fed_age[lab]), f"{100 * y[m].mean():.1f}"])
        P[f"AGE_{lab.replace('-', '_').replace('+', 'P')}_SHARE"] = f"{100 * m.mean():.1f}"
        P[f"AGE_{lab.replace('-', '_').replace('+', 'P')}_LATE"] = f"{100 * late_flag[m].mean():.1f}"
    iq = pd.qcut(df["monthly_income"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    fed_inc = {"Q1": 31, "Q2": 21, "Q3": 17, "Q4": 9}
    for lab in ["Q1", "Q2", "Q3", "Q4"]:
        m = (iq == lab).to_numpy()
        rows.append([f"Tứ phân vị thu nhập {lab}" + (" (thấp nhất)" if lab == "Q1" else " (cao nhất)" if lab == "Q4" else ""),
                     f"{100 * m.mean():.1f}", f"{100 * late_flag[m].mean():.1f}", str(fed_inc[lab]),
                     f"{100 * y[m].mean():.1f}"])
        P[f"INC_{lab}_LATE"] = f"{100 * late_flag[m].mean():.1f}"
    P["TAB_FED_COMPARE"] = table_spec(pd.DataFrame(rows), "lcccc",
                                      ["Nhóm khách hàng", "Tỷ trọng mẫu (%)", "Mô phỏng: trễ >=1 lần/6 tháng (%)",
                                       "Fed SHED 2023: trễ hạn (%)", "Tỷ lệ nợ xấu mô phỏng (%)"])

    # Figure: class balance + missing rate
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 2.2]})
    counts = y.value_counts().sort_index()
    ax[0].bar(["Không nợ xấu (0)", "Nợ xấu (1)"], counts.values, color=["#4C72B0", "#C44E52"])
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}\n({v / len(y):.1%})", ha="center", va="bottom", fontsize=9)
    ax[0].set_ylim(0, counts.max() * 1.22)
    ax[0].set_ylabel("Số lượng khách hàng")
    ax[0].set_title("Phân phối lớp mục tiêu (default_90d)")
    miss = df[g.ALL_FEATURES].isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    ax[1].barh(miss.index[::-1], 100 * miss.values[::-1], color="#55A868")
    ax[1].set_xlabel("Tỷ lệ giá trị thiếu (%)")
    ax[1].set_title("Tỷ lệ giá trị thiếu theo đặc trưng")
    savefig(fig, "fig_class_missing.png")

    # Figure: histograms by class
    cols = ["num_late_payments_6m", "avg_days_late", "credit_utilization", "debt_to_income",
            "long_tenor_ratio", "monthly_income", "autodebit_failures_6m", "night_activity_ratio",
            "noise_normal"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for idx_ax, (ax, c) in enumerate(zip(axes.ravel(), cols)):
        sub = df[[c, g.TARGET]].dropna()
        hi = sub[c].quantile(0.99)
        sub = sub[sub[c] <= hi].copy()
        sub["Trạng thái"] = sub[g.TARGET].map({0: "Không nợ xấu (0)", 1: "Nợ xấu (1)"})
        discrete = sub[c].nunique() < 15
        sns.histplot(data=sub, x=c, hue="Trạng thái", stat="density", common_norm=False,
                     discrete=discrete, bins=None if discrete else 40, element="step",
                     palette={"Không nợ xấu (0)": "#4C72B0", "Nợ xấu (1)": "#C44E52"},
                     legend=(idx_ax == 0), ax=ax)
        ax.set_title(c)
        ax.set_xlabel("")
        ax.set_ylabel("Mật độ")
        if idx_ax == 0 and ax.get_legend() is not None:
            ax.get_legend().set_title("")
    fig.suptitle("Phân phối theo lớp của các đặc trưng rủi ro chính và biến nhiễu (cắt phân vị 99%)", y=1.01, fontsize=11)
    savefig(fig, "fig_hist_by_class.png")

    # Figure: correlation heatmap
    num = [c for c in g.NUMERIC] + [g.TARGET]
    corr = df[num].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 6.5}, cbar_kws={"shrink": 0.7, "label": "Hệ số tương quan Spearman"}, ax=ax)
    ax.set_title("Ma trận tương quan hạng Spearman (các đặc trưng số và default_90d)")
    savefig(fig, "fig_corr_heatmap.png")
    tc = corr[g.TARGET].drop(g.TARGET)
    P["TOP_CORR_FEATURE"] = tex_escape(tc.abs().idxmax())
    P["TOP_CORR_VALUE"] = f"{tc[tc.abs().idxmax()]:.2f}"
    P["NOISE_CORR_MAX"] = f"{tc[['noise_uniform', 'noise_normal']].abs().max():.3f}"
    P["CORR_UTIL_DTI"] = f"{corr.loc['credit_utilization', 'debt_to_income']:.2f}"
    P["CORR_LIMIT_INCOME"] = f"{corr.loc['credit_limit', 'monthly_income']:.2f}"

    # Table: feature summary by class
    rows = []
    group_of = {c: grp for grp, cs in g.FEATURE_GROUPS.items() for c in cs}
    for c in g.NUMERIC:
        rows.append([c, GROUP_LABEL.get(group_of[c], group_of[c].replace("_", " ")),
                     f"{100 * df[c].isna().mean():.1f}",
                     f"{df.loc[y == 0, c].median():.2f}", f"{df.loc[y == 1, c].median():.2f}",
                     f"{tc[c]:+.2f}"])
    P["TAB_FEATURES"] = table_spec(pd.DataFrame(rows), "llrrrr",
                                   ["Đặc trưng", "Nhóm", "Thiếu (%)", "Trung vị (y=0)", "Trung vị (y=1)",
                                    "Tương quan Spearman với y"])


def stage_main(df, quick, P):
    specs = model_specs(quick)
    rows, params, cv_scores, dt_crit_rows = [], {}, {}, []
    for seed in (SEEDS[:2] if quick else SEEDS):
        data = split_data(df, seed)
        X_tr, X_va, X_te, y_tr, y_va, y_te = data
        if seed == MAIN_SEED:
            P["N_TRAIN"], P["N_VAL"], P["N_TEST"] = f"{len(y_tr):,}", f"{len(y_va):,}", f"{len(y_te):,}"
            P["DR_TRAIN"] = f"{100 * y_tr.mean():.2f}"
            P["DR_VAL"] = f"{100 * y_va.mean():.2f}"
            P["DR_TEST"] = f"{100 * y_te.mean():.2f}"
        params[seed] = {}
        for name in specs:
            gs, tune_time = tune(name, X_tr, y_tr, seed, quick)
            params[seed][name] = gs.best_params_
            cv_scores[(seed, name)] = gs.best_score_
            pipe = gs.best_estimator_
            p_va = pipe.predict_proba(X_va)[:, 1]
            t = best_threshold(y_va, p_va)
            r = {"model": name, "strategy": "none", "seed": seed, "tune_time": tune_time,
                 "cv_roc_auc": gs.best_score_,
                 "train_roc_auc": roc_auc_score(y_tr, pipe.predict_proba(X_tr)[:, 1]),
                 **{f"val_{k}": v for k, v in evaluate(y_va, p_va, t).items()}}
            rows.append(r)
            if name == "Decision Tree":
                cv_df = pd.DataFrame(gs.cv_results_)
                for crit in ("gini", "entropy"):
                    sub = cv_df[cv_df["param_clf__criterion"] == crit]
                    best_idx = sub["mean_test_score"].idxmax()
                    best_pr = dict(sub.loc[best_idx, "params"])
                    best_cv = float(sub.loc[best_idx, "mean_test_score"])
                    p_crit = make_pipeline("Decision Tree", "none", best_pr, list(X_tr.columns), seed, quick)
                    fit_pipeline(p_crit, "Decision Tree", "none", X_tr, y_tr)
                    pr_va = p_crit.predict_proba(X_va)[:, 1]
                    t_c = best_threshold(y_va, pr_va)
                    ev = evaluate(y_va, pr_va, t_c)
                    dt_crit_rows.append({
                        "seed": seed, "criterion": crit, "cv_roc_auc": best_cv,
                        "selected_by_cv": int(gs.best_params_.get("clf__criterion") == crit),
                        "best_params": json.dumps(best_pr),
                        **{f"val_{k}": v for k, v in ev.items()},
                    })
            print(f"[main] seed={seed} {name:20s} cv={gs.best_score_:.4f} val_auc={r['val_roc_auc']:.4f} "
                  f"({tune_time:.1f}s) {gs.best_params_}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "main_results.csv", index=False)
    dt_crit = pd.DataFrame(dt_crit_rows)
    dt_crit.to_csv(RESULTS / "dt_criterion_comparison.csv", index=False)
    json.dump({str(k): v for k, v in params.items()}, open(RESULTS / "tuned_params.json", "w"),
              indent=2, default=str)
    return res, params, dt_crit


def report_main(res, params, dt_crit, P):
    agg = res.groupby("model")
    order = agg["val_roc_auc"].mean().sort_values(ascending=False).index.tolist()
    rows1, rows2 = [], []
    for m in order:
        s = res[res.model == m]
        rows1.append([m, ms(s.cv_roc_auc), ms(s.train_roc_auc), ms(s.val_roc_auc), ms(s.val_pr_auc),
                      ms(s.val_ks)])
        rows2.append([m, ms(s.val_precision), ms(s.val_recall), ms(s.val_f1), ms(s.val_log_loss),
                      ms(s.val_brier, 4)])
    P["TAB_MAIN_RANK"] = table_spec(pd.DataFrame(rows1), "lccccc",
                                     ["Mô hình", "CV ROC-AUC", "Huấn luyện ROC-AUC", "Kiểm định ROC-AUC",
                                      "Kiểm định PR-AUC", "Kiểm định KS"])
    P["TAB_MAIN_THRESH"] = table_spec(pd.DataFrame(rows2), "lccccc",
                                      ["Mô hình", "Precision", "Recall", "F1", "Log loss", "Brier"])
    best, worst = order[0], order[-1]
    mean_auc = agg["val_roc_auc"].mean()
    mean_pr = agg["val_pr_auc"].mean()
    P["MAIN_BEST_MODEL"] = best
    P["MAIN_BEST_AUC"] = f"{mean_auc[best]:.3f}"
    P["MAIN_BEST_PRAUC"] = f"{mean_pr[best]:.3f}"
    P["MAIN_SECOND_MODEL"] = order[1]
    P["MAIN_SECOND_AUC"] = f"{mean_auc[order[1]]:.3f}"
    P["MAIN_WORST_MODEL"] = worst
    P["MAIN_WORST_AUC"] = f"{mean_auc[worst]:.3f}"
    for m in MODEL_ORDER:
        key = m.upper().replace(" ", "_")
        s = res[res.model == m]
        P[f"AUC_{key}"] = f"{s.val_roc_auc.mean():.3f}"
        P[f"PRAUC_{key}"] = f"{s.val_pr_auc.mean():.3f}"
        P[f"GAP_{key}"] = f"{(s.train_roc_auc - s.val_roc_auc).mean():.3f}"
        P[f"STD_{key}"] = f"{s.val_roc_auc.std(ddof=1):.3f}"
        P[f"BRIER_{key}"] = f"{s.val_brier.mean():.4f}"
        P[f"LOGLOSS_{key}"] = f"{s.val_log_loss.mean():.3f}"
    P["MAX_STD_AUC"] = f"{agg['val_roc_auc'].std().max():.3f}"
    P["RF_RANK"] = str(order.index("Random Forest") + 1)
    P["BASE_PRAUC"] = f"{res.val_tp.add(res.val_fn).iloc[0] / (res.val_tp + res.val_fn + res.val_tn + res.val_fp).iloc[0]:.3f}"

    # Decision Tree Gini vs Entropy summary table
    crit_rows = []
    crit_label = {"gini": "Gini", "entropy": "Entropy (Information Gain)"}
    for crit in ("gini", "entropy"):
        s = dt_crit[dt_crit.criterion == crit]
        crit_rows.append([
            crit_label[crit],
            ms(s.cv_roc_auc),
            ms(s.val_roc_auc),
            ms(s.val_pr_auc),
            ms(s.val_brier, 4),
            ms(s.val_cost_per_customer),
            f"{int(s.selected_by_cv.sum())}/{len(s)}",
        ])
        ck = crit.upper()
        P[f"DT_{ck}_CV_AUC"] = f"{s.cv_roc_auc.mean():.3f}"
        P[f"DT_{ck}_VAL_AUC"] = f"{s.val_roc_auc.mean():.3f}"
        P[f"DT_{ck}_VAL_PR"] = f"{s.val_pr_auc.mean():.3f}"
        P[f"DT_{ck}_BRIER"] = f"{s.val_brier.mean():.4f}"
        P[f"DT_{ck}_COST"] = f"{s.val_cost_per_customer.mean():.3f}"
        P[f"DT_{ck}_WINS"] = str(int(s.selected_by_cv.sum()))
    P["DT_BEST_CRITERION"] = str(params[MAIN_SEED]["Decision Tree"].get("clf__criterion", "gini"))
    P["TAB_DT_CRITERION"] = table_spec(
        pd.DataFrame(crit_rows), "lcccccc",
        ["Tiêu chí tách nút", "CV ROC-AUC", "Kiểm định ROC-AUC", "Kiểm định PR-AUC",
         "Brier", "Chi phí/KH", "Số seed CV chọn"]
    )

    # tuned params table (main seed)
    rows = []
    for m in MODEL_ORDER:
        pr = params[MAIN_SEED][m]
        txt = ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in pr.items())
        txt = txt.replace("l1_ratio=0.0", "penalty=L2").replace("l1_ratio=1.0", "penalty=L1")
        r = res[(res.model == m) & (res.seed == MAIN_SEED)].iloc[0]
        rows.append([m, txt, f"{r.cv_roc_auc:.3f}"])
    P["TAB_PARAMS"] = table_spec(pd.DataFrame(rows), "llc",
                                 ["Mô hình", "Siêu tham số được chọn (seed 42)", "CV ROC-AUC"])
    lr_pen = params[MAIN_SEED]["Logistic Regression"]["clf__l1_ratio"]
    P["LR_BEST_PENALTY"] = "L1" if lr_pen == 1.0 else "L2"
    P["LR_BEST_C"] = str(params[MAIN_SEED]["Logistic Regression"]["clf__C"])

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, met, lab in [(ax[0], "val_roc_auc", "ROC-AUC"), (ax[1], "val_pr_auc", "PR-AUC")]:
        m_ = agg[met].mean().reindex(order)
        s_ = agg[met].std().reindex(order)
        colors = ["#C44E52" if n == best else ("#8172B2" if n == "Random Forest" else "#4C72B0")
                  for n in order]
        a.barh(order[::-1], m_.values[::-1], xerr=s_.values[::-1], color=colors[::-1], capsize=3)
        lo = max(0.0, m_.min() - 0.08)
        a.set_xlim(lo, min(1.0, m_.max() + 0.04))
        for i, (v, sd) in enumerate(zip(m_.values[::-1], s_.values[::-1])):
            a.text(v + sd + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
        a.set_xlabel(f"{lab} trên tập kiểm định (TB \u00b1 ĐLC, {len(res['seed'].unique())} seed)")
    ax[0].set_title("Chất lượng xếp hạng (ROC-AUC)")
    ax[1].set_title("Chất lượng Precision–Recall (PR-AUC)")
    savefig(fig, "fig_model_comparison.png")
    return order


def stage_scaler_comparison(df, params, quick, P):
    """Compare StandardScaler vs RobustScaler on scale-sensitive models (LR, kNN) over 5 val seeds."""
    seeds = SEEDS[:2] if quick else SEEDS
    datas = {s: split_data(df, s) for s in seeds}
    models = ["Logistic Regression", "kNN"]
    scalers = [("standard", "StandardScaler"), ("robust", "RobustScaler")]
    tasks = [(m, sc_key, s) for s in seeds for m in models for sc_key, _ in scalers]
    out = Parallel(n_jobs=-1, verbose=0)(
        delayed(run_config)(m, "none", params[s][m], datas[s], s, quick, None, False, sc_key)
        for m, sc_key, s in tasks
    )
    res = pd.DataFrame(out)
    res["scaler"] = [t[1] for t in tasks]
    res.to_csv(RESULTS / "scaler_comparison.csv", index=False)

    rows = []
    for m in models:
        mkey = "LR" if m == "Logistic Regression" else "KNN"
        for sc_key, sc_lab in scalers:
            s = res[(res.model == m) & (res.scaler == sc_key)]
            rows.append([
                m, sc_lab,
                ms(s.val_roc_auc), ms(s.val_pr_auc),
                ms(s.val_brier, 4), ms(s.val_cost_per_customer),
            ])
            skey = "STD" if sc_key == "standard" else "ROB"
            P[f"SCALER_{mkey}_{skey}_AUC"] = f"{s.val_roc_auc.mean():.3f}"
            P[f"SCALER_{mkey}_{skey}_PR"] = f"{s.val_pr_auc.mean():.3f}"
            P[f"SCALER_{mkey}_{skey}_BRIER"] = f"{s.val_brier.mean():.4f}"
            P[f"SCALER_{mkey}_{skey}_COST"] = f"{s.val_cost_per_customer.mean():.3f}"
        d_auc = (res[(res.model == m) & (res.scaler == "robust")].val_roc_auc.mean()
                 - res[(res.model == m) & (res.scaler == "standard")].val_roc_auc.mean())
        P[f"SCALER_{mkey}_DELTA_AUC"] = f"{d_auc:+.4f}"

    P["TAB_SCALER"] = table_spec(
        pd.DataFrame(rows), "llcccc",
        ["Mô hình", "Bộ chuẩn hóa", "Kiểm định ROC-AUC", "Kiểm định PR-AUC", "Brier", "Chi phí/KH"]
    )
    return res


def stage_imbalance(df, params, quick, P):
    seeds = SEEDS[:2] if quick else SEEDS
    datas = {s: split_data(df, s) for s in seeds}
    tasks = [(m, st, s) for s in seeds for m in MODEL_ORDER for st in STRATEGIES if strategy_supported(m, st)]
    out = Parallel(n_jobs=-1, verbose=0)(
        delayed(run_config)(m, st, params[s][m], datas[s], s, quick) for m, st, s in tasks)
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "imbalance_results.csv", index=False)

    piv = res.groupby(["model", "strategy"]).agg(
        auc=("val_roc_auc", "mean"), auc_sd=("val_roc_auc", "std"), pr=("val_pr_auc", "mean"),
        recall=("val_recall", "mean"), f1=("val_f1", "mean"), brier=("val_brier", "mean"),
        logloss=("val_log_loss", "mean"), mean_p=("val_mean_p", "mean"),
        cost=("val_cost_per_customer", "mean")).reset_index()

    def cell(m, st, col, fmt):
        r = piv[(piv.model == m) & (piv.strategy == st)]
        if r.empty:
            return "Không hỗ trợ"
        if col == "auc":
            return f"{r.auc.iloc[0]:.3f} \u00b1 {r.auc_sd.iloc[0]:.3f}"
        return fmt.format(r[col].iloc[0])

    for col, key, fmt in [("auc", "TAB_IMB_AUC", None), ("brier", "TAB_IMB_BRIER", "{:.4f}"),
                          ("cost", "TAB_IMB_COST", "{:.3f}"), ("f1", "TAB_IMB_F1", "{:.3f}"),
                          ("mean_p", "TAB_IMB_MEANP", "{:.3f}")]:
        rows = [[m] + [cell(m, st, col, fmt) for st in STRATEGIES] for m in MODEL_ORDER]
        P[key] = table_spec(pd.DataFrame(rows), "lcccc", ["Mô hình"] + [STRATEGY_LABEL[s] for s in STRATEGIES])

    # combined table: F1 / Brier / cost compact
    rows = []
    for m in MODEL_ORDER:
        rows.append([m] + [cell(m, st, "f1", "{:.3f}") + " / " + cell(m, st, "brier", "{:.3f}")
                           if cell(m, st, "f1", "{:.3f}") != "Không hỗ trợ" else "Không hỗ trợ" for st in STRATEGIES])
    P["TAB_IMB_F1_BRIER"] = table_spec(pd.DataFrame(rows), "lcccc",
                                       ["Mô hình"] + [STRATEGY_LABEL[s] for s in STRATEGIES])

    # figure: heatmaps
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, col, title, fmt, cmap in [(ax[0], "pr", "PR-AUC trên tập kiểm định", ".3f", "Blues"),
                                     (ax[1], "brier", "Chỉ số Brier kiểm định (thấp hơn tốt hơn)", ".3f", "Reds"),
                                     (ax[2], "cost", "Chi phí/KH tại $t^*$ (5FN + FP)", ".3f", "Greens_r")]:
        h = piv.pivot(index="model", columns="strategy", values=col).reindex(index=MODEL_ORDER, columns=STRATEGIES)
        h.columns = [STRATEGY_SHORT[c] for c in h.columns]
        sns.heatmap(h, annot=True, fmt=fmt, cmap=cmap, cbar=False, ax=a, annot_kws={"size": 9})
        a.set_title(title)
        a.set_xlabel("")
        a.set_ylabel("")
        a.tick_params(axis="x", rotation=15)
    savefig(fig, "fig_imbalance.png")

    # summary placeholders
    by_st = piv.groupby("strategy")[["auc", "pr", "brier", "cost", "recall"]].mean()
    for st in STRATEGIES:
        k = st.upper()
        P[f"IMB_AUC_{k}"] = f"{by_st.loc[st, 'auc']:.3f}"
        P[f"IMB_BRIER_{k}"] = f"{by_st.loc[st, 'brier']:.4f}"
        P[f"IMB_COST_{k}"] = f"{by_st.loc[st, 'cost']:.3f}"
        P[f"IMB_PR_{k}"] = f"{by_st.loc[st, 'pr']:.3f}"
    best_row = select_final(piv, P)
    piv.to_csv(RESULTS / "imbalance_summary.csv", index=False)
    return res, piv, best_row["model"], best_row["strategy"]


def select_final(piv, P):
    """Choose the final (model, strategy) from VALIDATION results only.

    1. Calibration filter: keep configurations whose mean validation Brier score is within
       BRIER_TOLERANCE of the best one (the app reports the probability itself, so it must be usable
       as a probability).
    2. Among the remaining ones take the lowest mean validation cost per customer (5*FN + FP);
       ties are broken by the higher ROC-AUC.
    """
    best_brier = float(piv.brier.min())
    limit = BRIER_TOLERANCE * best_brier
    piv["eligible"] = piv.brier <= limit
    elig = piv[piv.eligible]
    chosen = elig.sort_values(["cost", "auc"], ascending=[True, False]).iloc[0]
    piv["selected"] = (piv.model == chosen["model"]) & (piv.strategy == chosen["strategy"])
    old = piv.sort_values(["auc", "cost"], ascending=[False, True]).iloc[0]   # previous criterion
    P["SEL_BRIER_BEST"] = f"{best_brier:.4f}"
    P["SEL_BRIER_LIMIT"] = f"{limit:.4f}"
    P["SEL_N_ELIGIBLE"] = str(int(piv.eligible.sum()))
    P["SEL_N_TOTAL"] = str(len(piv))
    P["SEL_MODEL"], P["SEL_STRATEGY"] = chosen["model"], STRATEGY_LABEL[chosen["strategy"]]
    P["SEL_AUC"], P["SEL_BRIER"] = f"{chosen.auc:.3f}", f"{chosen.brier:.4f}"
    P["SEL_MEANP"], P["SEL_COST"] = f"{chosen.mean_p:.3f}", f"{chosen.cost:.3f}"
    P["SEL_LOGLOSS"] = f"{chosen.logloss:.3f}"
    P["SEL_AUCTOP_MODEL"], P["SEL_AUCTOP_STRATEGY"] = old["model"], STRATEGY_LABEL[old["strategy"]]
    P["SEL_AUCTOP_AUC"], P["SEL_AUCTOP_BRIER"] = f"{old.auc:.3f}", f"{old.brier:.4f}"
    P["SEL_AUCTOP_MEANP"], P["SEL_AUCTOP_COST"] = f"{old.mean_p:.3f}", f"{old.cost:.3f}"
    P["SEL_AUCTOP_ELIGIBLE"] = "yes" if bool(old.eligible) else "no"
    return chosen


def stage_final(df, params, name, strategy, quick, P):
    data = split_data(df, MAIN_SEED)
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    pipe = make_pipeline(name, strategy, params[MAIN_SEED][name], list(X_tr.columns), MAIN_SEED, quick)
    fit_pipeline(pipe, name, strategy, X_tr, y_tr)
    p_va = pipe.predict_proba(X_va)[:, 1]
    t = best_threshold(y_va, p_va)
    p_te = pipe.predict_proba(X_te)[:, 1]          # the single use of the test set
    m_va, m_te = evaluate(y_va, p_va, t), evaluate(y_te, p_te, t)
    m_tr = evaluate(y_tr, pipe.predict_proba(X_tr)[:, 1], t)

    # same configuration, other seeds: each seed's test split touched once
    seeds = SEEDS[:2] if quick else SEEDS
    multi = Parallel(n_jobs=-1)(delayed(run_config)(name, strategy, params[s][name], split_data(df, s), s,
                                                    quick, None, True) for s in seeds)
    multi = pd.DataFrame(multi)
    multi.to_csv(RESULTS / "final_multiseed.csv", index=False)

    rows = []
    for k, lab, d in [("roc_auc", "ROC-AUC", 3), ("pr_auc", "PR-AUC", 3), ("ks", "Chỉ số KS", 3),
                      ("precision", "Precision (lớp nợ xấu)", 3), ("recall", "Recall (lớp nợ xấu)", 3),
                      ("f1", "F1 (lớp nợ xấu)", 3), ("log_loss", "Log loss", 3), ("brier", "Chỉ số Brier", 4),
                      ("cost_per_customer", "Chi phí mỗi khách hàng", 3)]:
        rows.append([lab, f"{m_tr[k]:.{d}f}", f"{m_va[k]:.{d}f}", f"{m_te[k]:.{d}f}", ms(multi[f"test_{k}"], d)])
    P["TAB_FINAL"] = table_spec(pd.DataFrame(rows), "lcccc",
                                ["Chỉ số đánh giá", "Huấn luyện (seed 42)", "Kiểm định (seed 42)", "Kiểm tra (seed 42)",
                                 "Kiểm tra (TB 5 lần chia)"])
    P["FINAL_MODEL"] = name
    P["FINAL_STRATEGY"] = STRATEGY_LABEL[strategy]
    P["THRESHOLD"] = f"{t:.2f}"
    for k in ["roc_auc", "pr_auc", "ks", "precision", "recall", "f1", "log_loss"]:
        P[f"TEST_{k.upper()}"] = f"{m_te[k]:.3f}"
        P[f"VAL_{k.upper()}"] = f"{m_va[k]:.3f}"
        P[f"MULTI_TEST_{k.upper()}"] = ms(multi[f"test_{k}"])
    P["TEST_BRIER"] = f"{m_te['brier']:.4f}"
    for k in ["tn", "fp", "fn", "tp"]:
        P[f"TEST_{k.upper()}"] = f"{m_te[k]:,}"
    P["TRAIN_ROC_AUC"] = f"{m_tr['roc_auc']:.3f}"
    n_pos = int(y_te.sum())
    cost_model = m_te["cost"]
    cost_approve_all = COST_FN * n_pos
    cost_reject_all = COST_FP * (len(y_te) - n_pos)
    P["TEST_COST"] = f"{cost_model:,.0f}"
    P["COST_APPROVE_ALL"] = f"{cost_approve_all:,.0f}"
    P["COST_REJECT_ALL"] = f"{cost_reject_all:,.0f}"
    P["COST_REDUCTION"] = f"{100 * (1 - cost_model / min(cost_approve_all, cost_reject_all)):.1f}"
    P["TEST_N_POS"] = f"{n_pos:,}"
    P["TEST_FLAG_RATE"] = f"{100 * (m_te['tp'] + m_te['fp']) / len(y_te):.1f}"
    P["THEORY_THRESHOLD"] = f"{COST_FP / (COST_FP + COST_FN):.3f}"

    # Risk bands: High above the validation cost-optimal threshold, Low below the validation median score
    low_cut = float(np.quantile(p_va, LOW_QUANTILE))
    if low_cut >= t:
        low_cut = t / 2
    band_rows = []
    bands = {}
    for split, yy, pp in [("val", y_va, p_va), ("test", y_te, p_te)]:
        lab = np.where(pp < low_cut, "Low", np.where(pp < t, "Medium", "High"))
        for b in ["Low", "Medium", "High"]:
            msk = lab == b
            bands[f"{split}_{b}"] = {"share": float(msk.mean()), "default_rate": float(yy[msk].mean()),
                                     "n": int(msk.sum())}
            P[f"BAND_{split.upper()}_{b.upper()}_SHARE"] = f"{100 * msk.mean():.1f}"
            P[f"BAND_{split.upper()}_{b.upper()}_DR"] = f"{100 * yy[msk].mean():.1f}"
    for b in ["Low", "Medium", "High"]:
        rng = {"Low": f"p < {low_cut:.3f}", "Medium": f"{low_cut:.3f} <= p < {t:.2f}",
               "High": f"p >= {t:.2f}"}[b]
        band_rows.append([RISK_LABEL[b], rng,
                          f"{100 * bands[f'val_{b}']['share']:.1f}", f"{100 * bands[f'val_{b}']['default_rate']:.1f}",
                          f"{100 * bands[f'test_{b}']['share']:.1f}", f"{100 * bands[f'test_{b}']['default_rate']:.1f}"])
    P["TAB_BANDS"] = table_spec(pd.DataFrame(band_rows), "llcccc",
                                ["Mức rủi ro", "Xác suất dự đoán", "Tỷ trọng kiểm định (%)", "Nợ xấu kiểm định (%)",
                                 "Tỷ trọng kiểm tra (%)", "Nợ xấu kiểm tra (%)"])
    P["LOW_CUT"] = f"{low_cut:.3f}"
    P["LOW_QUANTILE_PCT"] = f"{100 * LOW_QUANTILE:.0f}"

    # Calibration of the final model (calibration-in-the-large, ECE, slope and intercept)
    for split, yy, pp in [("VAL", y_va, p_va), ("TEST", y_te, p_te)]:
        cal = calibration_stats(yy, pp)
        P[f"CALF_{split}_MEANP"] = f"{cal['mean_p']:.3f}"
        P[f"CALF_{split}_OBS"] = f"{cal['obs']:.3f}"
        P[f"CALF_{split}_ECE"] = f"{cal['ece']:.4f}"
        P[f"CALF_{split}_SLOPE"] = f"{cal['slope']:.2f}"
        P[f"CALF_{split}_INTERCEPT"] = f"{cal['intercept']:+.2f}"
    P["BAYES_VS_T"] = f"{t:.2f}"
    extra = {"low_cut": low_cut, "bands": bands, "bayes_threshold": COST_FP / (COST_FP + COST_FN)}

    # Figures: ROC / PR on test, confusion, threshold-cost curve
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    fpr, tpr, _ = roc_curve(y_te, p_te)
    ax[0].plot(fpr, tpr, color="#C44E52", lw=2, label=f"Kiểm tra ROC-AUC = {m_te['roc_auc']:.3f}")
    fpr, tpr, _ = roc_curve(y_va, p_va)
    ax[0].plot(fpr, tpr, color="#4C72B0", lw=1.2, ls="--", label=f"Kiểm định ROC-AUC = {m_va['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax[0].set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax[0].set_ylabel("Tỷ lệ dương tính thật (TPR)")
    ax[0].legend(loc="lower right")
    ax[0].set_title("Đường cong ROC")
    pr, rc, _ = precision_recall_curve(y_te, p_te)
    ax[1].plot(rc, pr, color="#C44E52", lw=2, label=f"Kiểm tra PR-AUC = {m_te['pr_auc']:.3f}")
    pr, rc, _ = precision_recall_curve(y_va, p_va)
    ax[1].plot(rc, pr, color="#4C72B0", lw=1.2, ls="--", label=f"Kiểm định PR-AUC = {m_va['pr_auc']:.3f}")
    ax[1].axhline(y_te.mean(), color="grey", lw=0.8, ls=":", label=f"Tỷ lệ cơ sở = {y_te.mean():.3f}")
    ax[1].scatter([m_te["recall"]], [m_te["precision"]], color="black", zorder=5,
                  label=f"Điểm vận hành $t^*$ = {t:.2f}")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].legend(loc="upper right", fontsize=8)
    ax[1].set_title("Đường cong Precision–Recall")
    savefig(fig, "fig_roc_pr_test.png")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    cm = np.array([[m_te["tn"], m_te["fp"]], [m_te["fn"], m_te["tp"]]])
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax[0],
                xticklabels=["Dự đoán 0", "Dự đoán 1"], yticklabels=["Thực tế 0", "Thực tế 1"], annot_kws={"size": 13})
    ax[0].set_title(f"Ma trận nhầm lẫn tập kiểm tra tại $t^*$ = {t:.2f}")
    grid, costs = cost_curve(y_va, p_va)
    ax[1].plot(grid, costs / len(y_va), color="#4C72B0")
    ax[1].axvline(t, color="#C44E52", ls="--", label=f"$t^*$ = {t:.2f} (kiểm định)")
    ax[1].axvline(0.5, color="grey", ls=":", label="Ngưỡng mặc định 0,50")
    ax[1].set_xlabel("Ngưỡng quyết định")
    ax[1].set_ylabel("Chi phí mỗi khách hàng (5FN + FP)/n")
    ax[1].set_title("Chọn ngưỡng tối ưu chi phí trên tập kiểm định")
    ax[1].legend()
    savefig(fig, "fig_confusion_threshold.png")
    i50 = int(np.argmin(np.abs(grid - 0.5)))
    P["VAL_COST_T50"] = f"{costs[i50] / len(y_va):.3f}"
    P["VAL_COST_TSTAR"] = f"{costs.min() / len(y_va):.3f}"
    return pipe, t, m_va, m_te, multi, data, extra


def calibration_stats(y, p, n_bins=10):
    """Mean predicted vs observed rate, ECE (quantile bins), calibration slope and intercept."""
    fr, mp = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(z, y)
    return {"mean_p": float(np.mean(p)), "obs": float(np.mean(y)), "ece": float(ece),
            "slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def stage_ablation(df, params, name, strategy, quick, P):
    seeds = SEEDS[:2] if quick else SEEDS
    datas = {s: split_data(df, s) for s in seeds}
    all_cols = list(datas[seeds[0]][0].columns)
    settings = {"All features": all_cols}
    setting_vi = {
        "All features": "Đầy đủ đặc trưng",
        "Drop demographic": "Bỏ nhóm nhân khẩu học",
        "Drop bnpl_behaviour": "Bỏ nhóm hành vi BNPL",
        "Drop device_account": "Bỏ nhóm thiết bị & tài khoản",
        "Drop noise": "Bỏ nhóm biến nhiễu",
        "Drop late-payment pair": "Bỏ cặp biến trả trễ",
    }
    for grp, cols in g.FEATURE_GROUPS.items():
        settings[f"Drop {grp}"] = [c for c in all_cols if c not in cols]
    settings["Drop late-payment pair"] = [c for c in all_cols if c not in ("num_late_payments_6m", "avg_days_late")]
    tasks = [(k, s) for k in settings for s in seeds]
    out = Parallel(n_jobs=-1)(delayed(run_config)(name, strategy, params[s][name], datas[s], s, quick,
                                                  settings[k]) for k, s in tasks)
    res = pd.DataFrame(out)
    res["setting"] = [k for k, _ in tasks]
    res.to_csv(RESULTS / "ablation_results.csv", index=False)
    base = res[res.setting == "All features"].val_roc_auc.mean()
    base_pr = res[res.setting == "All features"].val_pr_auc.mean()
    rows, deltas = [], {}
    for k in settings:
        s = res[res.setting == k]
        d = s.val_roc_auc.mean() - base
        deltas[k] = d
        rows.append([setting_vi.get(k, k.replace("_", " ")), str(len(settings[k])),
                     ms(s.val_roc_auc), ms(s.val_pr_auc),
                     "--" if k == "All features" else f"{d:+.3f}",
                     "--" if k == "All features" else f"{s.val_pr_auc.mean() - base_pr:+.3f}"])
    P["TAB_ABLATION"] = table_spec(pd.DataFrame(rows), "lcccrr",
                                   ["Cấu hình đặc trưng", "Số đặc trưng", "Kiểm định ROC-AUC", "Kiểm định PR-AUC",
                                    "Chênh lệch ROC", "Chênh lệch PR"])
    for k, d in deltas.items():
        P["ABL_" + k.upper().replace(" ", "_").replace("-", "_")] = f"{d:+.3f}"
    worst = min((k for k in deltas if k != "All features"), key=lambda k: deltas[k])
    worst_grp = worst.replace("Drop ", "")
    P["ABL_MOST_IMPORTANT"] = GROUP_LABEL.get(worst_grp, worst_grp.replace("_", " "))
    P["ABL_MOST_IMPORTANT_DELTA"] = f"{deltas[worst]:+.3f}"

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ks = [k for k in settings if k != "All features"]
    vals = [deltas[k] for k in ks]
    sds = [res[res.setting == k].val_roc_auc.std() for k in ks]
    ax.barh([setting_vi.get(k, k.replace("_", " ")) for k in ks][::-1], vals[::-1], xerr=sds[::-1], capsize=3,
            color=["#C44E52" if v < -0.005 else "#8C8C8C" for v in vals[::-1]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"Thay đổi ROC-AUC kiểm định so với đủ đặc trưng ({base:.3f})")
    ax.set_title(f"Phân tích lược bỏ nhóm đặc trưng ({name}, {STRATEGY_SHORT[strategy]})")
    savefig(fig, "fig_ablation.png")
    return res


def stage_importance(final_pipe, data, params, quick, P):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    pi = permutation_importance(final_pipe, X_va, y_va, scoring="roc_auc", n_repeats=10,
                                random_state=MAIN_SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_va.columns, "mean": pi.importances_mean, "std": pi.importances_std}
                       ).sort_values("mean", ascending=False)
    imp.to_csv(RESULTS / "permutation_importance.csv", index=False)
    top = imp.feature.tolist()
    P["PI_TOP1"], P["PI_TOP2"], P["PI_TOP3"] = [tex_escape(x) for x in top[:3]]
    P["PI_TOP1_VAL"] = f"{imp['mean'].iloc[0]:.3f}"
    noise_pi = imp[imp.feature.isin(["noise_uniform", "noise_normal"])]["mean"]
    P["PI_NOISE_MAX"] = f"{noise_pi.abs().max():.4f}"
    P["PI_NOISE_RANKS"] = ", ".join(str(top.index(c) + 1) for c in ["noise_uniform", "noise_normal"])

    # Random Forest impurity importance
    rf = make_pipeline("Random Forest", "none", params[MAIN_SEED]["Random Forest"], list(X_tr.columns),
                       MAIN_SEED, quick).fit(X_tr, y_tr)
    names = [n.replace("num__", "").replace("cat__", "").replace("missingindicator_", "miss_")
             for n in rf.named_steps["prep"].get_feature_names_out()]
    rfi = pd.Series(rf.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    rfi.to_csv(RESULTS / "rf_importance.csv")
    P["RF_TOP1"], P["RF_TOP2"], P["RF_TOP3"] = [tex_escape(x) for x in rfi.index[:3]]

    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    sub = imp.iloc[::-1]
    ax[0].barh(sub.feature, sub["mean"], xerr=sub["std"], color="#4C72B0", capsize=2)
    ax[0].set_xlabel("Mức giảm ROC-AUC kiểm định khi hoán vị")
    ax[0].set_title(f"Độ quan trọng hoán vị ({P['FINAL_MODEL']})")
    r = rfi.iloc[:20][::-1]
    ax[1].barh(r.index, r.values, color="#8172B2")
    ax[1].set_xlabel("Mức giảm độ bất thuần trung bình")
    ax[1].set_title("Độ quan trọng Random Forest (top 20)")
    savefig(fig, "fig_feature_importance.png")

    # Logistic regression coefficients, L1 vs L2 at tuned C
    C = params[MAIN_SEED]["Logistic Regression"]["clf__C"]
    coefs = {}
    for lab, l1r in [("L1", 1.0), ("L2", 0.0)]:
        lr = make_pipeline("Logistic Regression", "none", {"clf__C": C, "clf__l1_ratio": l1r},
                           list(X_tr.columns), MAIN_SEED, quick).fit(X_tr, y_tr)
        nm = [n.replace("num__", "").replace("cat__", "").replace("missingindicator_", "miss_")
              for n in lr.named_steps["prep"].get_feature_names_out()]
        coefs[lab] = pd.Series(lr.named_steps["clf"].coef_.ravel(), index=nm)
    cdf = pd.DataFrame(coefs)
    cdf.to_csv(RESULTS / "lr_coefficients.csv")
    order = cdf["L2"].abs().sort_values(ascending=True).index
    fig, ax = plt.subplots(figsize=(9, 9))
    yy = np.arange(len(order))
    ax.barh(yy - 0.2, cdf.loc[order, "L2"], height=0.4, label="Điều chuẩn L2", color="#4C72B0")
    ax.barh(yy + 0.2, cdf.loc[order, "L1"], height=0.4, label="Điều chuẩn L1", color="#DD8452")
    ax.set_yticks(yy)
    ax.set_yticklabels(order, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Hệ số chuẩn hóa (log-odds theo 1 độ lệch chuẩn)")
    ax.set_title(f"Hệ số Logistic Regression (L1 so với L2), C = {C}")
    ax.legend()
    savefig(fig, "fig_lr_coefficients.png")
    top_pos = cdf["L2"].sort_values(ascending=False)
    P["LR_TOP_POS1"], P["LR_TOP_POS2"] = tex_escape(top_pos.index[0]), tex_escape(top_pos.index[1])
    P["LR_TOP_POS1_VAL"] = f"{top_pos.iloc[0]:+.2f}"
    P["LR_COEF_INCOME"] = f"{cdf.loc['monthly_income', 'L2']:+.2f}"
    P["LR_COEF_ACCAGE"] = f"{cdf.loc['account_age_months', 'L2']:+.2f}"
    P["LR_COEF_MISS_INCOME"] = f"{cdf.loc['miss_monthly_income', 'L2']:+.2f}" if "miss_monthly_income" in cdf.index else "n/a"
    P["LR_COEF_NOISE"] = f"{cdf.loc[['noise_uniform', 'noise_normal'], 'L2'].abs().max():.3f}"
    P["LR_L1_ZERO_AT_C"] = str(int((cdf["L1"].abs() < 1e-8).sum()))
    P["LR_N_COEF"] = str(len(cdf))

    # Regularisation path (L1 vs L2)
    Cs = np.logspace(-3, 1, 9)
    def path_point(C_, l1r):
        lr = make_pipeline("Logistic Regression", "none", {"clf__C": C_, "clf__l1_ratio": l1r},
                           list(X_tr.columns), MAIN_SEED, quick).fit(X_tr, y_tr)
        return (C_, l1r, roc_auc_score(y_va, lr.predict_proba(X_va)[:, 1]),
                roc_auc_score(y_tr, lr.predict_proba(X_tr)[:, 1]),
                int((np.abs(lr.named_steps["clf"].coef_) > 1e-8).sum()))
    pts = Parallel(n_jobs=-1)(delayed(path_point)(c, l) for c in Cs for l in (0.0, 1.0))
    path = pd.DataFrame(pts, columns=["C", "l1_ratio", "val_auc", "train_auc", "nonzero"])
    path.to_csv(RESULTS / "regularization_path.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for l1r, lab, c in [(1.0, "L1", "#DD8452"), (0.0, "L2", "#4C72B0")]:
        s = path[path.l1_ratio == l1r]
        ax[0].semilogx(s.C, s.val_auc, "o-", color=c, label=f"{lab} kiểm định")
        ax[0].semilogx(s.C, s.train_auc, "s--", color=c, alpha=0.5, label=f"{lab} huấn luyện")
        ax[1].semilogx(s.C, s.nonzero, "o-", color=c, label=f"Điều chuẩn {lab}")
    ax[0].set_xlabel("C (nghịch đảo cường độ điều chuẩn)")
    ax[0].set_ylabel("ROC-AUC")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Cường độ điều chuẩn và ROC-AUC")
    ax[1].set_xlabel("C")
    ax[1].set_ylabel("Số hệ số khác 0")
    ax[1].set_title("Độ thưa của điều chuẩn L1 so với L2")
    ax[1].legend()
    savefig(fig, "fig_regularization_path.png")
    l1 = path[path.l1_ratio == 1.0]
    P["L1_NONZERO_MIN_C"] = str(int(l1.nonzero.iloc[0]))
    P["L1_AUC_MIN_C"] = f"{l1.val_auc.iloc[0]:.3f}"
    P["L1_NONZERO_C01"] = str(int(l1[np.isclose(l1.C, 0.01)].nonzero.iloc[0]))
    P["L1_AUC_C01"] = f"{l1[np.isclose(l1.C, 0.01)].val_auc.iloc[0]:.3f}"
    P["LR_AUC_MAX_PATH"] = f"{path.val_auc.max():.3f}"


def stage_learning(df, data, params, name, strategy, quick, P):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    cols = list(X_tr.columns)
    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=MAIN_SEED)
    sizes = np.linspace(0.1, 1.0, 6)
    cands = [("Logistic Regression (đã tinh chỉnh)", "Logistic Regression", "none", params[MAIN_SEED]["Logistic Regression"]),
             ("Decision Tree (không cắt tỉa)", "Decision Tree", "none", {"clf__max_depth": None, "clf__min_samples_leaf": 1}),
             (f"{name} (mô hình cuối)", name, strategy, params[MAIN_SEED][name])]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
    lc_info = {}
    for ax, (lab, m, st, pr) in zip(axes, cands):
        pipe = make_pipeline(m, st if st != "class_weight" or m in CLASS_WEIGHT_MODELS else "none", pr, cols,
                             MAIN_SEED, quick)
        n, tr, va = learning_curve(pipe, X_tr, y_tr, train_sizes=sizes, cv=cv, scoring="roc_auc",
                                   n_jobs=-1, shuffle=True, random_state=MAIN_SEED)
        ax.plot(n, tr.mean(1), "o-", color="#C44E52", label="Huấn luyện")
        ax.fill_between(n, tr.mean(1) - tr.std(1), tr.mean(1) + tr.std(1), color="#C44E52", alpha=0.15)
        ax.plot(n, va.mean(1), "o-", color="#4C72B0", label="Kiểm chứng chéo (CV)")
        ax.fill_between(n, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color="#4C72B0", alpha=0.15)
        ax.set_title(lab)
        ax.set_xlabel("Số mẫu huấn luyện")
        ax.set_ylabel("ROC-AUC")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        lc_info[m if lab != f"{name} (mô hình cuối)" else "final"] = (tr.mean(1), va.mean(1), n)
    savefig(fig, "fig_learning_curves.png")
    tr, va, n = lc_info["final"]
    P["LC_FINAL_GAP_SMALL"] = f"{tr[0] - va[0]:.3f}"
    P["LC_FINAL_GAP_FULL"] = f"{tr[-1] - va[-1]:.3f}"
    P["LC_FINAL_VA_SMALL"] = f"{va[0]:.3f}"
    P["LC_FINAL_VA_FULL"] = f"{va[-1]:.3f}"
    P["LC_N_SMALL"] = f"{int(n[0]):,}"
    P["LC_N_FULL"] = f"{int(n[-1]):,}"
    tr, va, _ = lc_info["Decision Tree"]
    P["LC_DT_TRAIN"] = f"{tr[-1]:.3f}"
    P["LC_DT_VAL"] = f"{va[-1]:.3f}"
    tr, va, _ = lc_info["Logistic Regression"]
    P["LC_LR_TRAIN"] = f"{tr[-1]:.3f}"
    P["LC_LR_VAL"] = f"{va[-1]:.3f}"

    # validation curve for tree depth (bias-variance trade-off)
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30]
    pipe = make_pipeline("Decision Tree", "none", {"clf__min_samples_leaf": 1}, cols, MAIN_SEED, quick)
    tr, va = validation_curve(pipe, X_tr, y_tr, param_name="clf__max_depth", param_range=depths, cv=cv,
                              scoring="roc_auc", n_jobs=-1)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(depths, tr.mean(1), "o-", color="#C44E52", label="Huấn luyện")
    ax.plot(depths, va.mean(1), "o-", color="#4C72B0", label="Kiểm chứng chéo (CV)")
    ax.fill_between(depths, va.mean(1) - va.std(1), va.mean(1) + va.std(1), color="#4C72B0", alpha=0.15)
    best_d = depths[int(np.argmax(va.mean(1)))]
    ax.axvline(best_d, color="grey", ls="--", label=f"Độ sâu tối ưu = {best_d}")
    ax.set_xlabel("Độ sâu tối đa (max_depth)")
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Đường cong kiểm định Decision Tree (đánh đổi độ chệch – phương sai)")
    ax.legend()
    ax.grid(alpha=0.3)
    savefig(fig, "fig_validation_curve_dt.png")
    P["VC_BEST_DEPTH"] = str(best_d)
    P["VC_BEST_AUC"] = f"{va.mean(1).max():.3f}"
    P["VC_DEPTH1_AUC"] = f"{va.mean(1)[0]:.3f}"
    P["VC_DEPTH30_TRAIN"] = f"{tr.mean(1)[-1]:.3f}"
    P["VC_DEPTH30_AUC"] = f"{va.mean(1)[-1]:.3f}"


def stage_calibration(data, params, name, strategy, quick, P):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    cols = list(X_tr.columns)
    cands = [("Logistic Regression", "none"), ("Gaussian NB", "none"), ("Random Forest", "none"),
             ("Gradient Boosting", "none"), ("Gradient Boosting", "class_weight"),
             ("Gradient Boosting", "smote"), ("Gradient Boosting", "undersample")]
    if (name, strategy) not in cands:
        cands.append((name, strategy))
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].plot([0, 1], [0, 1], "k:", lw=1, label="Hiệu chỉnh lý tưởng")
    rows = []
    for m, st in cands:
        pipe = make_pipeline(m, st, params[MAIN_SEED][m], cols, MAIN_SEED, quick)
        fit_pipeline(pipe, m, st, X_tr, y_tr)
        p = pipe.predict_proba(X_va)[:, 1]
        fr, mp = calibration_curve(y_va, p, n_bins=10, strategy="quantile")
        b = brier_score_loss(y_va, p)
        lab_plot = f"{m} ({STRATEGY_SHORT[st]})"
        lab_tab = f"{m} ({STRATEGY_LABEL[st]})"
        ax[0].plot(mp, fr, "o-", ms=3, label=f"{lab_plot}: Brier {b:.4f}")
        rows.append([lab_tab, f"{b:.4f}", f"{p.mean():.3f}", f"{log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6)):.3f}"])
        if m == "Gradient Boosting":
            P[f"CAL_GB_{st.upper()}_BRIER"] = f"{b:.4f}"
            P[f"CAL_GB_{st.upper()}_MEANP"] = f"{p.mean():.3f}"
        if m == "Gaussian NB":
            P["CAL_GNB_BRIER"] = f"{b:.4f}"
        if m == "Logistic Regression":
            P["CAL_LR_BRIER"] = f"{b:.4f}"
        if m == "Random Forest":
            P["CAL_RF_BRIER"] = f"{b:.4f}"
        if (m, st) == (name, strategy):
            ax[1].hist(p[y_va == 0], bins=40, alpha=0.6, density=True, label="Không nợ xấu (0)", color="#4C72B0")
            ax[1].hist(p[y_va == 1], bins=40, alpha=0.6, density=True, label="Nợ xấu (1)", color="#C44E52")
            ax[1].set_title("Phân phối điểm xác suất – mô hình cuối (kiểm định)")
            ax[1].set_xlabel("Xác suất dự đoán")
            ax[1].set_ylabel("Mật độ")
            ax[1].legend()
    ax[0].set_xlabel("Xác suất dự đoán trung bình (10 nhóm phân vị)")
    ax[0].set_ylabel("Tỷ lệ nợ xấu thực tế")
    ax[0].set_title("Biểu đồ độ tin cậy xác suất (kiểm định, seed 42)")
    ax[0].legend(fontsize=7.2, loc="upper left")
    savefig(fig, "fig_calibration.png")
    P["VAL_BASE_RATE"] = f"{y_va.mean():.3f}"
    P["TAB_CALIB"] = table_spec(pd.DataFrame(rows), "lccc",
                                 ["Mô hình (chiến lược)", "Brier", "Xác suất dự đoán TB", "Log loss"])


def fit_calibrated_pipeline(name, strategy, params, cols, X_tr, y_tr, method, seed, quick=False):
    """Fit a pipeline optionally wrapped with CalibratedClassifierCV (sigmoid/isotonic) on train only."""
    pipe = make_pipeline(name, strategy, params, cols, seed, quick)
    if method is None:
        return fit_pipeline(pipe, name, strategy, X_tr, y_tr)
    est = BalancedSampleWeightEstimator(pipe) if (strategy == "class_weight" and name in SAMPLE_WEIGHT_MODELS) else pipe
    cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=seed)
    cal = CalibratedClassifierCV(est, method=method, cv=cv)
    cal.fit(X_tr, y_tr)
    return cal


def _posthoc_one(name, strategy, method, label, key, pr, data, seed, quick):
    X_tr, X_va, _, y_tr, y_va, _ = data
    cols = list(X_tr.columns)
    clf = fit_calibrated_pipeline(name, strategy, pr, cols, X_tr, y_tr, method, seed, quick)
    p_va = clf.predict_proba(X_va)[:, 1]
    t = best_threshold(y_va, p_va)
    ev = evaluate(y_va, p_va, t)
    return {"config": label, "key": key, "model": name, "strategy": strategy,
            "method": method or "none", "seed": seed,
            **{f"val_{k}": v for k, v in ev.items()}}


def stage_posthoc_calibration(df, params, quick, P):
    """Controlled comparison of post-hoc calibration (sigmoid, isotonic) on GB+class_weight & GB+SMOTE."""
    seeds = SEEDS[:2] if quick else SEEDS
    datas = {s: split_data(df, s) for s in seeds}
    configs = [
        ("Gradient Boosting", "none", None, "GB + Không xử lý (đối chuẩn)", "NONE"),
        ("Gradient Boosting", "class_weight", None, "GB + Trọng số lớp (chưa hiệu chỉnh)", "CW_RAW"),
        ("Gradient Boosting", "class_weight", "sigmoid", "GB + Trọng số lớp + Sigmoid", "CW_SIG"),
        ("Gradient Boosting", "class_weight", "isotonic", "GB + Trọng số lớp + Isotonic", "CW_ISO"),
        ("Gradient Boosting", "smote", None, "GB + SMOTE (chưa hiệu chỉnh)", "SM_RAW"),
        ("Gradient Boosting", "smote", "sigmoid", "GB + SMOTE + Sigmoid", "SM_SIG"),
        ("Gradient Boosting", "smote", "isotonic", "GB + SMOTE + Isotonic", "SM_ISO"),
    ]
    tasks = [(m, st, meth, lab, key, s) for m, st, meth, lab, key in configs for s in seeds]
    out = Parallel(n_jobs=-1, verbose=0)(
        delayed(_posthoc_one)(m, st, meth, lab, key, params[s][m], datas[s], s, quick)
        for m, st, meth, lab, key, s in tasks
    )
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "posthoc_calibration.csv", index=False)

    rows = []
    for _, _, _, lab, key, in configs:
        s = res[res.key == key]
        rows.append([
            lab,
            ms(s.val_roc_auc),
            ms(s.val_brier, 4),
            f"{s.val_mean_p.mean():.3f}",
            ms(s.val_log_loss),
            ms(s.val_cost_per_customer),
        ])
        P[f"PHC_{key}_AUC"] = f"{s.val_roc_auc.mean():.3f}"
        P[f"PHC_{key}_BRIER"] = f"{s.val_brier.mean():.4f}"
        P[f"PHC_{key}_MEANP"] = f"{s.val_mean_p.mean():.3f}"
        P[f"PHC_{key}_LOGLOSS"] = f"{s.val_log_loss.mean():.3f}"
        P[f"PHC_{key}_COST"] = f"{s.val_cost_per_customer.mean():.3f}"

    P["TAB_POSTHOC_CALIB"] = table_spec(
        pd.DataFrame(rows), "lccccc",
        ["Cấu hình mô hình", "Kiểm định ROC-AUC", "Brier", "Xác suất TB", "Log loss", "Chi phí/KH"]
    )
    return res


def _robust_one(name, strategy, params, seed, noise, rate, quick, n):
    d = g.generate(n=n, seed=seed, noise_scale=noise, target_default_rate=rate)
    data = split_data(d, seed)
    r = run_config(name, strategy, params, data, seed, quick, None, True)
    r.update({"noise_scale": noise, "target_rate": rate, "actual_rate": d[g.TARGET].mean()})
    return r


def stage_robustness(params, name, strategy, quick, P):
    seeds = SEEDS[:2] if quick else SEEDS
    n = 4000 if quick else g.N_ROWS
    settings = [("noise", ns, 0.10) for ns in [0.5, 1.0, 1.5, 2.0]] + \
               [("rate", 1.0, r) for r in [0.05, 0.10, 0.15, 0.20]]
    models = [(name, strategy), ("Logistic Regression", "none")]
    if name == "Logistic Regression":
        models = [(name, strategy), ("Gradient Boosting", "none")]
    tasks = [(kind, ns, r, m, st, s) for kind, ns, r in settings for m, st in models for s in seeds]
    out = Parallel(n_jobs=-1)(delayed(_robust_one)(m, st, params[MAIN_SEED][m], s, ns, r, quick, n)
                              for kind, ns, r, m, st, s in tasks)
    res = pd.DataFrame(out)
    res["kind"] = [t[0] for t in tasks]
    res.to_csv(RESULTS / "robustness_results.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, kind, xcol, xlabel in [(ax[0], "noise", "noise_scale", "Hệ số nhiễu (bội số ĐLC nhiễu logit)"),
                                  (ax[1], "rate", "target_rate", "Tỷ lệ nợ xấu mục tiêu")]:
        for (m, st), c in zip(models, ["#C44E52", "#4C72B0"]):
            s = res[(res.kind == kind) & (res.model == m) & (res.strategy == st)]
            agg = s.groupby(xcol).agg(auc=("test_roc_auc", "mean"), sd=("test_roc_auc", "std"),
                                      pr=("test_pr_auc", "mean"), prsd=("test_pr_auc", "std"))
            a.errorbar(agg.index, agg.auc, yerr=agg.sd, fmt="o-", color=c, capsize=3,
                       label=f"{m} ({STRATEGY_SHORT[st]}) ROC-AUC")
            a.errorbar(agg.index, agg.pr, yerr=agg.prsd, fmt="s--", color=c, capsize=3, alpha=0.7,
                       label=f"{m} ({STRATEGY_SHORT[st]}) PR-AUC")
        a.set_xlabel(xlabel)
        a.set_ylabel(f"Điểm trên tập kiểm tra ({len(seeds)} seed)")
        a.grid(alpha=0.3)
    ax[0].set_title("Độ bền vững trước nhiễu nhãn")
    ax[1].set_title("Độ bền vững trước mất cân bằng lớp")
    ax[1].legend(fontsize=7.5, loc="center right")
    savefig(fig, "fig_robustness.png")

    rows = []
    for kind, ns, r in settings:
        cells = []
        for m, st in models:
            s = res[(res.kind == kind) & (res.model == m) & (res.strategy == st) & (res.noise_scale == ns)
                    & (res.target_rate == r)]
            cells += [ms(s.test_roc_auc), ms(s.test_pr_auc)]
            if (m, st) == models[0]:
                rate_txt = f"{100 * s.actual_rate.mean():.1f}"
                key = f"ROB_{kind.upper()}_{str(ns if kind == 'noise' else r).replace('.', '')}"
                P[key + "_AUC"] = f"{s.test_roc_auc.mean():.3f}"
                P[key + "_PR"] = f"{s.test_pr_auc.mean():.3f}"
            else:
                key = f"ROB_{kind.upper()}_{str(ns if kind == 'noise' else r).replace('.', '')}"
                P[key + "_AUC_BASE"] = f"{s.test_roc_auc.mean():.3f}"
        rows.append([f"{ns:.1f}", f"{r:.2f}", rate_txt] + cells)
    hdr_final = "Mô hình cuối" if name != "Logistic Regression" else "LR"
    hdr_base = "LR" if name != "Logistic Regression" else "GB"
    P["TAB_ROBUST"] = table_spec(pd.DataFrame(rows), "ccccccc",
                                 ["Hệ số nhiễu", "Tỷ lệ mục tiêu", "Tỷ lệ thực tế (%)", f"{hdr_final} ROC-AUC",
                                  f"{hdr_final} PR-AUC", f"{hdr_base} ROC-AUC", f"{hdr_base} PR-AUC"])
    P["ROB_BASE_MODEL"] = models[1][0]
    return res


def save_model(pipe, t, name, strategy, params, m_va, m_te, multi, P, df, extra):
    joblib.dump(pipe, RESULTS / "best_model.joblib")
    meta = {
        "model": name, "strategy": strategy, "hyper_parameters": {k: str(v) for k, v in params.items()},
        "threshold": t, "bayes_threshold": extra["bayes_threshold"], "cost_fn": COST_FN, "cost_fp": COST_FP,
        "risk_bands": {
            "low_medium_cut": extra["low_cut"], "medium_high_cut": t,
            "rule": (f"High: p >= cost-optimal threshold chosen on validation ({t:.2f}); "
                     f"Low: p < the {int(LOW_QUANTILE * 100)}th percentile of validation scores "
                     f"({extra['low_cut']:.3f}); Medium otherwise"),
            "observed": extra["bands"]},
        "limit_policy": {"base": "min(1.5 x monthly_income, 50) million VND",
                         "multipliers": {"Low": 1.0, "Medium": 0.5, "High": 0.0},
                         "note": "illustrative heuristic, not an expected-profit optimisation"},
        "features": [c for c in df.columns if c not in (g.TARGET, "customer_id")],
        "categorical": g.CATEGORICAL, "occupations": g.OCCUPATIONS,
        "feature_medians": {c: float(df[c].median()) for c in g.NUMERIC},
        "validation_metrics": {k: float(v) for k, v in m_va.items()},
        "test_metrics": {k: float(v) for k, v in m_te.items()},
        "test_metrics_5seeds_mean": {k.replace("test_", ""): float(multi[k].mean()) for k in multi.columns
                                     if k.startswith("test_")},
        "seeds": SEEDS, "data": {"rows": len(df), "default_rate": float(df[g.TARGET].mean()),
                                 "simulated": True, "generator": "gen_data.py (seed 42)"},
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    json.dump(meta, open(RESULTS / "model_metadata.json", "w"), indent=2)
    P["RISK_LOW_MAX"] = f"{extra['low_cut']:.3f}"
    P["RISK_HIGH_MIN"] = f"{t:.2f}"


def main():
    global RESULTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small fast run for debugging (writes to results_quick/)")
    ap.add_argument("--results-dir", default=None, help="output directory (default: results, or results_quick with --quick)")
    args = ap.parse_args()
    RESULTS = Path(args.results_dir or ("results_quick" if args.quick else "results"))
    RESULTS.mkdir(exist_ok=True)
    configure_plot_style()
    t0 = time.time()
    if args.quick:
        df = g.generate(n=4000, seed=42)
    else:
        if not DATA_PATH.exists():
            df = g.generate()
            df.to_csv(DATA_PATH, index=False)
        df = pd.read_csv(DATA_PATH)
    P = {"SEEDS": ", ".join(map(str, SEEDS)), "N_SEEDS": str(len(SEEDS)), "COST_FN": "5", "COST_FP": "1"}

    print("== EDA", flush=True)
    stage_eda(df, P)
    print("== Main comparison (tuning + 7 models x seeds + DT Gini/Entropy)", flush=True)
    res, params, dt_crit = stage_main(df, args.quick, P)
    report_main(res, params, dt_crit, P)
    print("== Scaler comparison (StandardScaler vs RobustScaler)", flush=True)
    stage_scaler_comparison(df, params, args.quick, P)
    print("== Imbalance strategies", flush=True)
    _, _, name, strategy = stage_imbalance(df, params, args.quick, P)
    print(f"   selected: {name} + {strategy}", flush=True)
    print("== Post-hoc calibration (sigmoid & isotonic)", flush=True)
    stage_posthoc_calibration(df, params, args.quick, P)
    print("== Final test evaluation", flush=True)
    pipe, t, m_va, m_te, multi, data, extra = stage_final(df, params, name, strategy, args.quick, P)
    save_model(pipe, t, name, strategy, params[MAIN_SEED][name], m_va, m_te, multi, P, df, extra)
    print(f"   test ROC-AUC={m_te['roc_auc']:.4f} PR-AUC={m_te['pr_auc']:.4f} t*={t}", flush=True)
    print("== Ablation", flush=True)
    stage_ablation(df, params, name, strategy, args.quick, P)
    print("== Feature importance / coefficients", flush=True)
    stage_importance(pipe, data, params, args.quick, P)
    print("== Learning / validation curves", flush=True)
    stage_learning(df, data, params, name, strategy, args.quick, P)
    print("== Calibration", flush=True)
    stage_calibration(data, params, name, strategy, args.quick, P)
    print("== Robustness", flush=True)
    stage_robustness(params, name, strategy, args.quick, P)
    P["RUNTIME_MIN"] = f"{(time.time() - t0) / 60:.1f}"
    scalars = {k: v for k, v in P.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in P.items() if isinstance(v, dict)}
    json.dump(scalars, open(RESULTS / "placeholders.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(tables, open(RESULTS / "tables.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"Done in {P['RUNTIME_MIN']} min. {len(scalars)} values and {len(tables)} tables written to {RESULTS}/.",
          flush=True)


if __name__ == "__main__":
    main()
