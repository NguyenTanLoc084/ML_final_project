"""Pipeline thực nghiệm trên bộ dữ liệu THẬT: UCI Default of Credit Card Clients (Taiwan, 30.000 khách hàng).

Áp dụng đúng 100% quy trình chống rò rỉ dữ liệu như train.py (BNPL mô phỏng) để đối chứng công bằng:
- Chia 60/20/20 phân tầng, cố định tập kiểm tra 20% (TEST_SEED = 42) qua 5 seed.
- 7 mô hình (LR L1/L2, kNN, DT Gini/Entropy, Gaussian NB, AdaBoost, Gradient Boosting, Random Forest).
- Đối chứng StandardScaler vs RobustScaler, 4 chiến lược mất cân bằng, hậu hiệu chỉnh Sigmoid/Isotonic.
- Chọn mô hình trên tập kiểm định theo bộ lọc Brier (<= 1.10 * tốt nhất) + chi phí bất đối xứng 5*FN + 1*FP.

Cách chạy:
    python train_real_uci.py --quick   # Chạy nhanh (~1-2 phút) -> results_real_uci_quick/
    python train_real_uci.py           # Chạy đầy đủ 5 seed    -> results_real_uci/
"""
from __future__ import annotations

import argparse
import io
import json
import time
import urllib.request
import warnings
import zipfile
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
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             f1_score, log_loss, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline as SkPipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

warnings.filterwarnings("ignore")

UCI_PAGE_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
UCI_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
CSV_PATH = Path("uci_credit_card_default.csv")
TARGET = "default"
CAT_COLS = ["SEX", "EDUCATION", "MARRIAGE"]

SEEDS = [42, 7, 123, 2024, 31]
MAIN_SEED = 42
TEST_SEED = 42
BRIER_TOLERANCE = 1.10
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
CLASS_WEIGHT_MODELS = {"Logistic Regression", "Decision Tree", "Random Forest"}
SAMPLE_WEIGHT_MODELS = {"AdaBoost", "Gradient Boosting"}
MODEL_ORDER = ["Logistic Regression", "kNN", "Decision Tree", "Gaussian NB",
               "AdaBoost", "Gradient Boosting", "Random Forest"]
DPI = 300


def configure_plot_style():
    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False


class BalancedSampleWeightEstimator(ClassifierMixin, BaseEstimator):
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


def load_uci_dataset(quick: bool = False) -> pd.DataFrame:
    if not CSV_PATH.exists():
        print("Đang tải bộ dữ liệu thật UCI Default of Credit Card Clients (Taiwan)...", flush=True)
        try:
            req = urllib.request.Request(UCI_URL, headers={"User-Agent": "Mozilla/5.0"})
            raw = urllib.request.urlopen(req, timeout=45).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                xls_name = [n for n in zf.namelist() if n.endswith(".xls") or n.endswith(".xlsx")][0]
                with zf.open(xls_name) as f:
                    df = pd.read_excel(f, header=1)
        except Exception as exc:
            raise FileNotFoundError(
                f"Không tìm thấy '{CSV_PATH}' và không thể tải tự động từ UCI ({exc}).\n"
                f"Vui lòng tải thủ công bộ dữ liệu gốc tại: {UCI_PAGE_URL}\n"
                f"(file zip: {UCI_URL}), giải nén và chuyển sang '{CSV_PATH}' (không giả lập dữ liệu UCI)."
            ) from exc
        df = df.rename(columns={"default payment next month": TARGET})
        if "ID" in df.columns:
            df = df.drop(columns=["ID"])
        df.to_csv(CSV_PATH, index=False)
        print(f"Đã lưu {CSV_PATH} ({len(df):,} dòng, {df.shape[1]-1} đặc trưng).", flush=True)
    else:
        df = pd.read_csv(CSV_PATH)
    if quick and len(df) > 6000:
        df, _ = train_test_split(df, train_size=6000, stratify=df[TARGET], random_state=42)
        df = df.reset_index(drop=True)
    return df


def model_specs(quick: bool = False):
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
            "Random Forest": (lambda: RandomForestClassifier(n_jobs=1),
                              {"clf__n_estimators": [60], "clf__min_samples_leaf": [10]}),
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


def build_preprocessor(columns, scaler_type="standard"):
    cat = [c for c in CAT_COLS if c in columns]
    num = [c for c in columns if c not in cat]
    scaler = RobustScaler() if scaler_type == "robust" else StandardScaler()
    num_pipe = SkPipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", scaler)])
    transformers = [("num", num_pipe, num)]
    if cat:
        cat_pipe = SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                               ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        transformers.append(("cat", cat_pipe, cat))
    return ColumnTransformer(transformers)


def make_pipeline(name, strategy, params, columns, seed, quick=False, scaler_type="standard"):
    factory, _ = model_specs(quick)[name]
    steps = [("prep", build_preprocessor(columns, scaler_type=scaler_type))]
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
    X = df[[c for c in df.columns if c != TARGET]]
    y = df[TARGET].to_numpy()
    X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=TEST_SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def best_threshold(y, p):
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = np.array([COST_FN * np.sum((p < t) & (y == 1)) + COST_FP * np.sum((p >= t) & (y == 0)) for t in grid])
    return float(grid[int(np.argmin(costs))])


def evaluate(y, p, t):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "accuracy": float((tn + tp) / len(y)),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "f1": f1_score(y, pred), "ks": ks_2samp(p[y == 1], p[y == 0]).statistic,
        "log_loss": log_loss(y, pc), "brier": brier_score_loss(y, p), "mean_p": float(np.mean(p)),
        "threshold": t, "cost": COST_FN * fn + COST_FP * fp,
        "cost_per_customer": (COST_FN * fn + COST_FP * fp) / len(y),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def ms(series, d=3):
    return f"{series.mean():.{d}f} \u00b1 {series.std(ddof=1):.{d}f}"


def run_config(name, strategy, params, data, seed, quick, eval_test=False, scaler_type="standard"):
    X_tr, X_va, X_te, y_tr, y_va, y_te = data
    cols = list(X_tr.columns)
    pipe = make_pipeline(name, strategy, params, cols, seed, quick, scaler_type=scaler_type)
    fit_pipeline(pipe, name, strategy, X_tr, y_tr)
    p_va = pipe.predict_proba(X_va)[:, 1]
    t = best_threshold(y_va, p_va)
    out = {"model": name, "strategy": strategy, "seed": seed,
           **{f"val_{k}": v for k, v in evaluate(y_va, p_va, t).items()}}
    if eval_test:
        p_te = pipe.predict_proba(X_te)[:, 1]
        out.update({f"test_{k}": v for k, v in evaluate(y_te, p_te, t).items()})
    return out


def _posthoc_one(strategy, method, label, key, pr, data, seed, quick):
    X_tr, X_va, _, y_tr, y_va, _ = data
    cols = list(X_tr.columns)
    pipe = make_pipeline("Gradient Boosting", strategy, pr, cols, seed, quick)
    if method is None:
        clf = fit_pipeline(pipe, "Gradient Boosting", strategy, X_tr, y_tr)
    else:
        est = BalancedSampleWeightEstimator(pipe) if strategy == "class_weight" else pipe
        cv = StratifiedKFold(n_splits=3 if quick else 5, shuffle=True, random_state=seed)
        clf = CalibratedClassifierCV(est, method=method, cv=cv).fit(X_tr, y_tr)
    p_va = clf.predict_proba(X_va)[:, 1]
    t = best_threshold(y_va, p_va)
    return {"config": label, "key": key, "seed": seed,
            **{f"val_{k}": v for k, v in evaluate(y_va, p_va, t).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Chạy nhanh 6.000 dòng, 2 seed")
    ap.add_argument("--results-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.results_dir or ("results_real_uci_quick" if args.quick else "results_real_uci"))
    out_dir.mkdir(exist_ok=True)
    configure_plot_style()

    t0 = time.time()
    df = load_uci_dataset(quick=args.quick)
    seeds = SEEDS[:2] if args.quick else SEEDS
    datas = {s: split_data(df, s) for s in seeds}
    specs = model_specs(args.quick)
    print(f"=== UCI REAL DATA: {len(df):,} dòng, {df.shape[1]-1} đặc trưng, tỷ lệ nợ xấu = {100*df[TARGET].mean():.2f}% ===", flush=True)

    # 1. Tune & evaluate 7 models
    main_rows, params = [], {}
    for s in seeds:
        X_tr, X_va, _, y_tr, y_va, _ = datas[s]
        params[s] = {}
        cv = StratifiedKFold(n_splits=3 if args.quick else 5, shuffle=True, random_state=s)
        for m in specs:
            pipe = make_pipeline(m, "none", None, list(X_tr.columns), s, args.quick)
            gs = GridSearchCV(pipe, specs[m][1], cv=cv, scoring="roc_auc", n_jobs=-1, refit=True).fit(X_tr, y_tr)
            params[s][m] = gs.best_params_
            p_va = gs.best_estimator_.predict_proba(X_va)[:, 1]
            t = best_threshold(y_va, p_va)
            ev = evaluate(y_va, p_va, t)
            main_rows.append({"model": m, "seed": s, "cv_roc_auc": gs.best_score_, **{f"val_{k}": v for k, v in ev.items()}})
            print(f"[UCI main] seed={s} {m:20s} cv={gs.best_score_:.4f} val_auc={ev['roc_auc']:.4f} {gs.best_params_}", flush=True)
    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(out_dir / "main_results.csv", index=False)

    # Plot model comparison
    agg = main_df.groupby("model")
    order = agg["val_roc_auc"].mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for a, met, lab in [(ax[0], "val_roc_auc", "ROC-AUC"), (ax[1], "val_pr_auc", "PR-AUC")]:
        m_ = agg[met].mean().reindex(order)
        s_ = agg[met].std().reindex(order)
        cols_c = ["#C44E52" if n == order[0] else "#4C72B0" for n in order]
        a.barh(order[::-1], m_.values[::-1], xerr=s_.values[::-1], color=cols_c[::-1], capsize=3)
        a.set_xlim(max(0.0, m_.min() - 0.08), min(1.0, m_.max() + 0.05))
        for i, (v, sd) in enumerate(zip(m_.values[::-1], s_.values[::-1])):
            a.text(v + sd + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
        a.set_xlabel(f"{lab} kiểm định (TB \u00b1 ĐLC, {len(seeds)} seed)")
    ax[0].set_title("UCI Dữ liệu thật – Chất lượng xếp hạng (ROC-AUC)")
    ax[1].set_title("UCI Dữ liệu thật – Chất lượng Precision–Recall")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_real_model_comparison.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # 2. Scaler comparison (Standard vs Robust on LR & kNN)
    sc_tasks = [(m, sc, s) for s in seeds for m in ("Logistic Regression", "kNN") for sc in ("standard", "robust")]
    sc_out = Parallel(n_jobs=-1)(delayed(run_config)(m, "none", params[s][m], datas[s], s, args.quick, False, sc)
                                 for m, sc, s in sc_tasks)
    sc_df = pd.DataFrame(sc_out)
    sc_df["scaler"] = [t[1] for t in sc_tasks]
    sc_df.to_csv(out_dir / "scaler_comparison.csv", index=False)

    # 3. Imbalance strategies & selection
    imb_tasks = [(m, st, s) for s in seeds for m in MODEL_ORDER for st in STRATEGIES if strategy_supported(m, st)]
    imb_df = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(run_config)(m, st, params[s][m], datas[s], s, args.quick) for m, st, s in imb_tasks
    ))
    imb_df.to_csv(out_dir / "imbalance_results.csv", index=False)
    piv = imb_df.groupby(["model", "strategy"]).agg(
        auc=("val_roc_auc", "mean"), pr=("val_pr_auc", "mean"),
        brier=("val_brier", "mean"), mean_p=("val_mean_p", "mean"),
        cost=("val_cost_per_customer", "mean"),
    ).reset_index()
    best_brier = float(piv.brier.min())
    elig = piv[piv.brier <= BRIER_TOLERANCE * best_brier]
    chosen = elig.sort_values(["cost", "auc"], ascending=[True, False]).iloc[0]
    best_model, best_strat = str(chosen["model"]), str(chosen["strategy"])
    print(f"=== Mô hình chọn trên UCI (kiểm định): {best_model} + {STRATEGY_LABEL[best_strat]} ===", flush=True)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, col, title, cmap in [(ax[0], "pr", "PR-AUC kiểm định (UCI)", "Blues"),
                                (ax[1], "brier", "Chỉ số Brier kiểm định (thấp hơn tốt hơn)", "Reds"),
                                (ax[2], "cost", "Chi phí/KH tại $t^*$ (5FN + FP)", "Greens_r")]:
        h = piv.pivot(index="model", columns="strategy", values=col).reindex(index=MODEL_ORDER, columns=STRATEGIES)
        h.columns = [STRATEGY_SHORT[c] for c in h.columns]
        sns.heatmap(h, annot=True, fmt=".3f", cmap=cmap, cbar=False, ax=a, annot_kws={"size": 9})
        a.set_title(title)
        a.set_xlabel("")
        a.set_ylabel("")
        a.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_real_imbalance.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # 4. Post-hoc calibration
    phc_cfgs = [
        ("none", None, "GB + Không xử lý (đối chuẩn)", "NONE"),
        ("class_weight", None, "GB + Trọng số lớp (chưa hiệu chỉnh)", "CW_RAW"),
        ("class_weight", "sigmoid", "GB + Trọng số lớp + Sigmoid", "CW_SIG"),
        ("class_weight", "isotonic", "GB + Trọng số lớp + Isotonic", "CW_ISO"),
        ("smote", None, "GB + SMOTE (chưa hiệu chỉnh)", "SM_RAW"),
        ("smote", "sigmoid", "GB + SMOTE + Sigmoid", "SM_SIG"),
        ("smote", "isotonic", "GB + SMOTE + Isotonic", "SM_ISO"),
    ]
    phc_df = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(_posthoc_one)(st, meth, lab, key, params[s]["Gradient Boosting"], datas[s], s, args.quick)
        for st, meth, lab, key in phc_cfgs for s in seeds
    ))
    phc_df.to_csv(out_dir / "posthoc_calibration.csv", index=False)

    # 5. Final evaluation on held-out test set
    X_tr, X_va, X_te, y_tr, y_va, y_te = datas[MAIN_SEED]
    pipe = make_pipeline(best_model, best_strat, params[MAIN_SEED][best_model], list(X_tr.columns), MAIN_SEED, args.quick)
    fit_pipeline(pipe, best_model, best_strat, X_tr, y_tr)
    p_va = pipe.predict_proba(X_va)[:, 1]
    t_star = best_threshold(y_va, p_va)
    p_te = pipe.predict_proba(X_te)[:, 1]
    m_va, m_te = evaluate(y_va, p_va, t_star), evaluate(y_te, p_te, t_star)
    multi = pd.DataFrame(Parallel(n_jobs=-1)(
        delayed(run_config)(best_model, best_strat, params[s][best_model], datas[s], s, args.quick, True) for s in seeds
    ))
    multi.to_csv(out_dir / "final_multiseed.csv", index=False)
    joblib.dump(pipe, out_dir / "best_model.joblib")

    cost_approve_all = COST_FN * int(y_te.sum())
    cost_reject_all = COST_FP * int((y_te == 0).sum())
    cost_red = 100 * (1 - m_te["cost"] / min(cost_approve_all, cost_reject_all))

    # Plot ROC/PR on test
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    fpr, tpr, _ = roc_curve(y_te, p_te)
    ax[0].plot(fpr, tpr, color="#C44E52", lw=2, label=f"Kiểm tra ROC-AUC = {m_te['roc_auc']:.3f}")
    fpr_v, tpr_v, _ = roc_curve(y_va, p_va)
    ax[0].plot(fpr_v, tpr_v, color="#4C72B0", lw=1.2, ls="--", label=f"Kiểm định ROC-AUC = {m_va['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":")
    ax[0].set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax[0].set_ylabel("Tỷ lệ dương tính thật (TPR)")
    ax[0].set_title("UCI Dữ liệu thật – Đường cong ROC")
    ax[0].legend(loc="lower right")
    pr, rc, _ = precision_recall_curve(y_te, p_te)
    ax[1].plot(rc, pr, color="#C44E52", lw=2, label=f"Kiểm tra PR-AUC = {m_te['pr_auc']:.3f}")
    ax[1].axhline(y_te.mean(), color="grey", lw=0.8, ls=":", label=f"Tỷ lệ cơ sở = {y_te.mean():.3f}")
    ax[1].scatter([m_te["recall"]], [m_te["precision"]], color="black", zorder=5, label=f"t* = {t_star:.2f}")
    ax[1].set_xlabel("Recall")
    ax[1].set_ylabel("Precision")
    ax[1].set_title("UCI Dữ liệu thật – Đường cong Precision–Recall")
    ax[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_real_roc_pr_test.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "dataset": "UCI Default of Credit Card Clients (Taiwan, Yeh & Lien 2009)",
        "rows": len(df), "features": df.shape[1] - 1, "default_rate": float(df[TARGET].mean()),
        "selected_model": best_model, "selected_strategy": STRATEGY_LABEL[best_strat],
        "threshold": t_star, "cost_reduction_pct": round(cost_red, 1),
        "test_metrics": m_te, "test_roc_auc_multi": ms(multi["test_roc_auc"]),
        "runtime_min": round((time.time() - t0) / 60, 2),
    }
    (out_dir / "summary_real_uci.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== KẾT QUẢ CUỐI CÙNG TRÊN TẬP DỮ LIỆU THẬT UCI (TEST SET) ===")
    print(f"Mô hình chọn       : {best_model} ({STRATEGY_LABEL[best_strat]})")
    print(f"Ngưỡng tối ưu t*   : {t_star:.2f}")
    print(f"Test ROC-AUC       : {m_te['roc_auc']:.3f} (TB {len(seeds)} seed: {ms(multi['test_roc_auc'])})")
    print(f"Test PR-AUC        : {m_te['pr_auc']:.3f} (tỷ lệ nền: {y_te.mean():.3f})")
    print(f"Test KS            : {m_te['ks']:.3f}")
    print(f"Test Brier         : {m_te['brier']:.4f} (xác suất TB: {m_te['mean_p']:.3f} vs thực tế: {y_te.mean():.3f})")
    print(f"Test Accuracy      : {100*m_te['accuracy']:.2f}% | Precision: {m_te['precision']:.3f} | Recall: {m_te['recall']:.3f} | F1: {m_te['f1']:.3f}")
    print(f"Giảm chi phí 5:1   : {cost_red:.1f}% so với chính sách cơ sở tốt nhất")
    print(f"Hoàn tất trong {summary['runtime_min']} phút -> lưu tại {out_dir}/")


if __name__ == "__main__":
    main()
