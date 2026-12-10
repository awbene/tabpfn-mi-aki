"""
Shared models, metrics and tests for the TabPFN / AKI-after-MI analysis.

Primary models (no class weighting, no resampling):
  LR        Cohort B and simulation: penalised (ridge) logistic regression with the penalty chosen by 5-fold
            cross-validation (log loss, 20 values) and complexity scaled to the number of events: log-transformed
            creatinine, BUN and BUN/creatinine ratio as linear terms; cubic B-splines (4 knots) for every continuous
            predictor only when the training data contain >=10 events per spline-model parameter (55 parameters,
            i.e. >=550 events). Cohort A: ridge logistic regression with median imputation + missing indicators,
            penalty chosen by inner 5-fold cross-validation.
  RF        Cohort B and simulation: tuned (randomised search, 10 settings, 3-fold CV). Cohort A: fixed settings.
  XGBoost   Cohort B and simulation: tuned (randomised search, 20 settings, 3-fold CV). Cohort A: fixed settings
            (native handling of missing values).
  TabPFN    TabPFN-2.5 (tabpfn 6.2, default classifier checkpoint tabpfn-v2.5-classifier-v2.5_default.ckpt),
            default settings, no tuning; missing values handled natively.
Sensitivity models:
  LR_fixed         the original specification: cubic splines for all continuous predictors with a fixed L2 penalty
                   (C=1), irrespective of the number of events
  RF_default       fixed settings: 500 trees, max_features sqrt, min_samples_leaf 10 (Cohort A: tuned instead)
  XGBoost_default  fixed settings: 300 trees, depth 3, learning rate 0.05, subsample and column sample 0.8
                   (Cohort A: tuned instead)
  TabPFN_synthetic the TabPFN-2.5 checkpoint trained on synthetic data only (tabpfn-v2.5-classifier-v2.5_default-2.ckpt;
                   the default checkpoint was additionally fine-tuned on real-world datasets)
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler
from statsmodels.stats.proportion import proportion_confint
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
N_JOBS = int(os.environ.get("N_JOBS", "-1"))
N_BOOT = 2000
FEATURES = ["age", "sex", "baseline_creatinine", "admit_creatinine", "bun", "bun_creat_ratio", "sodium",
            "potassium", "chloride", "bicarbonate"]
LOG_VARS = ["baseline_creatinine", "admit_creatinine", "bun", "bun_creat_ratio"]
MODELS = ["LR", "RF", "XGBoost", "TabPFN"]
EXTRA_MODELS = ["LR_fixed", "RF_default", "XGBoost_default", "TabPFN_synthetic"]
ALL_MODELS = MODELS + EXTRA_MODELS
COMPARATORS = ["LR", "RF", "XGBoost", "LR_fixed", "RF_default", "XGBoost_default"]
MODEL_LABEL = {"LR": "Logistic regression", "RF": "Random forest", "XGBoost": "XGBoost", "TabPFN": "TabPFN",
               "LR_fixed": "Spline LR, fixed penalty", "RF_default": "Random forest, default settings",
               "XGBoost_default": "XGBoost, default settings", "TabPFN_synthetic": "TabPFN, synthetic-only checkpoint",
               "LR_true": "Correctly specified LR", "RF_tuned": "Random forest, tuned",
               "XGBoost_tuned": "XGBoost, tuned"}
# Okabe-Ito palette
COLORS = {"TabPFN": "#D55E00", "LR": "#0072B2", "XGBoost": "#CC79A7", "RF": "#555555", "LR_fixed": "#56B4E9",
          "RF_default": "#999999", "XGBoost_default": "#E69F00", "TabPFN_synthetic": "#F0E442", "LR_true": "#009E73"}
MARKERS = {"TabPFN": "o", "LR": "s", "XGBoost": "^", "RF": "D", "LR_fixed": "s", "RF_default": "D",
           "XGBoost_default": "^", "TabPFN_synthetic": "o", "LR_true": "P"}
EPP_SPLINE, N_SPLINE_PARAMS = 10, 55
CS = np.logspace(-4, 2, 20)
TABPFN_SYNTHETIC_CKPT = os.environ.get("TABPFN_SYNTHETIC_CKPT", str(Path.home() / ".cache" / "tabpfn" /
                                                                       "tabpfn-v2.5-classifier-v2.5_default-2.ckpt"))
TABPFN_MAX_TRAIN = int(os.environ.get("TABPFN_MAX_TRAIN", "20000"))
DATASETS = ["MIMIC-III", "MIMIC-IV", "eICU-CRD", "NWICU"]


# --- models ------------------------------------------------------------------------------------------------------
def _log_labs(X):
    X = pd.DataFrame(X, columns=FEATURES).copy()
    X[LOG_VARS] = np.log(X[LOG_VARS])
    return X


def spline_lr():
    """Original specification (now LR_fixed): splines for all continuous predictors, fixed L2 penalty (C=1)."""
    cont = [c for c in FEATURES if c != "sex"]
    return make_pipeline(FunctionTransformer(_log_labs),
                         ColumnTransformer([("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile"), cont)],
                                           remainder="passthrough"),
                         StandardScaler(), LogisticRegression(max_iter=5000))


def _cv_folds(y, k=5, seed=42):
    return StratifiedKFold(int(max(2, min(k, np.bincount(np.asarray(y, int)).min()))), shuffle=True, random_state=seed)


def penalised_lr(X, y, seed=42):
    """Primary LR: ridge penalty chosen by 5-fold CV (log loss); splines only with >=10 events per spline parameter."""
    events = int(np.bincount(np.asarray(y, int)).min())
    use_spline = events >= EPP_SPLINE * N_SPLINE_PARAMS
    cont = [c for c in FEATURES if c != "sex"]
    steps = [FunctionTransformer(_log_labs)]
    if use_spline:
        steps.append(ColumnTransformer([("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile"), cont)],
                                       remainder="passthrough"))
    steps += [StandardScaler(), LogisticRegressionCV(Cs=CS, cv=_cv_folds(y, 5, seed), scoring="neg_log_loss",
                                                     max_iter=5000, n_jobs=1)]
    m = make_pipeline(*steps).fit(X, y)
    return m, {"spline": use_spline, "C": float(m[-1].C_[0])}


def rf_default(seed=42):
    return RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=10, n_jobs=N_JOBS,
                                  random_state=seed)


def xgb_default(seed=42):
    return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         eval_metric="logloss", n_jobs=N_JOBS, random_state=seed, verbosity=0)


GRIDS = {"XGBoost": (lambda s: XGBClassifier(eval_metric="logloss", n_jobs=1, random_state=s, verbosity=0),
                     {"n_estimators": [200, 400, 800], "max_depth": [2, 3, 4, 6], "learning_rate": [0.02, 0.05, 0.1],
                      "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
                      "min_child_weight": [1, 5, 20]}, 20),
         "RF": (lambda s: RandomForestClassifier(n_jobs=1, random_state=s),
                {"n_estimators": [300, 500], "max_depth": [6, 8, 12, 16, None],
                 "min_samples_leaf": [1, 5, 20, 50], "max_features": ["sqrt", 0.5]}, 10)}


def tuned(name, X, y, seed=42):
    """Randomised search with 3-fold CV (AUC) on the training data; returns (refitted estimator, best params, CV AUC)."""
    make, grid, n_iter = GRIDS[name]
    n_splits = int(min(3, np.bincount(y).min()))
    rs = RandomizedSearchCV(make(seed), grid, n_iter=n_iter, scoring="roc_auc", random_state=seed, n_jobs=N_JOBS,
                            cv=StratifiedKFold(max(n_splits, 2), shuffle=True, random_state=seed), refit=True,
                            error_score=0.5)
    rs.fit(X, y)
    return rs.best_estimator_, rs.best_params_, float(rs.best_score_)


_TabPFN = None


def tabpfn(seed=42, synthetic=False):
    """TabPFN-2.5 default classifier (all training sets here are within its validated 50,000-row range)."""
    global _TabPFN
    if _TabPFN is None:
        from tabpfn import TabPFNClassifier
        _TabPFN = TabPFNClassifier
    kw = {"model_path": TABPFN_SYNTHETIC_CKPT} if synthetic else {}
    return _TabPFN(device="cuda", random_state=seed, **kw)


def predict_chunked(m, X, chunk=4000):
    X = np.asarray(X, float)
    return np.concatenate([m.predict_proba(X[i:i + chunk])[:, 1] for i in range(0, len(X), chunk)])


def fit_b(name, Xtr, ytr, seed=42):
    """Fit one Cohort B / simulation model; returns (fitted model, info dict)."""
    Xtr = np.asarray(Xtr, float); ytr = np.asarray(ytr, int)
    if name == "LR":
        return penalised_lr(Xtr, ytr, seed)
    if name == "LR_fixed":
        return spline_lr().fit(Xtr, ytr), {}
    if name in GRIDS:
        m, bp, cv = tuned(name, Xtr, ytr, seed)
        return m, {"params": bp, "cv_auc": cv}
    if name == "RF_default":
        return rf_default(seed).fit(Xtr, ytr), {}
    if name == "XGBoost_default":
        return xgb_default(seed).fit(Xtr, ytr), {}
    if name in ("TabPFN", "TabPFN_synthetic"):
        if len(Xtr) > TABPFN_MAX_TRAIN:
            idx = np.random.default_rng(seed).choice(len(Xtr), TABPFN_MAX_TRAIN, replace=False)
            Xtr, ytr = Xtr[idx], ytr[idx]
        return tabpfn(seed, synthetic=name == "TabPFN_synthetic").fit(Xtr, ytr), {}
    raise ValueError(name)


def models_a(seed=42, y=None):
    """Cohort A (small sample). LR: ridge, penalty by inner 5-fold CV; RF/XGBoost: fixed settings (primary) and tuned
    by randomised search with inner 3-fold CV (sensitivity); LR_fixed: the original unpenalised-tuning LR (C=1)."""
    imp = lambda: SimpleImputer(strategy="median", add_indicator=True)
    rs = lambda name, est: RandomizedSearchCV(est, GRIDS[name][1], n_iter=GRIDS[name][2], scoring="roc_auc",
                                              random_state=seed, n_jobs=N_JOBS, error_score=0.5,
                                              cv=StratifiedKFold(3, shuffle=True, random_state=seed))
    return {"LR": make_pipeline(imp(), StandardScaler(),
                                LogisticRegressionCV(Cs=CS, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                                                     scoring="neg_log_loss", max_iter=5000)),
            "LR_fixed": make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=5000)),
            "RF_tuned": make_pipeline(imp(), rs("RF", RandomForestClassifier(n_jobs=1, random_state=seed))),
            "XGBoost_tuned": rs("XGBoost", XGBClassifier(eval_metric="logloss", n_jobs=1, random_state=seed,
                                                         verbosity=0)),
            "TabPFN_synthetic": tabpfn(seed, synthetic=True),
            "RF": make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=N_JOBS,
                                                       random_state=seed)),
            "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric="logloss",
                                     n_jobs=N_JOBS, random_state=seed, verbosity=0),
            "TabPFN": tabpfn(seed)}


# --- metrics -----------------------------------------------------------------------------------------------------
def wilson(k, n):
    return (np.nan, np.nan) if n == 0 else proportion_confint(k, n, alpha=0.05, method="wilson")


def confusion_at(y, p, t):
    pred = np.asarray(p) >= t; y = np.asarray(y) == 1
    return int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & ~y).sum()), int((~pred & y).sum())


def classification(tp, fp, tn, fn):
    pos, n = tp + fn, tp + fp + tn + fn
    s_lo, s_hi = wilson(tp, pos); p_lo, p_hi = wilson(tp, tp + fp)
    return dict(tp=tp, fp=fp, tn=tn, fn=fn, sensitivity=tp / pos if pos else np.nan, sens_lo=s_lo, sens_hi=s_hi,
                specificity=tn / (tn + fp) if tn + fp else np.nan, ppv=tp / (tp + fp) if tp + fp else np.nan,
                ppv_lo=p_lo, ppv_hi=p_hi, npv=tn / (tn + fn) if tn + fn else np.nan,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan, pred_pos_rate=(tp + fp) / n)


def bootstrap_auc(y, p, n_boot=N_BOOT, seed=42):
    y = np.asarray(y); p = np.asarray(p); rng = np.random.default_rng(seed); a = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            a.append(roc_auc_score(y[i], p[i]))
    return roc_auc_score(y, p), np.percentile(a, 2.5), np.percentile(a, 97.5)


def delong(y, p1, p2):
    """DeLong test for two correlated AUCs on the same patients (midrank version). Returns (difference, P)."""
    y = np.asarray(y); pos, neg = y == 1, y == 0

    def comps(p):
        x, z = p[pos], p[neg]
        allr = stats.rankdata(np.r_[x, z]); rx = stats.rankdata(x); rz = stats.rankdata(z)
        v10 = (allr[:len(x)] - rx) / len(z); v01 = 1 - (allr[len(x):] - rz) / len(x)
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(np.asarray(p1, float)); a2, v10b, v01b = comps(np.asarray(p2, float))
    s10 = np.cov(np.vstack([v10a, v10b])); s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / pos.sum() + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / neg.sum()
    return a1 - a2, float(2 * stats.norm.sf(abs((a1 - a2) / np.sqrt(var)))) if var > 0 else 1.0


def delong_ci(y, p, alpha=0.05):
    """AUC with DeLong standard error and normal-approximation CI."""
    y = np.asarray(y); p = np.asarray(p, float); x, z = p[y == 1], p[y == 0]
    allr = stats.rankdata(np.r_[x, z]); rx = stats.rankdata(x); rz = stats.rankdata(z)
    v10 = (allr[:len(x)] - rx) / len(z); v01 = 1 - (allr[len(x):] - rz) / len(x)
    auc = v10.mean(); se = np.sqrt(v10.var(ddof=1) / len(x) + v01.var(ddof=1) / len(z))
    q = stats.norm.ppf(1 - alpha / 2)
    return auc, auc - q * se, auc + q * se


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cal_stats(y, p):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1) and slope, Brier score, AUC, PR-AUC."""
    y = np.asarray(y); lp = _logit(p)
    try:
        slope = float(sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1])
        inter = float(sm.GLM(y, np.ones((len(lp), 1)), offset=lp, family=sm.families.Binomial()).fit().params[0])
    except Exception:
        slope = inter = np.nan
    return {"auc": roc_auc_score(y, p), "prauc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "cal_intercept": inter, "cal_slope": slope, "mean_pred": float(np.mean(p)), "event_rate": float(np.mean(y))}


def youden_t(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def net_benefit(y, p, pt):
    y = np.asarray(y); pred = np.asarray(p) >= pt
    return ((pred & (y == 1)).sum() - (pred & (y == 0)).sum() * pt / (1 - pt)) / len(y)


def suissa_shuster(ct, gamma=0.001, grid=2000):
    """Exact unconditional test for a 2x2 table (columns = groups) with Pearson's statistic and the Berger-Boos
    correction (Lydersen et al., Stat Med 2009;28:1159-75); copied from local_llm_aki/analysis.py."""
    ct = np.asarray(ct); n1, n2 = ct[:, 0].sum(), ct[:, 1].sum(); x1o, x2o = ct[1, 0], ct[1, 1]
    x1, x2 = np.meshgrid(np.arange(n1 + 1), np.arange(n2 + 1), indexing="ij")
    pp = (x1 + x2) / (n1 + n2); ok = (pp > 0) & (pp < 1)
    t = np.where(ok, (x1 / n1 - x2 / n2) ** 2 / np.where(ok, pp * (1 - pp), 1) / (1 / n1 + 1 / n2), 0)
    po = (x1o + x2o) / (n1 + n2)
    if po in (0, 1):
        return 1.0
    t_obs = (x1o / n1 - x2o / n2) ** 2 / (po * (1 - po) * (1 / n1 + 1 / n2))
    reject = t >= t_obs * (1 - 1e-12)
    k, n = x1o + x2o, n1 + n2
    lo = stats.beta.ppf(gamma / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - gamma / 2, k + 1, n - k) if k < n else 1.0
    p_max = max((stats.binom.pmf(np.arange(n1 + 1), n1, pi)[:, None]
                 * stats.binom.pmf(np.arange(n2 + 1), n2, pi)[None, :])[reject].sum()
                for pi in np.linspace(lo, hi, grid))
    return min(1.0, p_max + gamma)


def fmt_p(p):
    return "—" if pd.isna(p) else "<0.001" if p < 0.001 else f"{p:.3f}"
