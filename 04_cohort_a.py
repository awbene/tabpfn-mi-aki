"""
Cohort A: single-centre MI cohort (University Clinics Brandenburg), 39 admission variables.

Input file (Excel export of the study database, header in row 3; not public): environment variable COHORT_A_FILE.
Validation: stratified 5-fold cross-validation repeated 10 times (different splits); each patient's prediction is
the mean of its 10 out-of-fold predictions. With few events, a single 80/20 split (as in the local-LLM paper) would
leave too few events for evaluation, so repeated cross-validation is used instead.
Models: fixed settings (common.models_a): LR and RF with median imputation + missing indicators fitted within each
training fold; XGBoost and TabPFN with native handling of missing values. Sensitivity analysis: TabPFN with median
imputation. Cut-off: event rate of each training fold (fixed before seeing the test fold).
Output: results/a_*.csv / .json
"""
import sys
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from common import (MODELS, bootstrap_auc, cal_stats, classification, delong, fmt_p, models_a, suissa_shuster,
                    tabpfn, youden_t)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DATA = os.environ.get("COHORT_A_FILE")
if not DATA:
    sys.exit("Set COHORT_A_FILE to the Cohort A Excel export (e.g. COHORT_A_FILE=/path/to/aki_mi.xlsx).")
N_REPEATS, N_FOLDS = 10, 5

# --- 1. loading and recoding (as in the October draft) -----------------------------------------------------------
df = pd.read_excel(DATA, header=2, engine="openpyxl")
n_raw = len(df)
col = df.columns.tolist()
aki_vals = df[col[27]].astype(str).str.strip().str.upper()
excl = aki_vals == "KEIN LABOR"
df = df[~excl].reset_index(drop=True)
aki_vals = df[col[27]].astype(str).str.strip().str.upper()
df["aki"] = aki_vals.isin(["I", "II", "III"]).astype(int)
df["aki_stage"] = aki_vals.map({"I": 1, "II": 2, "III": 3}).fillna(0).astype(int)


def num(s):
    s = s.astype(str).str.strip().str.replace(r"[<>]", "", regex=True).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


yes = lambda c: df[c].astype(str).str.strip().str.lower().eq("ja").astype(float)
X = pd.DataFrame({
    "sex": (df[col[1]].astype(str).str.strip().str.lower() == "w").astype(float), "age": num(df[col[2]]),
    "sbp": num(df[col[8]]), "dbp": num(df[col[9]]), "hr": num(df[col[10]]), "temp": num(df[col[11]]),
    "rr": num(df[col[12]]), "egfr_admit": num(df[col[17]]), "ckd_known": yes(col[15]), "stemi": yes(col[20]),
    "htn": num(df[col[35]]), "khk_hist": num(df[col[36]]), "hf": num(df[col[37]]), "afib": num(df[col[38]]),
    "copd": num(df[col[39]]), "asthma": num(df[col[40]]), "dm": num(df[col[41]]), "obesity": num(df[col[42]]),
    "hyperuricemia": num(df[col[43]]), "malignancy": num(df[col[44]]), "smoking": num(df[col[45]]),
    "troponin_t": num(df[col[46]]), "cpk": num(df[col[48]]), "ldl": num(df[col[52]]), "hdl": num(df[col[53]]),
    "total_chol": num(df[col[54]]), "lpa": num(df[col[55]]), "hba1c": num(df[col[56]]), "hb": num(df[col[57]]),
    "wbc": num(df[col[58]]), "plt": num(df[col[59]]), "got": num(df[col[60]]), "gpt": num(df[col[61]]),
    "ggt": num(df[col[62]]), "inr": num(df[col[63]]), "ptt": num(df[col[64]]), "sodium": num(df[col[65]]),
    "potassium": num(df[col[67]]), "calcium": num(df[col[69]])})
LABELS = {
    "sex": "Female sex", "age": "Age, years", "sbp": "Systolic blood pressure, mmHg",
    "dbp": "Diastolic blood pressure, mmHg", "hr": "Heart rate, beats/min", "temp": "Temperature, °C",
    "rr": "Respiratory rate, breaths/min", "egfr_admit": "eGFR at admission, ml/min per 1.73 m²",
    "ckd_known": "Known CKD", "stemi": "STEMI", "htn": "Arterial hypertension", "khk_hist": "Known coronary artery disease",
    "hf": "Chronic heart failure", "afib": "Atrial fibrillation/flutter", "copd": "COPD", "asthma": "Asthma",
    "dm": "Diabetes mellitus", "obesity": "Obesity", "hyperuricemia": "Hyperuricaemia", "malignancy": "Malignancy",
    "smoking": "Current smoking", "troponin_t": "Troponin T, ng/l", "cpk": "Creatine kinase, U/l",
    "ldl": "LDL cholesterol, mmol/l", "hdl": "HDL cholesterol, mmol/l", "total_chol": "Total cholesterol, mmol/l",
    "lpa": "Lipoprotein(a), nmol/l", "hba1c": "HbA1c, %", "hb": "Haemoglobin, g/l", "wbc": "Leukocytes, /nl",
    "plt": "Platelets, /nl", "got": "AST, U/l", "gpt": "ALT, U/l", "ggt": "GGT, U/l", "inr": "INR",
    "ptt": "aPTT, s", "sodium": "Sodium, mmol/l", "potassium": "Potassium, mmol/l",
    "calcium": "Ionised calcium, mmol/l"}
BINARY = ["sex", "ckd_known", "stemi", "htn", "khk_hist", "hf", "afib", "copd", "asthma", "dm", "obesity",
          "hyperuricemia", "malignancy", "smoking"]
FEAT = list(X.columns)
y = df["aki"].to_numpy()
death = df[col[28]].astype(str).str.strip().str.lower().eq("nein").astype(int)
dial = yes(col[29]).astype(int)
summary = {"file": Path(DATA).name, "n_raw": n_raw, "excluded_no_lab": int(excl.sum()), "n": int(len(y)),
           "aki": int(y.sum()), "stages": {s: int((df.aki_stage == s).sum()) for s in (1, 2, 3)},
           "hosp_death": int(death.sum()), "hosp_death_aki": int(death[y == 1].sum()), "dialysis": int(dial.sum()),
           "n_features": len(FEAT),
           "missing_gt30pct": [LABELS[c] for c in FEAT if X[c].isna().mean() > 0.3]}
print(json.dumps(summary, ensure_ascii=False))

# --- 2. Table 1 (median (IQR) + Mann-Whitney; binary: Suissa-Shuster exact unconditional test) ----------------
rows = [["N", str(int((y == 0).sum())), str(int(y.sum())), "", ""]]
for v in FEAT + ["death", "dialysis"]:
    s = {"death": death, "dialysis": dial}.get(v, X[v] if v in X else None)
    lab = {"death": "In-hospital death", "dialysis": "Dialysis for AKI"}.get(v, LABELS.get(v))
    a, b = s[y == 0].dropna(), s[y == 1].dropna()
    if v in BINARY + ["death", "dialysis"]:
        ct = np.array([[(a == 0).sum(), (b == 0).sum()], [(a == 1).sum(), (b == 1).sum()]])
        p = suissa_shuster(ct)
        f = lambda t: f"{int(t.sum())} ({t.mean():.1%})"
        lab += ", n (%)"
    else:
        p = stats.mannwhitneyu(a, b).pvalue
        dec = 0 if s.median() >= 20 else 2 if s.median() < 10 else 1
        f = lambda t: f"{t.median():.{dec}f} ({t.quantile(.25):.{dec}f}–{t.quantile(.75):.{dec}f})"
        lab += ", median (IQR)"
    miss = int(s.isna().sum())
    rows.append([lab + (f" [missing, n={miss}]" if miss else ""), f(a), f(b), fmt_p(p), miss])
pd.DataFrame(rows, columns=["Characteristic", "No AKI", "AKI", "p", "missing"]).to_csv(RES / "a_table1.csv", index=False)

# --- 3. repeated cross-validation ----------------------------------------------------------------------------------
VARIANTS = MODELS + ["TabPFN (imputed)", "XGBoost (imputed)"]
oof = {m: np.zeros((N_REPEATS, len(y))) for m in VARIANTS}
fold_cls = {m: [] for m in VARIANTS}
Xv = X.values.astype(float)
for r in range(N_REPEATS):
    for k, (a, b) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=r).split(Xv, y)):
        seed = 100 * r + k
        base = models_a(seed)
        for m in VARIANTS:
            est = (make_pipeline(SimpleImputer(strategy="median"), tabpfn(seed)) if m == "TabPFN (imputed)"
                   else make_pipeline(SimpleImputer(strategy="median"), clone(base["XGBoost"]))
                   if m == "XGBoost (imputed)" else clone(base[m]) if m != "TabPFN" else tabpfn(seed))
            est.fit(Xv[a], y[a])
            p = est.predict_proba(Xv[b])[:, 1]
            oof[m][r, b] = p
            t = y[a].mean()                                    # cut-off: training-fold event rate
            pred = p >= t
            fold_cls[m].append((int((pred & (y[b] == 1)).sum()), int((pred & (y[b] == 0)).sum()),
                                int((~pred & (y[b] == 0)).sum()), int((~pred & (y[b] == 1)).sum())))
    print(f"repeat {r + 1}/{N_REPEATS}: " + ", ".join(f"{m} {cal_stats(y, oof[m][r])['auc']:.3f}" for m in VARIANTS),
          flush=True)

res, per_rep = [], []
mean_p = {m: oof[m].mean(0) for m in VARIANTS}
for m in VARIANTS:
    auc, lo, hi = bootstrap_auc(y, mean_p[m])
    tp, fp, tn, fn = np.sum(fold_cls[m], axis=0) / N_REPEATS            # mean counts per repetition
    c = classification(*[int(round(v)) for v in (tp, fp, tn, fn)])
    res.append({"model": m, "auc": auc, "auc_lo": lo, "auc_hi": hi, **{k: v for k, v in cal_stats(y, mean_p[m]).items()
                                                                       if k != "auc"},
                "sens_tprev": c["sensitivity"], "spec_tprev": c["specificity"], "ppv_tprev": c["ppv"],
                "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "auc_rep_min": min(cal_stats(y, oof[m][r])["auc"] for r in range(N_REPEATS)),
                "auc_rep_max": max(cal_stats(y, oof[m][r])["auc"] for r in range(N_REPEATS))})
    for r in range(N_REPEATS):
        per_rep.append({"model": m, "repeat": r, "auc": cal_stats(y, oof[m][r])["auc"]})
res = pd.DataFrame(res)
cmp = []
for ref in ["LR", "RF", "XGBoost", "TabPFN (imputed)", "XGBoost (imputed)"]:
    dlt, p = delong(y, mean_p["TabPFN"], mean_p[ref])
    wins = int(sum(cal_stats(y, oof["TabPFN"][r])["auc"] > cal_stats(y, oof[ref][r])["auc"] for r in range(N_REPEATS)))
    cmp.append({"comparator": ref, "delta_auc": dlt, "p_delong": p, "tabpfn_better_repeats": wins})
res.to_csv(RES / "a_performance.csv", index=False)
pd.DataFrame(per_rep).to_csv(RES / "a_auc_by_repeat.csv", index=False)
pd.DataFrame(cmp).to_csv(RES / "a_delong.csv", index=False)
pd.DataFrame({"aki": y, **mean_p}).to_csv(RES / "a_pred_mean_oof.csv", index=False)
# missingness as a predictor: number of missing admission variables (AUC) and per-variable association with AKI
n_miss = X.isna().sum(axis=1).values
from sklearn.metrics import roc_auc_score
summary["auc_n_missing"] = float(roc_auc_score(y, n_miss))
summary["missing_vs_aki"] = {LABELS[c]: {"miss_noaki": float(X.loc[y == 0, c].isna().mean()),
                                         "miss_aki": float(X.loc[y == 1, c].isna().mean())}
                             for c in FEAT if X[c].isna().mean() > 0.05}
json.dump(summary, open(RES / "a_summary.json", "w"), indent=1, ensure_ascii=False)
print(res.round(3).to_string()); print(pd.DataFrame(cmp).round(3).to_string())
