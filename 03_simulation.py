"""
Semi-synthetic simulation (ADEMP), data-generating process of the local-LLM paper (simulation version 6:
pipeline/estimate_sim_params_v6.py + simulate_scaling_data_v6.py in github.com/awbene/aki-llm-prediction), with all parameters re-estimated on the
development TRAINING set of the MI Cohort B (results/b_split.csv from 02_cohort_b.py).

  Aims         compare TabPFN with spline LR, tuned XGBoost and tuned RF across small training sets and prevalences
  DGP          Gaussian copula (log-normal creatinine and BUN), first creatinine = median x log-normal noise,
               logistic outcome with main effects + significant pairwise interactions (of ten prespecified),
               three random site effects (SD 0.35, logit scale), intercept calibrated to the target prevalence
  Scenarios    n_train in {100, 250, 500, 1000, 2000, 5000, 10000} x prevalence {5, 10, 20%} x 20 replicates;
               each replicate generates n_train + 20,000 patients from one draw (same site effects) and uses the
               20,000 as test set
  Estimands    AUC (and true-risk "oracle" AUC), PR-AUC, Brier score, calibration intercept/slope, sensitivity and
               specificity at the training event rate, rMSPE against the true risk; plus AUC on the REAL development
               evaluation set (synthetic-to-real transfer)
Output: results/sim_params.json, results/sim_raw.csv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from common import FEATURES, MODELS, cal_stats, classification, confusion_at, fit_b, predict_chunked

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SIZES = [100, 250, 500, 1000, 2000, 5000, 10000]
PREVS = [0.05, 0.10, 0.20]
N_REP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
N_TEST = 20_000
N_SITES, SITE_SD = 3, 0.35
BASE_SEED = 7070
LATENT = ["age", "baseline_creatinine", "bun", "sodium", "potassium", "chloride", "bicarbonate"]
PAIRS = [("bicarbonate", "baseline_creatinine"), ("bicarbonate", "bun"), ("age", "baseline_creatinine"),
         ("age", "bicarbonate"), ("potassium", "bicarbonate"), ("chloride", "bicarbonate"),
         ("bun_creat_ratio", "bicarbonate"), ("sodium", "chloride"), ("age", "bun"), ("baseline_creatinine", "bun")]

# --- parameters (method of estimate_sim_params_v6.py) -------------------------------------------------------------
df = pd.read_csv(HERE / "data" / "cohort_b.csv").merge(pd.read_csv(RES / "b_split.csv"), on="person_id")
tr, ev = df[df.split == "train"], df[df.split == "eval"]
means, stds = tr[FEATURES].mean(), tr[FEATURES].std()
z, zev = (tr[FEATURES] - means) / stds, (ev[FEATURES] - means) / stds
lat = tr[LATENT].copy()
lat["baseline_creatinine"] = np.log(lat["baseline_creatinine"]); lat["bun"] = np.log(lat["bun"])
CORR = lat.corr().values
ADMIT_SD = float(np.log(tr["admit_creatinine"] / tr["baseline_creatinine"]).std())
add = LogisticRegression(max_iter=2000).fit(z, tr["aki"])
tests, sig = [], []
for a, b in PAIRS:
    X = z.copy(); X["ab"] = z[a] * z[b]
    m = sm.Logit(tr["aki"], sm.add_constant(X)).fit(disp=0)
    tests.append({"pair": [a, b], "coef": float(m.params["ab"]), "p": float(m.pvalues["ab"])})
    if m.pvalues["ab"] < 0.05:
        sig.append((a, b))
Xf, Xfe = z.copy(), zev.copy()
for a, b in sig:
    Xf[f"{a}*{b}"] = z[a] * z[b]; Xfe[f"{a}*{b}"] = zev[a] * zev[b]
full = LogisticRegression(max_iter=2000).fit(Xf, tr["aki"])
coef = dict(zip(Xf.columns, full.coef_[0]))
MAIN = {c: float(coef[c]) for c in FEATURES}
INTER = [(a, b, float(coef[f"{a}*{b}"])) for a, b in sig]
params = {"n": int(len(tr)), "prevalence": float(tr.aki.mean()), "means": means.to_dict(), "stds": stds.to_dict(),
          "corr": np.round(CORR, 4).tolist(), "admit_noise_sd": ADMIT_SD, "sex_prev": float(tr.sex.mean()),
          "main_coef": MAIN, "interactions": INTER, "interaction_tests": tests,
          "auc_additive_eval": float(roc_auc_score(ev.aki, add.predict_proba(zev)[:, 1])),
          "auc_with_interactions_eval": float(roc_auc_score(ev.aki, full.predict_proba(Xfe)[:, 1]))}
json.dump(params, open(RES / "sim_params.json", "w"), indent=1)
print("significant interactions:", [(a, b, round(c, 3)) for a, b, c in INTER])
print(f"real eval AUC additive {params['auc_additive_eval']:.3f}, with interactions "
      f"{params['auc_with_interactions_eval']:.3f}", flush=True)


def lognormal(mean, sd):
    s2 = np.log(1 + (sd / mean) ** 2)
    return np.log(mean) - s2 / 2, np.sqrt(s2)


CR_MU, CR_S = lognormal(means["baseline_creatinine"], stds["baseline_creatinine"])
BUN_MU, BUN_S = lognormal(means["bun"], stds["bun"])


def generate(n, prev, seed):
    rng = np.random.default_rng(seed)
    zz = dict(zip(LATENT, rng.multivariate_normal(np.zeros(len(LATENT)), CORR, size=n).T))
    r = {"age": np.clip(np.round(zz["age"] * stds["age"] + means["age"]), 18, 100),
         "sex": rng.binomial(1, params["sex_prev"], n).astype(float),
         "baseline_creatinine": np.clip(np.exp(zz["baseline_creatinine"] * CR_S + CR_MU), 0.15, 20)}
    r["admit_creatinine"] = np.clip(r["baseline_creatinine"] * np.exp(rng.normal(0, ADMIT_SD, n)), 0.15, 20)
    r["bun"] = np.clip(np.exp(zz["bun"] * BUN_S + BUN_MU), 2, 400)
    r["bun_creat_ratio"] = np.clip(r["bun"] / r["baseline_creatinine"], 0.5, 300)
    for v, lo, hi in [("sodium", 100, 180), ("potassium", 2, 8), ("chloride", 70, 140), ("bicarbonate", 5, 45)]:
        r[v] = np.clip(zz[v] * stds[v] + means[v], lo, hi)
    zs = {c: (r[c] - means[c]) / stds[c] for c in FEATURES}
    lp = sum(MAIN[c] * zs[c] for c in FEATURES) + sum(c * zs[a] * zs[b] for a, b, c in INTER)
    lp = lp + rng.normal(0, SITE_SD, N_SITES)[rng.integers(0, N_SITES, n)]
    b0 = brentq(lambda b: expit(b + lp).mean() - prev, -30, 30, xtol=1e-6)
    risk = expit(b0 + lp)
    out = pd.DataFrame(r)[FEATURES]
    out["risk"] = risk
    out["aki"] = rng.binomial(1, risk)
    return out


out_f = RES / "sim_raw.csv"
rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
done = {(r["n_train"], r["prev"], r["rep"]) for r in rows}
for rep in range(1, N_REP + 1):                     # replicate loop outermost: every cell is filled early
    for prev in PREVS:
        for n in SIZES:
            if (n, prev, rep) in done:
                continue
            seed = BASE_SEED * 100000 + n * 10 + round(prev * 100) * 1000 + rep
            d = generate(n + N_TEST, prev, seed)
            trn, tst = d.iloc[:n], d.iloc[n:]
            if trn.aki.nunique() < 2:
                continue
            oracle = roc_auc_score(tst.aki, tst.risk)
            for name in MODELS:
                t0 = time.time()
                try:
                    m, inf = fit_b(name, trn[FEATURES].values, trn.aki.values, seed=seed % 2**31)
                except Exception as e:                # e.g. a CV fold without events at n=100, 5%
                    print("fit failed", n, prev, rep, name, e, flush=True)
                    continue
                p = predict_chunked(m, tst[FEATURES].values)
                p_real = predict_chunked(m, ev[FEATURES].values)
                t_prev = float(trn.aki.mean())
                c = classification(*confusion_at(tst.aki.values, p, t_prev))
                rows.append({"n_train": n, "prev": prev, "rep": rep, "model": name, "events_train": int(trn.aki.sum()),
                             "oracle_auc": oracle, **cal_stats(tst.aki.values, p),
                             "rmspe": float(np.sqrt(np.mean((p - tst.risk.values) ** 2))),
                             "sens_tprev": c["sensitivity"], "spec_tprev": c["specificity"], "ppv_tprev": c["ppv"],
                             "auc_real": roc_auc_score(ev.aki, p_real), "seconds": time.time() - t0})
            pd.DataFrame(rows).to_csv(out_f, index=False)
        r = pd.DataFrame(rows)
        r = r[(r.rep == rep) & (r.prev == prev)]
        print(time.strftime("%H:%M:%S"), f"rep {rep} prev {prev:.0%}:",
              r.pivot_table(index="n_train", columns="model", values="auc").round(3).to_dict(), flush=True)
print("done")
