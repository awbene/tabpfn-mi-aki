"""
Global explanation (review): permutation importance and partial dependence for TabPFN, penalised logistic regression
and tuned XGBoost, all trained on the full Cohort B development training set and explained on the evaluation set.
  Permutation importance  mean decrease in AUC on the evaluation set when one predictor is permuted (10 permutations)
  Partial dependence      mean predicted risk over 500 evaluation patients while one predictor is set to each of 25
                          grid values (5th-95th percentile of the training data)
Output: results/interp_importance.csv, results/interp_pdp.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FEATURES, fit_b, predict_chunked

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
df = pd.read_csv(HERE / "data" / "cohort_b.csv").merge(pd.read_csv(RES / "b_split.csv"), on="person_id")
tr, ev = df[df.split == "train"], df[df.split == "eval"]
Xtr, ytr, Xev, yev = tr[FEATURES].values, tr.aki.values, ev[FEATURES].values, ev.aki.values
rng = np.random.default_rng(42)
pdp_idx = rng.choice(len(Xev), 500, replace=False)
imp, pdp = [], []
for name in ["LR", "XGBoost", "TabPFN"]:
    m, _ = fit_b(name, Xtr, ytr)
    base = roc_auc_score(yev, predict_chunked(m, Xev))
    for j, f in enumerate(FEATURES):
        drops = []
        for k in range(10):
            Xp = Xev.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - roc_auc_score(yev, predict_chunked(m, Xp)))
        imp.append({"model": name, "feature": f, "auc_drop": float(np.mean(drops)), "sd": float(np.std(drops))})
        if f == "sex":
            continue
        grid = np.quantile(tr[f], np.linspace(0.05, 0.95, 25))
        Xg = np.repeat(Xev[pdp_idx], len(grid), axis=0)
        Xg[:, j] = np.tile(grid, len(pdp_idx))
        if f in ("baseline_creatinine", "bun"):                 # keep the derived ratio consistent
            Xg[:, FEATURES.index("bun_creat_ratio")] = (Xg[:, FEATURES.index("bun")]
                                                        / Xg[:, FEATURES.index("baseline_creatinine")])
        p = predict_chunked(m, Xg).reshape(len(pdp_idx), len(grid)).mean(0)
        pdp += [{"model": name, "feature": f, "x": float(x), "risk": float(r)} for x, r in zip(grid, p)]
    print(name, "done", flush=True)
pd.DataFrame(imp).to_csv(RES / "interp_importance.csv", index=False)
pd.DataFrame(pdp).to_csv(RES / "interp_pdp.csv", index=False)
