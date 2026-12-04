"""
Cohort B analyses (acute MI, four reprodICU databases; data/cohort_b.csv from 01_build_cohort_b.py).

Design (mirrors Cohort B of the local-LLM paper):
  development data  MIMIC-III, MIMIC-IV, eICU-CRD; one 80/20 split stratified by database and AKI (seed 42; one ICU
                    stay per patient, so the split is at the patient level)
  external test     NWICU (Northwestern Memorial Hospital), never used for training or tuning
  1 main            all four models trained on the full development training set; evaluation set and NWICU.
                    Cut-offs fixed on training data: training event rate and Youden index of 5-fold cross-validated
                    training predictions. TabPFN refitted with seeds 43 and 44.
  2 training size   stratified random subsamples of the development training set (n = 100 ... 5,000; 20 per size);
                    every model refitted (XGBoost/RF re-tuned) on each subsample and evaluated on the same evaluation
                    set and on NWICU
  3 LODO            leave-one-database-out: train on all patients of three databases, test on the fourth
Output: results/b_*.csv / .json, results/b_pred_*.parquet
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from common import (FEATURES, MODELS, classification, confusion_at, cal_stats, fit_b, predict_chunked, youden_t)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
SIZES = [100, 250, 500, 1000, 2000, 5000]
N_REP = 20
PARTS = sys.argv[1:] or ["main", "size", "lodo"]

df = pd.read_csv(HERE / "data" / "cohort_b.csv")
dev, ext = df[df.dataset != "NWICU"].copy(), df[df.dataset == "NWICU"].copy()
tr, ev = train_test_split(dev, test_size=0.2, stratify=dev.dataset + "_" + dev.aki.astype(str), random_state=42)
tr, ev = tr.copy(), ev.copy()
for d, s in [(tr, "train"), (ev, "eval"), (ext, "external")]:
    d["split"] = s
pd.concat([tr, ev, ext])[["person_id", "split"]].to_csv(RES / "b_split.csv", index=False)
print(f"train {len(tr):,} (AKI {tr.aki.mean():.1%}); eval {len(ev):,} (AKI {ev.aki.mean():.1%}); "
      f"NWICU {len(ext):,} (AKI {ext.aki.mean():.1%})", flush=True)
Xtr, ytr = tr[FEATURES].values, tr.aki.values


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --- 1. main analysis ----------------------------------------------------------------------------------------------
if "main" in PARTS:
    pred_ev, pred_ext, pred_cv, info = {}, {}, {}, {}
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for name in MODELS:
        t0 = time.time()
        m, inf = fit_b(name, Xtr, ytr)
        pred_ev[name] = predict_chunked(m, ev[FEATURES].values)
        pred_ext[name] = predict_chunked(m, ext[FEATURES].values)
        cv = np.zeros(len(ytr))
        for a, b in skf.split(Xtr, ytr):                       # cross-validated training predictions (cut-offs)
            mm, _ = fit_b(name, Xtr[a], ytr[a])
            cv[b] = predict_chunked(mm, Xtr[b])
        pred_cv[name] = cv
        info[name] = {**inf, "seconds": time.time() - t0}
        log(f"main {name}: eval AUC {cal_stats(ev.aki, pred_ev[name])['auc']:.3f}, "
            f"NWICU {cal_stats(ext.aki, pred_ext[name])['auc']:.3f} ({time.time() - t0:.0f} s)")
    for sd in (43, 44):
        m, _ = fit_b("TabPFN", Xtr, ytr, seed=sd)
        pred_ev[f"TabPFN_seed{sd}"] = predict_chunked(m, ev[FEATURES].values)
        pred_ext[f"TabPFN_seed{sd}"] = predict_chunked(m, ext[FEATURES].values)
    pd.DataFrame({"person_id": ev.person_id.values, "dataset": ev.dataset.values, "aki": ev.aki.values,
                  "age": ev.age.values, "sex": ev.sex.values, **pred_ev}).to_parquet(RES / "b_pred_eval.parquet")
    pd.DataFrame({"person_id": ext.person_id.values, "aki": ext.aki.values, "age": ext.age.values,
                  "sex": ext.sex.values, **pred_ext}).to_parquet(RES / "b_pred_nwicu.parquet")
    pd.DataFrame({"person_id": tr.person_id.values, "aki": ytr, **pred_cv}).to_parquet(RES / "b_pred_train_cv.parquet")
    thr = {n: {"train_event_rate": float(ytr.mean()), "youden_train_cv": youden_t(ytr, pred_cv[n])} for n in MODELS}
    json.dump({"info": info, "thresholds": thr}, open(RES / "b_main_info.json", "w"), indent=1, default=str)

# --- 2. training-set size ------------------------------------------------------------------------------------------
if "size" in PARTS:
    out_f = RES / "b_size.csv"
    rows = pd.read_csv(out_f).to_dict("records") if out_f.exists() else []
    done = {(r["n_train"], r["rep"], r["model"]) for r in rows}
    for n in SIZES:
        for rep in range(1, N_REP + 1):
            if all((n, rep, m) in done for m in MODELS):
                continue
            seed = 1000 * n + rep
            sub, _ = train_test_split(tr, train_size=n, stratify=tr.aki, random_state=seed)
            for name in MODELS:
                if (n, rep, name) in done:
                    continue
                t0 = time.time()
                m, inf = fit_b(name, sub[FEATURES].values, sub.aki.values, seed=seed)
                t_prev = float(sub.aki.mean())
                for test, d in [("eval", ev), ("NWICU", ext)]:
                    p = predict_chunked(m, d[FEATURES].values)
                    c = classification(*confusion_at(d.aki.values, p, t_prev))
                    rows.append({"n_train": n, "rep": rep, "model": name, "test": test, "events_train": int(sub.aki.sum()),
                                 **cal_stats(d.aki.values, p), "sens_tprev": c["sensitivity"],
                                 "spec_tprev": c["specificity"], "ppv_tprev": c["ppv"],
                                 "cv_auc": inf.get("cv_auc"), "seconds": time.time() - t0})
                done.add((n, rep, name))
            pd.DataFrame(rows).to_csv(out_f, index=False)
        r = pd.DataFrame(rows)
        log(f"size n={n}: " + ", ".join(f"{m} {r[(r.n_train == n) & (r.model == m) & (r.test == 'eval')].auc.mean():.3f}"
                                        for m in MODELS))

# --- 3. leave-one-database-out -------------------------------------------------------------------------------------
if "lodo" in PARTS:
    rows, preds = [], []
    for held in ["MIMIC-III", "MIMIC-IV", "eICU-CRD", "NWICU"]:
        a, b = df[df.dataset != held], df[df.dataset == held]
        for name in MODELS:
            t0 = time.time()
            m, inf = fit_b(name, a[FEATURES].values, a.aki.values)
            p = predict_chunked(m, b[FEATURES].values)
            t_prev = float(a.aki.mean())
            c = classification(*confusion_at(b.aki.values, p, t_prev))
            rows.append({"held_out": held, "model": name, "n_train": len(a), "n_test": len(b), "aki_test": int(b.aki.sum()),
                         **cal_stats(b.aki.values, p), "t_prev": t_prev, **c, "seconds": time.time() - t0})
            preds.append(pd.DataFrame({"held_out": held, "model": name, "person_id": b.person_id.values,
                                       "aki": b.aki.values, "p": p}))
            log(f"LODO {held} {name}: AUC {rows[-1]['auc']:.3f} slope {rows[-1]['cal_slope']:.2f}")
    pd.DataFrame(rows).to_csv(RES / "b_lodo.csv", index=False)
    pd.concat(preds).to_parquet(RES / "b_pred_lodo.parquet")
log("done")
