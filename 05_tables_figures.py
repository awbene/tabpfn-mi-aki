"""
Tables and figures from the saved results of 01-04 (no model fitting).
Main figures (EHJ Digital Health: <=6): 1 study design, 2 ROC curves, 3 calibration and decision curves,
4 training-set size (real data), 5 simulation, 6 external and leave-one-database-out validation.
Main tables (<=6): 1 baseline, 2 performance, 3 cut-offs, 4 training size, 5 simulation, 6 validation.
Supplementary: histograms, flow, subgroups, seeds, tuned settings, simulation details.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from common import (ALL_MODELS, COLORS, COMPARATORS, DATASETS, FEATURES, MARKERS, MODEL_LABEL, MODELS, bootstrap_auc,
                    cal_stats,
                    classification, confusion_at, delong, fmt_p, net_benefit, youden_t)

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / "results", HERE / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 12, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})
th = lambda n: f"{int(round(n)):,}"
S = {}                                                    # numbers for the manuscript -> results/summary.json

df = pd.read_csv(HERE / "data" / "cohort_b.csv").merge(pd.read_csv(RES / "b_split.csv"), on="person_id")
flow_b = json.load(open(RES / "cohort_b_flow.json"))
ev = pd.read_parquet(RES / "b_pred_eval.parquet")
nw = pd.read_parquet(RES / "b_pred_nwicu.parquet")
trcv = pd.read_parquet(RES / "b_pred_train_cv.parquet")
info = json.load(open(RES / "b_main_info.json"))
size = pd.read_csv(RES / "b_size.csv")
lodo = pd.read_csv(RES / "b_lodo.csv")
sim = pd.read_csv(RES / "sim_raw.csv") if (RES / "sim_raw.csv").exists() else None
simp = json.load(open(RES / "sim_params.json")) if (RES / "sim_params.json").exists() else None
a_perf = pd.read_csv(RES / "a_performance.csv")
a_pred = pd.read_csv(RES / "a_pred_mean_oof.csv")
a_cmp = pd.read_csv(RES / "a_delong.csv")
a_sum = json.load(open(RES / "a_summary.json"))
a_t1 = pd.read_csv(RES / "a_table1.csv")
a_rep = pd.read_csv(RES / "a_auc_by_repeat.csv")
STAR = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
TESTS = {"eval": ("Development evaluation set", ev), "NWICU": ("External validation (NWICU)", nw)}

# =================================================================================================================
# Histograms (visual distributional assessment) and Table 1
# =================================================================================================================
SI = {"baseline_creatinine": 88.4, "admit_creatinine": 88.4, "bun": 0.357}
LAB = {"age": "Age, years", "baseline_creatinine": "Median creatinine 0–24 h, µmol/l",
       "admit_creatinine": "First creatinine 0–24 h, µmol/l", "bun": "Blood urea nitrogen, mmol/l",
       "bun_creat_ratio": "BUN-to-creatinine ratio (conventional units)", "sodium": "Sodium, mmol/l",
       "potassium": "Potassium, mmol/l", "chloride": "Chloride, mmol/l", "bicarbonate": "Bicarbonate, mmol/l"}
cont = [f for f in FEATURES if f != "sex"]
fig, axs = plt.subplots(3, 3, figsize=(13, 10))
for ax, v in zip(axs.flat, cont):
    x = df[v] * SI.get(v, 1)
    ax.hist(x.clip(upper=x.quantile(.995)), bins=40, color="#0072B2", edgecolor="white")
    ax.set_title(LAB[v], fontsize=11); ax.set_ylabel("Patients")
plt.tight_layout(); plt.savefig(FIG / "supp_hist_cohort_b.png", dpi=300); plt.close()
# Visual inspection (n>=100 in both groups): sodium, chloride and bicarbonate approximately symmetric -> mean ± SD
# (Welch); age, creatinine, BUN, ratio and potassium skewed or bounded -> median (IQR), Mann-Whitney U.
PARAMETRIC = {"sodium", "chloride", "bicarbonate"}


def cont_row(d, v, lab):
    x = d[v] * SI.get(v, 1); a, b = x[d.aki == 0], x[d.aki == 1]
    if v in PARAMETRIC:
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        f = lambda s: f"{s.mean():.1f} ± {s.std():.1f}"; lab += ", mean ± SD"
    else:
        p = stats.mannwhitneyu(a, b).pvalue
        dec = 0 if x.median() >= 20 else 2 if x.median() < 10 else 1
        f = lambda s: f"{s.median():.{dec}f} ({s.quantile(.25):.{dec}f}–{s.quantile(.75):.{dec}f})"
        lab += ", median (IQR)"
    return [lab, f(a), f(b), fmt_p(p)]


def cat_row(d, s, lab):
    ct = pd.crosstab(s, d.aki).reindex(index=[0, 1], columns=[0, 1], fill_value=0).values
    p = stats.chi2_contingency(ct, correction=False)[1]
    return [lab + ", n (%)", *[f"{th(ct[1, g])} ({ct[1, g] / ct[:, g].sum():.1%})" for g in (0, 1)], fmt_p(p)]


t1 = [[f"Cohort A — single-centre MI cohort (n={a_sum['n']})", f"n={a_sum['n'] - a_sum['aki']}", f"n={a_sum['aki']}", ""]]
t1 += [[r.Characteristic, r["No AKI"], r.AKI, r.p] for _, r in a_t1.iloc[1:].iterrows()]
t1.append([f"Cohort B — MI patients in four ICU databases (n={th(len(df))})", f"n={th((df.aki == 0).sum())}",
           f"n={th(df.aki.sum())}", ""])
t1.append(cont_row(df, "age", LAB["age"]))
t1.append(cat_row(df, 1 - df.sex, "Female sex"))
for v in cont[1:]:
    t1.append(cont_row(df, v, LAB[v]))
for db in DATASETS:
    t1.append(cat_row(df, (df.dataset == db).astype(int), f"Database: {db}"))
t1.append(cat_row(df, df.hosp_death.fillna(0).astype(int), "In-hospital death"))
pd.DataFrame(t1, columns=["Characteristic", "No AKI", "AKI", "P"]).to_csv(RES / "table1.csv", index=False)

S["cohort_b"] = {"n": len(df), "aki": int(df.aki.sum()), "prev": df.aki.mean(), "flow": flow_b["flow"],
                 "by_db": {db: {"n": int((df.dataset == db).sum()), "aki": int(df[df.dataset == db].aki.sum()),
                                "prev": float(df[df.dataset == db].aki.mean())} for db in DATASETS},
                 "stage": flow_b["stage"], "t_aki_median_h": flow_b["t_aki_median_h"],
                 "n_cr_post": [flow_b["n_cr_post_median"], *flow_b["n_cr_post_iqr"]],
                 "split": {s: {"n": int((df.split == s).sum()), "aki": int(df[df.split == s].aki.sum())}
                           for s in ("train", "eval", "external")},
                 "hosp_death_aki": float(df[df.aki == 1].hosp_death.mean()),
                 "hosp_death_noaki": float(df[df.aki == 0].hosp_death.mean())}
S["cohort_a"] = a_sum

# =================================================================================================================
# Table 2: discrimination and calibration; Table 3: cut-offs
# =================================================================================================================
t2, t3, cmp_rows = [], [], []
for _, r in a_perf.iterrows():
    t2.append({"cohort": "A", "test": "10×5-fold CV", "model": r.model, "auc": r.auc, "auc_lo": r.auc_lo,
               "auc_hi": r.auc_hi, "prauc": r.prauc, "brier": r.brier, "cal_intercept": r.cal_intercept,
               "cal_slope": r.cal_slope})
    t3.append({"cohort": "A", "test": "10×5-fold CV", "model": r.model, "rule": "training event rate",
               "threshold": a_sum["aki"] / a_sum["n"], "tp": r.tp, "fp": r.fp, "tn": r.tn, "fn": r.fn,
               "sensitivity": r.sens_tprev, "specificity": r.spec_tprev, "ppv": r.ppv_tprev})
for _, r in a_cmp.iterrows():
    cmp_rows.append({"cohort": "A", "test": "CV", "comparator": r.comparator, "delta": r.delta_auc, "p": r.p_delong,
                     "delta_min": r.delta_min, "delta_max": r.delta_max, "p_min": r.p_min, "p_max": r.p_max,
                     "better_repeats": r.tabpfn_better_repeats})
thr = info["thresholds"]
for key, (lab, d) in TESTS.items():
    y = d.aki.values
    for m in ALL_MODELS:
        auc, lo, hi = bootstrap_auc(y, d[m].values)
        t2.append({"cohort": "B", "test": lab, "model": m, "auc": auc, "auc_lo": lo, "auc_hi": hi,
                   **{k: v for k, v in cal_stats(y, d[m].values).items() if k != "auc"}})
        for rule, t in ([("training event rate", thr[m]["train_event_rate"]),
                         ("Youden (training data)", thr[m]["youden_train_cv"])] if m in MODELS else []):
            t3.append({"cohort": "B", "test": lab, "model": m, "rule": rule, "threshold": t,
                       **classification(*confusion_at(y, d[m].values, t))})
        if m != "TabPFN":
            dlt, p = delong(y, d["TabPFN"].values, d[m].values)
            cmp_rows.append({"cohort": "B", "test": lab, "comparator": m, "delta": dlt, "p": p})
t2, t3, cmpd = pd.DataFrame(t2), pd.DataFrame(t3), pd.DataFrame(cmp_rows)
t2.to_csv(RES / "table2_performance.csv", index=False); t3.to_csv(RES / "table3_cutoffs.csv", index=False)
cmpd.to_csv(RES / "table2_delong.csv", index=False)
S["table2"] = t2.to_dict("records"); S["delong"] = cmpd.to_dict("records"); S["table3"] = t3.to_dict("records")
S["a_rep_range"] = a_rep.groupby("model").auc.agg(["min", "max"]).to_dict("index")
S["tuned"] = info["info"]

# seeds, subgroups (supplement)
seeds = [{"test": lab, "seed": sd, "auc": cal_stats(d.aki, d[c])["auc"], "cal_slope": cal_stats(d.aki, d[c])["cal_slope"]}
         for key, (lab, d) in TESTS.items() for sd, c in [(42, "TabPFN"), (43, "TabPFN_seed43"), (44, "TabPFN_seed44")]]
pd.DataFrame(seeds).to_csv(RES / "supp_seeds.csv", index=False); S["seeds"] = seeds
sg = []
for key, (lab, d) in TESTS.items():
    for gname, mask in [("Female", d.sex == 0), ("Male", d.sex == 1), ("Age <65 years", d.age < 65),
                        ("Age ≥65 years", d.age >= 65)] + ([(f"{db}", d.dataset == db) for db in DATASETS[:3]]
                                                           if "dataset" in d else []):
        for m in MODELS:
            dd = d[mask]
            auc, lo, hi = bootstrap_auc(dd.aki.values, dd[m].values, n_boot=1000)
            sg.append({"test": lab, "subgroup": gname, "n": len(dd), "aki": int(dd.aki.sum()), "model": m,
                       "auc": auc, "auc_lo": lo, "auc_hi": hi})
pd.DataFrame(sg).to_csv(RES / "supp_subgroups.csv", index=False); S["subgroups"] = sg

# =================================================================================================================
# Table 4: training-set size (real data); Table 5: leave-one-database-out validation; Table 6: simulation
# =================================================================================================================
full_rows = [{"n_train": len(trcv), "rep": 1, "model": m, "test": k, **cal_stats(d.aki, d[m]),
              "sens_tprev": classification(*confusion_at(d.aki.values, d[m].values,
                                                         thr["TabPFN"]["train_event_rate"]))["sensitivity"]}
             for k, (lab, d) in TESTS.items() for m in ALL_MODELS]
size_all = pd.concat([size, pd.DataFrame(full_rows)], ignore_index=True)
t4 = (size_all.groupby(["test", "n_train", "model"])
      .agg(auc=("auc", "mean"), auc_lo=("auc", lambda s: s.quantile(.025)), auc_hi=("auc", lambda s: s.quantile(.975)),
           slope=("cal_slope", "median"), brier=("brier", "mean"), sens=("sens_tprev", "mean"),
           events=("events_train", "mean"), reps=("auc", "size")).reset_index())
wins = (size.pivot_table(index=["test", "n_train", "rep"], columns="model", values="auc")
        .assign(**{f"win_{m}": lambda x, m=m: x["TabPFN"] > x[m] for m in ["LR", "RF", "XGBoost"]})
        .groupby(["test", "n_train"])[[f"win_{m}" for m in ["LR", "RF", "XGBoost"]]].mean())
t4.to_csv(RES / "table4_training_size.csv", index=False); wins.to_csv(RES / "table4_tabpfn_wins.csv")
S["size"] = t4.to_dict("records"); S["size_wins"] = wins.reset_index().to_dict("records")

if sim is not None:
    t5 = (sim.groupby(["prev", "n_train", "model"])
          .agg(auc=("auc", "mean"), auc_mcse=("auc", lambda s: s.std() / np.sqrt(len(s))), oracle=("oracle_auc", "mean"),
               slope=("cal_slope", "median"), rmspe=("rmspe", "mean"), brier=("brier", "mean"),
               sens=("sens_tprev", "mean"), spec=("spec_tprev", "mean"), auc_real=("auc_real", "mean"),
               events=("events_train", "mean"), reps=("auc", "size")).reset_index())
    sw = (sim.pivot_table(index=["prev", "n_train", "rep"], columns="model", values="auc")
          .assign(best=lambda x: x[["LR", "RF", "XGBoost"]].max(axis=1))
          .assign(win=lambda x: x.TabPFN > x.best).groupby(["prev", "n_train"]).win.mean())
    t5 = t5.merge(sw.rename("tabpfn_best_share").reset_index(), on=["prev", "n_train"])
    t5.to_csv(RES / "table6_simulation.csv", index=False)
    S["sim"] = t5.to_dict("records"); S["sim_params"] = {k: simp[k] for k in ("auc_additive_eval",
                                                                             "auc_with_interactions_eval", "interactions")}
t6 = lodo[["held_out", "model", "n_train", "n_test", "aki_test", "auc", "prauc", "brier", "cal_intercept", "cal_slope",
           "sensitivity", "specificity", "ppv"]]
pl = pd.read_parquet(RES / "b_pred_lodo.parquet")
lodo_ci = []
for (h, m), g in pl.groupby(["held_out", "model"]):
    auc, lo, hi = bootstrap_auc(g.aki.values, g.p.values, n_boot=1000)
    lodo_ci.append({"held_out": h, "model": m, "auc_lo": lo, "auc_hi": hi})
t6 = t6.merge(pd.DataFrame(lodo_ci), on=["held_out", "model"])
t6[~t6.model.isin(MODELS)].to_csv(RES / "supp_lodo_extra.csv", index=False)
t6 = t6[t6.model.isin(MODELS)].reset_index(drop=True)
lodo_p = []
for h, g in pl.groupby("held_out"):
    w = g.pivot_table(index="person_id", columns="model", values="p").join(g.groupby("person_id").aki.first())
    for m in [c for c in ALL_MODELS if c != "TabPFN"]:
        dlt, p = delong(w.aki.values, w.TabPFN.values, w[m].values)
        lodo_p.append({"held_out": h, "comparator": m, "delta": dlt, "p": p})
t6.to_csv(RES / "table5_lodo.csv", index=False); pd.DataFrame(lodo_p).to_csv(RES / "table5_lodo_delong.csv", index=False)
S["lodo"] = t6.to_dict("records"); S["lodo_delong"] = lodo_p

# =================================================================================================================
# Review analyses (supplementary tables)
# =================================================================================================================
RV = {}
# (1) training-set size: paired differences TabPFN minus each comparator and minus the best comparator (post hoc)
pw = size.pivot_table(index=["test", "n_train", "rep"], columns="model", values="auc")
best_cmp = {(t, n): pw.loc[(t, n)][COMPARATORS].mean().idxmax() for t, n in pw.index.droplevel(2).unique()}
pd_rows = []
for (t, n), g in pw.groupby(level=[0, 1]):
    for c in COMPARATORS + ["best", "TabPFN_synthetic"]:
        cc = best_cmp[(t, n)] if c == "best" else c
        dd = (g["TabPFN"] - g[cc]) if c != "TabPFN_synthetic" else (g["TabPFN_synthetic"] - g["TabPFN"])
        pd_rows.append({"test": t, "n_train": n, "comparator": c, "best_is": cc if c == "best" else "",
                        "mean": dd.mean(), "q025": dd.quantile(.025), "q975": dd.quantile(.975), "min": dd.min(),
                        "share_pos": (dd > 0).mean(), "reps": len(dd)})
size_paired = pd.DataFrame(pd_rows); size_paired.to_csv(RES / "supp_size_paired.csv", index=False)
RV["size_paired"] = size_paired.to_dict("records")
slopes = (size_all.groupby(["test", "n_train", "model"]).cal_slope.median().unstack("model"))
slopes.to_csv(RES / "supp_size_slopes.csv"); RV["size_slopes"] = slopes.reset_index().to_dict("records")
RV["size_auc_all"] = (size_all.groupby(["test", "n_train", "model"]).auc.mean().unstack("model")
                      .reset_index().to_dict("records"))

# (2) simulation: paired differences with Monte Carlo SE; best comparator chosen post hoc per scenario
if sim is not None:
    sp = sim.pivot_table(index=["prev", "n_train", "rep"], columns="model", values="auc")
    sim_rows = []
    for (pv, n), g in sp.groupby(level=[0, 1]):
        bc = g[COMPARATORS].mean().idxmax()
        for c, cc in [("best comparator", bc), ("correctly specified LR", "LR_true"), ("LR", "LR")]:
            dd = (g["TabPFN"] - g[cc]).dropna()
            sim_rows.append({"prev": pv, "n_train": n, "comparator": c, "best_is": cc, "mean": dd.mean(),
                             "mcse": dd.std() / np.sqrt(len(dd)), "share_pos": (dd > 0).mean(), "reps": len(dd)})
    sim_paired = pd.DataFrame(sim_rows); sim_paired.to_csv(RES / "supp_sim_paired.csv", index=False)
    RV["sim_paired"] = sim_paired.to_dict("records")
    RV["sim_slope_small"] = sim[sim.n_train <= 500].groupby("model").cal_slope.median().to_dict()
    RV["sim_rmspe"] = sim.groupby("model").rmspe.mean().to_dict()
nl_f = RES / "sim_nl_raw.csv"
if nl_f.exists():
    nl = pd.read_csv(nl_f)
    tnl = (nl.groupby(["test", "n_train", "model"])
           .agg(auc=("auc", "mean"), auc_mcse=("auc", lambda s: s.std() / np.sqrt(len(s))), oracle=("oracle_auc", "mean"),
                slope=("cal_slope", "median"), rmspe=("rmspe", "mean"), intercept=("cal_intercept", "median"),
                reps=("auc", "size")).reset_index())
    tnl.to_csv(RES / "supp_sim_nonlinear.csv", index=False)
    npw = nl.pivot_table(index=["test", "n_train", "rep"], columns="model", values="auc")
    nlp = []
    for (t, n), g in npw.groupby(level=[0, 1]):
        bc = g[COMPARATORS].mean().idxmax(); dd = g["TabPFN"] - g[bc]
        nlp.append({"test": t, "n_train": n, "best_is": bc, "mean": dd.mean(), "mcse": dd.std() / np.sqrt(len(dd)),
                    "share_pos": (dd > 0).mean(), "reps": len(dd)})
    pd.DataFrame(nlp).to_csv(RES / "supp_sim_nonlinear_paired.csv", index=False)
    RV["sim_nl"] = tnl.to_dict("records"); RV["sim_nl_paired"] = nlp

# (3) Cohort B sensitivity analyses with DeLong tests; late AKI and stage >=2 on the main predictions
sens = pd.read_csv(RES / "b_sens.csv"); sp_ = pd.read_parquet(RES / "b_pred_sens.parquet")
sp_rows = []
for (an, t), g in sp_.groupby(["analysis", "test"]):
    w = g.pivot_table(index="person_id", columns="model", values="p").join(g.groupby("person_id").aki.first())
    for m in ["LR", "RF", "XGBoost"]:
        dlt, p = delong(w.aki.values, w.TabPFN.values, w[m].values)
        sp_rows.append({"analysis": an, "test": t, "comparator": m, "delta": dlt, "p": p})
sens = sens.merge(pd.DataFrame(sp_rows).rename(columns={"comparator": "model"}), on=["analysis", "test", "model"],
                  how="left")
ev_t = ev.merge(df[["person_id", "t_aki_h", "aki_stage"]].rename(columns={"aki_stage": "stg"}), on="person_id")
nw_t = nw.merge(df[["person_id", "t_aki_h", "aki_stage"]].rename(columns={"aki_stage": "stg"}), on="person_id")
late = []
for lab, (t, d) in {"AKI onset >48 h after ICU admission (earlier AKI excluded)": ("x", None),
                    "AKI stage 2–3 (stage 1 excluded)": ("y", None)}.items():
    for key, dd in [("eval", ev_t), ("NWICU", nw_t)]:
        keep = (dd.aki == 0) | ((dd.t_aki_h > 48) if t == "x" else (dd.stg >= 2))
        d2 = dd[keep]
        for m in MODELS:
            r = {"analysis": lab, "model": m, "test": key, "n_test": len(d2), "aki_test": int(d2.aki.sum()),
                 **cal_stats(d2.aki.values, d2[m].values)}
            if m != "TabPFN":
                r["delta"], r["p"] = delong(d2.aki.values, d2.TabPFN.values, d2[m].values)
            late.append(r)
sens = pd.concat([sens, pd.DataFrame(late)], ignore_index=True)
sens.to_csv(RES / "supp_sensitivity.csv", index=False); RV["sens"] = sens.to_dict("records")
RV["early_aki_share"] = float((df.aki == 1).sum() and (df.t_aki_h <= 48).sum() / (df.aki == 1).sum())

# (4) patients excluded for lack of creatinine after the landmark vs the analysed cohort
nocr = pd.read_csv(HERE / "data" / "cohort_b_nocr.csv")
ex_rows = []
for lab, d in [("Analysed cohort", df), ("No creatinine after the landmark", nocr)]:
    ex_rows.append({"group": lab, "n": len(d), "age": d.age.median(), "female": 1 - d.sex.mean(),
                    "creat_umol": (d.baseline_creatinine * 88.4).median(), "bun_mmol": (d.bun * 0.357).median(),
                    "icu_los_d": d.icu_los.median(), "icu_los_le1d": (d.icu_los <= 1).mean(),
                    "hosp_death": d.hosp_death.fillna(0).astype(float).mean(),
                    **{f"db_{db}": (d.dataset == db).mean() for db in DATASETS}})
pd.DataFrame(ex_rows).to_csv(RES / "supp_excluded_nocr.csv", index=False); RV["nocr"] = ex_rows

# (5) creatinine sampling frequency by database (main cohort)
extra = pd.read_csv(HERE / "data" / "cohort_b_extra.csv")
dfe = df.merge(extra[["person_id", "n_cr_pre", "mi_primary", "surgical", "cardiac_surgery"]], on="person_id", how="left")
obs_d = (dfe.icu_los.clip(upper=7) - 1).clip(lower=0.25)
dfe["cr_per_day_post"] = dfe.n_cr_post / obs_d
samp = (dfe.groupby("dataset").agg(n=("aki", "size"), aki=("aki", "mean"), n_cr_0_24=("n_cr_pre", "median"),
                                   n_cr_0_24_q1=("n_cr_pre", lambda s: s.quantile(.25)),
                                   n_cr_0_24_q3=("n_cr_pre", lambda s: s.quantile(.75)),
                                   cr_per_day=("cr_per_day_post", "median"),
                                   cr_per_day_q1=("cr_per_day_post", lambda s: s.quantile(.25)),
                                   cr_per_day_q3=("cr_per_day_post", lambda s: s.quantile(.75)),
                                   icu_los=("icu_los", "median"), mi_primary=("mi_primary", "mean"),
                                   surgical=("surgical", "mean"), cardiac_surgery=("cardiac_surgery", "mean"))
        .reindex(DATASETS).reset_index())
samp.to_csv(RES / "supp_sampling.csv", index=False); RV["sampling"] = samp.to_dict("records")

# (6) missing predictor values in Cohort B before the complete-case exclusion
mn, nb = flow_b["missing_n_by_db_before_exclusion"], flow_b["n_before_missing_exclusion_by_db"]
miss = pd.DataFrame(mn); miss.loc["n stays"] = pd.Series(nb)
miss.to_csv(RES / "supp_missing_b.csv"); RV["missing_b"] = {"n": nb, "missing": mn}

# (7) Cohort A: all model variants
RV["a_perf"] = a_perf.to_dict("records"); RV["a_cmp"] = a_cmp.to_dict("records")
interp = RES / "interp_importance.csv"
if interp.exists():
    RV["importance"] = pd.read_csv(interp).to_dict("records")
S["review"] = RV
json.dump(S, open(RES / "summary.json", "w"), indent=1, default=float)

# Figures are drawn at about their printed size (7.5 in wide, placed at 6.5 in) so that text stays legible.
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "legend.fontsize": 8.5})
W_IN = 7.5


def centred_bottom(fig, rows=2, hspace=0.85, wspace=0.6):
    """Two panels on top, one panel of the same size centred below."""
    gs = fig.add_gridspec(rows, 4, hspace=hspace, wspace=wspace)
    return [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]


# =================================================================================================================
# Figure 1: study design
# =================================================================================================================
fig, ax = plt.subplots(figsize=(10, 7.9)); ax.set_xlim(0, 13); ax.set_ylim(0, 7.5); ax.axis("off")


def box(x, y, w, h, text, fc, fs=11.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="0.3", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25,
            fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.3))


cb = S["cohort_b"]
box(0.2, 6.4, 4.0, 0.95, "Cohort A\nSingle-centre MI cohort", "#E8F1F8", fs=11, bold=True)
box(4.5, 6.4, 4.0, 0.95, "Cohort B\nMI in four ICU databases", "#E8F1F8", fs=11, bold=True)
box(8.8, 6.4, 4.0, 0.95, "Simulation\nSemi-synthetic MI-ICU data", "#E8F1F8", fs=11, bold=True)
box(0.2, 4.0, 4.0, 2.0, f"n={a_sum['n']}; AKI {a_sum['aki']} ({a_sum['aki'] / a_sum['n']:.1%})\n"
    f"{a_sum['n_features']} admission variables\n(vital signs, comorbidities,\nlaboratory values)\n"
    "KDIGO AKI during\nthe hospital stay", "white")
box(4.5, 4.0, 4.0, 2.0, f"n={th(cb['n'])}; AKI {th(cb['aki'])} ({cb['prev']:.1%})\n10 predictors from 0–24 h\n"
    "Landmark 24 h after\nICU admission\nKDIGO creatinine AKI to day 7\nMIMIC-III, MIMIC-IV, eICU-CRD\n"
    "External: NWICU", "white")
box(8.8, 4.0, 4.0, 2.0, "Parameters estimated on\nthe Cohort B training set\nn=100–10,000\nprevalence 5%, 10%, 20%\n"
    "20 replicates per scenario\ntest sets of 20,000\nwith known true risk", "white")
box(0.2, 1.7, 4.0, 1.9, "10× repeated 5-fold\ncross-validation\nTabPFN vs logistic regression,\nrandom forest, "
    "XGBoost\n(fixed and tuned settings)", "#FFF4E5")
box(4.5, 1.7, 4.0, 1.9, f"Training set {th(cb['split']['train']['n'])} →\nevaluation set {th(cb['split']['eval']['n'])}\n"
    f"External: NWICU (n={cb['by_db']['NWICU']['n']})\nTraining subsamples\nn=100–5,000 (20 each)\n"
    "Leave-one-database-out", "#FFF4E5")
box(8.8, 1.7, 4.0, 1.9, "Same models + correctly\nspecified LR on every\nsynthetic training set\nSecond simulation:\n"
    "thresholds, heavy tails,\ncovariate shift", "#FFF4E5")
box(0.2, 0.1, 12.6, 1.2, "Outcomes: AUC, PR-AUC, Brier score, calibration intercept and slope, net benefit,\n"
    "sensitivity, specificity and PPV at cut-offs fixed on the training data\n"
    "Cohort B and simulation: penalised logistic regression, tuned and default RF and XGBoost;\n"
    "TabPFN-2.5 without dataset-specific weight fitting or tuning", "#F2F2F2", fs=11)
for x in (2.2, 6.5, 10.8):
    arrow(x, 6.35, x, 6.05); arrow(x, 3.95, x, 3.65); arrow(x, 1.65, x, 1.35)
plt.savefig(FIG / "figure1_study_design.png", dpi=300, bbox_inches="tight"); plt.close()

# =================================================================================================================
# Figure 2: ROC curves; Figure 3: calibration and decision curves
# =================================================================================================================
panels = [("a", f"Cohort A, cross-validated\nn={a_sum['n']}; AKI {a_sum['aki']}", a_pred),
          ("b", f"Cohort B evaluation set\nn={th(len(ev))}; AKI {th(ev.aki.sum())}", ev),
          ("c", f"External validation (NWICU)\nn={len(nw)}; AKI {nw.aki.sum()}", nw)]
fig = plt.figure(figsize=(W_IN, 9.0))
for ax, (letter, title, d) in zip(centred_bottom(fig), panels):
    for m in MODELS:
        fpr, tpr, _ = roc_curve(d.aki, d[m])
        r = t2[(t2.model == m) & (t2.cohort == ("A" if letter == "a" else "B"))
               & (t2.test == ("10×5-fold CV" if letter == "a" else
                              TESTS["eval" if letter == "b" else "NWICU"][0]))].iloc[0]
        st = ""
        if m != "TabPFN":
            st = " " + STAR(delong(d.aki.values, d["TabPFN"].values, d[m].values)[1])
        ax.plot(fpr, tpr, color=COLORS[m], lw=2.2 if m == "TabPFN" else 1.4, ls="-" if m == "TabPFN" else "--",
                label=f"{MODEL_LABEL[m]}: {r.auc:.2f} ({r.auc_lo:.2f}–{r.auc_hi:.2f}){st}")
    ax.plot([0, 1], [0, 1], ":", color="0.5"); ax.set_aspect("equal")
    ax.set_title(f"({letter}) {title}", loc="left")
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
    ax.legend(title="AUC (95% CI)", fontsize=7.5, title_fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              frameon=False)
plt.savefig(FIG / "figure2_roc.png", dpi=300, bbox_inches="tight"); plt.close()

fig = plt.figure(figsize=(W_IN, 9.0))
axs = centred_bottom(fig)
for ax, (letter, title, d) in zip(axs[:2], [("a", "Calibration\nCohort B evaluation set", ev),
                                             ("b", "Calibration\nExternal validation (NWICU)", nw)]):
    for m in MODELS:
        o, p = calibration_curve(d.aki, d[m], n_bins=10, strategy="quantile")
        cs = cal_stats(d.aki, d[m])
        ax.plot(p, o, marker=MARKERS[m], color=COLORS[m], lw=1.4, ms=4,
                label=f"{MODEL_LABEL[m]} ({cs['cal_slope']:.2f}; {cs['cal_intercept']:+.2f})".replace("-", "−"))
    ax.plot([0, 0.8], [0, 0.8], ":", color="0.5"); ax.set_xlim(0, 0.8); ax.set_ylim(0, 0.8); ax.set_aspect("equal")
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Observed AKI proportion")
    ax.set_title(f"({letter}) {title}", loc="left")
    ax.legend(title="Model (slope; intercept)", fontsize=7.5, title_fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), frameon=False)
PT = np.round(np.arange(0.05, 0.51, 0.01), 2)
ax = axs[2]; y = ev.aki.values
ax.plot(PT, [y.mean() - (1 - y.mean()) * pt / (1 - pt) for pt in PT], color="0.6", lw=1.2, label="Treat all")
ax.axhline(0, color="0.3", lw=1, label="Treat none")
dca = {"threshold": PT}
for m in MODELS:
    nb = [net_benefit(y, ev[m].values, pt) for pt in PT]; dca[m] = nb
    ax.plot(PT, nb, color=COLORS[m], lw=2.2 if m == "TabPFN" else 1.4, ls="-" if m == "TabPFN" else "--",
            label=MODEL_LABEL[m])
pd.DataFrame(dca).to_csv(RES / "table_dca.csv", index=False)
S_dca = pd.DataFrame(dca).set_index("threshold").loc[[0.1, 0.2, 0.3]].round(4).to_dict("index")
ax.set_ylim(-0.02, 0.2); ax.set_xlabel("Threshold probability"); ax.set_ylabel("Net benefit")
ax.set_title("(c) Decision curves\nCohort B evaluation set", loc="left"); ax.legend(fontsize=7.5, frameon=False)
plt.savefig(FIG / "figure3_calibration_dca.png", dpi=300, bbox_inches="tight"); plt.close()

# =================================================================================================================
# Figure 4: training-set size (real data), panels stacked so that the size axis can use the full width
# =================================================================================================================
fig, axs = plt.subplots(3, 1, figsize=(W_IN, 9.2))
xs = sorted(size_all.n_train.unique())
for ax, (key, metric, ylab, letter) in zip(axs, [("eval", "auc", "AUC", "a"), ("NWICU", "auc", "AUC", "b"),
                                                  ("eval", "cal_slope", "Calibration slope\n(log scale)", "c")]):
    for j, m in enumerate(MODELS):
        sub = size_all[(size_all.test == key) & (size_all.model == m)]
        xx = np.array([xs.index(n) for n in sub.n_train]) + (j - 1.5) * 0.12
        ax.scatter(xx, sub[metric], s=7, alpha=0.35, color=COLORS[m], marker=MARKERS[m])
        agg = sub.groupby("n_train")[metric].agg("mean" if metric == "auc" else "median")
        ax.plot([xs.index(n) + (j - 1.5) * 0.12 for n in agg.index], agg.values, color=COLORS[m], marker=MARKERS[m],
                ms=5, lw=2.2 if m == "TabPFN" else 1.4, label=MODEL_LABEL[m])
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([f"{th(n)}\n({th(size_all[size_all.n_train == n].events_train.dropna().mean() if n != xs[-1] else trcv.aki.sum())})"
                        for n in xs], fontsize=9)
    ax.set_xlabel("Training patients (AKI events)"); ax.set_ylabel(ylab)
    if metric == "cal_slope":
        ax.set_yscale("log"); ax.axhline(1, ls=":", color="0.4"); ax.set_ylim(0.08, 6)
        ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
    ax.set_title(f"({letter}) " + {"a": "Discrimination, evaluation set", "b": "Discrimination, external validation (NWICU)",
                                   "c": "Calibration slope, evaluation set"}[letter], loc="left")
axs[0].legend(loc="lower right", ncol=2, frameon=False)
plt.tight_layout(h_pad=1.2); plt.savefig(FIG / "figure4_training_size.png", dpi=300); plt.close()

# =================================================================================================================
# Figure 6: simulation (rows: prevalence; columns: AUC and rMSPE)
# =================================================================================================================
if sim is not None:
    fig, axs = plt.subplots(3, 2, figsize=(W_IN, 9.2), sharex=True)
    sx = sorted(sim.n_train.unique())
    for r, prev in enumerate([0.05, 0.10, 0.20]):
        for c, (metric, ylab) in enumerate([("auc", "AUC"), ("rmspe", "rMSPE vs true risk")]):
            ax = axs[r, c]
            for j, m in enumerate(MODELS):
                sub = sim[(sim.prev == prev) & (sim.model == m)]
                xx = np.array([sx.index(n) for n in sub.n_train]) + (j - 1.5) * 0.12
                ax.scatter(xx, sub[metric], s=5, alpha=0.3, color=COLORS[m], marker=MARKERS[m])
                agg = sub.groupby("n_train")[metric].mean()
                ax.plot([sx.index(n) + (j - 1.5) * 0.12 for n in agg.index], agg.values, color=COLORS[m],
                        marker=MARKERS[m], ms=4, lw=2.2 if m == "TabPFN" else 1.4, label=MODEL_LABEL[m])
            if metric == "auc":
                ax.axhline(sim[sim.prev == prev].oracle_auc.mean(), ls=":", color="0.3", label="True model")
            ax.set_ylabel(ylab)
            ax.set_title(f"({'abcdef'[r * 2 + c]}) {ylab.split(' ')[0]}, prevalence {prev:.0%}", loc="left")
            if r == 2:
                ax.set_xticks(range(len(sx))); ax.set_xticklabels([th(n) for n in sx], fontsize=8.5, rotation=35,
                                                                  ha="right", rotation_mode="anchor")
                ax.set_xlabel("Training patients")
    axs[0, 0].legend(loc="lower right", fontsize=7.5, frameon=False)
    plt.tight_layout(h_pad=1.0); plt.savefig(FIG / "figure6_simulation.png", dpi=300); plt.close()

# =================================================================================================================
# Figure 5: leave-one-database-out validation and synthetic-to-real transfer (stacked)
# =================================================================================================================
fig, axs = plt.subplots(2, 1, figsize=(W_IN, 9.0), gridspec_kw={"height_ratios": [1.35, 1]})
ax = axs[0]; ylabels = []
for i, h in enumerate(DATASETS):
    for j, m in enumerate(MODELS):
        r = t6[(t6.held_out == h) & (t6.model == m)].iloc[0]; yy = i * 5 + j
        ax.errorbar(r.auc, yy, xerr=[[r.auc - r.auc_lo], [r.auc_hi - r.auc]], fmt=MARKERS[m], color=COLORS[m],
                    ms=5, capsize=2, label=MODEL_LABEL[m] if i == 0 else None)
        if m != "TabPFN":
            pv = [x["p"] for x in lodo_p if x["held_out"] == h and x["comparator"] == m][0]
            ax.text(r.auc_hi + 0.003, yy, STAR(pv), va="center", fontsize=8.5, color=COLORS[m])
    ylabels.append((i * 5 + 1.5, f"{h}\n(n={th(r.n_test)}; AKI {th(r.aki_test)})"))
ax.set_yticks([a for a, _ in ylabels]); ax.set_yticklabels([b for _, b in ylabels]); ax.invert_yaxis()
ax.set_xlabel("AUC (95% CI); stars: DeLong test vs TabPFN")
ax.set_title("(a) Leave-one-database-out validation (left-out database)", loc="left")
ax.legend(loc="lower left", fontsize=8, frameon=False)
if sim is not None:
    ax = axs[1]
    real = {m: t2[(t2.cohort == "B") & (t2.test == TESTS["eval"][0]) & (t2.model == m)].auc.iloc[0] for m in MODELS}
    for j, m in enumerate(MODELS):
        agg = sim[(sim.model == m)].groupby("n_train").auc_real.mean()
        ax.plot(range(len(agg)), agg.values, marker=MARKERS[m], color=COLORS[m], ms=5, lw=2.2 if m == "TabPFN" else 1.4,
                label=f"{MODEL_LABEL[m]} (real training data: {real[m]:.3f})")
    ax.set_xticks(range(len(sx))); ax.set_xticklabels([th(n) for n in sx], fontsize=9)
    ax.set_xlabel("Synthetic training patients"); ax.set_ylabel("AUC on the real\nevaluation set")
    ax.set_title("(b) Trained on synthetic, tested on real data", loc="left")
    ax.legend(fontsize=8, frameon=False)
plt.tight_layout(h_pad=1.5); plt.savefig(FIG / "figure5_validation.png", dpi=300); plt.close()
S["dca"] = S_dca
json.dump(S, open(RES / "summary.json", "w"), indent=1, default=float)
print("tables and figures written")

# =================================================================================================================
# Supplementary figures (review): paired AUC differences by training-set size; global explanations
# =================================================================================================================
fig, axs = plt.subplots(2, 1, figsize=(W_IN, 7.5), sharex=True)
for ax, (t, title) in zip(axs, [("eval", "(a) Evaluation set"), ("NWICU", "(b) External validation (NWICU)")]):
    for j, c in enumerate(["LR", "RF", "XGBoost", "best"]):
        for i, n in enumerate(sizes_sub := sorted(size.n_train.unique())):
            g = pw.loc[(t, n)]
            cc = best_cmp[(t, n)] if c == "best" else c
            dd = (g["TabPFN"] - g[cc]).values
            x = i + (j - 1.5) * 0.18
            ax.scatter(np.full(len(dd), x) + np.random.default_rng(i * 10 + j).uniform(-0.04, 0.04, len(dd)), dd, s=8,
                       alpha=0.45, color=COLORS.get(c, "black"), marker=MARKERS.get(c, "o"))
            ax.plot([x - 0.07, x + 0.07], [np.median(dd)] * 2, color=COLORS.get(c, "black"), lw=2.2,
                    label=(MODEL_LABEL.get(c, "Best comparator (chosen post hoc)") if i == 0 else None))
    ax.axhline(0, ls=":", color="0.3")
    ax.set_ylabel("AUC difference\n(TabPFN − comparator)"); ax.set_title(title, loc="left")
axs[1].set_xticks(range(len(sizes_sub))); axs[1].set_xticklabels([th(n) for n in sizes_sub])
axs[1].set_xlabel("Training patients (20 subsamples per size)")
axs[0].legend(loc="upper right", fontsize=7.5, frameon=False, ncol=2)
plt.tight_layout(); plt.savefig(FIG / "supp_size_paired.png", dpi=300); plt.close()

if interp.exists():
    imp = pd.read_csv(RES / "interp_importance.csv"); pdp = pd.read_csv(RES / "interp_pdp.csv")
    IM = ["LR", "XGBoost", "TabPFN"]
    order_f = imp[imp.model == "TabPFN"].sort_values("auc_drop").feature.tolist()
    fig = plt.figure(figsize=(W_IN, 9.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.3, 1, 1, 1], hspace=0.75, wspace=0.45)
    ax = fig.add_subplot(gs[0, :])
    for j, m in enumerate(IM):
        g = imp[imp.model == m].set_index("feature").loc[order_f]
        yy = np.arange(len(order_f)) + (j - 1) * 0.22
        ax.errorbar(g.auc_drop, yy, xerr=g.sd, fmt=MARKERS[m], color=COLORS[m], ms=4, capsize=2, label=MODEL_LABEL[m])
    ax.set_yticks(range(len(order_f))); ax.set_yticklabels([LAB.get(f, "Male sex").split(",")[0] for f in order_f],
                                                          fontsize=8)
    ax.axvline(0, ls=":", color="0.4"); ax.set_xlabel("Decrease in AUC when the predictor is permuted (mean ± SD)")
    ax.set_title("(a) Permutation importance, evaluation set", loc="left"); ax.legend(fontsize=8, frameon=False)
    for k, f in enumerate([f for f in FEATURES if f != "sex"]):
        ax = fig.add_subplot(gs[1 + k // 3, k % 3])
        for m in IM:
            g = pdp[(pdp.model == m) & (pdp.feature == f)]
            ax.plot(g.x * SI.get(f, 1), g.risk, color=COLORS[m], lw=2 if m == "TabPFN" else 1.3,
                    ls="-" if m == "TabPFN" else "--")
        ax.set_title(f"({'bcdefghij'[k]}) " + LAB[f].split(",")[0].replace("BUN-to-creatinine ratio (conventional units)", "BUN/creatinine ratio"),
                     loc="left", fontsize=8.5)
        ax.set_xlabel(LAB[f].split(", ")[-1] if "," in LAB[f] else "", fontsize=8); ax.tick_params(labelsize=7.5)
        if k % 3 == 0:
            ax.set_ylabel("Mean predicted risk", fontsize=8)
    plt.savefig(FIG / "supp_interpretability.png", dpi=300, bbox_inches="tight"); plt.close()
print("review figures written")
