"""
Cohort B: patients with acute myocardial infarction (MI) in four open ICU databases harmonised with reprodICU.

Definitions are identical to Cohort B of the local-LLM paper (build_reprodicu_landmark_cohort.py), restricted to
hospital stays with an acute MI code, with NWICU added as a fourth database:
  Population   hospital stay with ICD-9 410.x or ICD-10 I21.x/I22.x
  Landmark     24 h after ICU admission; predictors from 0-24 h only
  Predictors   age, sex, median and first serum creatinine, median BUN, sodium, potassium, chloride, bicarbonate,
               BUN-to-creatinine ratio (conventional units)
  Reference    lowest serum creatinine 0-24 h
  Outcome      AKI (KDIGO creatinine criteria) >24 h to day 7: creatinine >=1.5 x reference, or a rise >=0.3 mg/dl
               above the lowest value in the preceding 48 h
  Exclusions   (in this order) MIMIC-III MetaVision/mixed stays (same hospital and period as MIMIC-IV); age <18 or
               >100 years; CKD stage 5 / ESKD / dialysis dependence; missing predictor in 0-24 h; no serum creatinine
               after the landmark; AKI criteria already met within 0-24 h; implausible creatinine (<=0.1 or >15 mg/dl);
               all but the first eligible ICU stay of each patient.
NWICU: reprodICU does not map bicarbonate; total CO2 (itemid 100013) is taken from the raw NWICU laboratory table
(median 0-24 h, as for the other laboratory values); timing is checked against reprodICU sodium (itemid 100010).
Output: data/cohort_b.csv (one row per patient), results/cohort_b_flow.json
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

HERE = Path(__file__).resolve().parent
# reprodICU output folder and raw NWICU v0.1.0 download (PhysioNet credentialed access)
P = Path(os.environ.get("REPRODICU_DIR", Path.home() / "reprodICU_output" / "reprodICU"))
NWICU = Path(os.environ.get("NWICU_DIR", Path.home() / "Downloads" / "nwicu-0.1.0"))
H = 3600
L = 24 * H
END = 7 * 24 * H
flow = []


def step(label, n):
    flow.append({"step": label, "n": int(n)})
    print(f"{label}: {n:,}", flush=True)


# --- stays, MI diagnosis, exclusions ----------------------------------------------------------------------------
pi = pl.read_parquet(P / "patient_information.parquet").select(
    "Global Person ID", "Global Hospital Stay ID", "Global ICU Stay ID", "Hospital Stay ID", "ICU Stay ID",
    "Source Dataset", "Source Dataset Version",
    pl.col("Time Relative to First ICU Admission (seconds)").alias("t_first"),
    pl.col("Admission Age (years)").alias("age"), pl.col("Gender").alias("sex"),
    pl.col("ICU Length of Stay (days)").alias("icu_los"), pl.col("Mortality in ICU").alias("icu_death"),
    pl.col("Mortality in Hospital").alias("hosp_death"))
step("ICU stays in reprodICU", len(pi))

dx = pl.scan_parquet(P / "diagnoses.parquet").with_columns(
    pl.col("Diagnosis ICD-9 Code").str.replace_all(r"\.", "").alias("icd9"),
    pl.col("Diagnosis ICD-10 Code").str.replace_all(r"\.", "").alias("icd10"))
mi = (dx.filter(pl.col("icd9").str.starts_with("410") | pl.col("icd10").str.contains(r"^I2[12]"))
      .select("Global Hospital Stay ID").unique().collect().to_series())
pi = pi.filter(pl.col("Global Hospital Stay ID").is_in(mi.implode()))
step("ICU stays during a hospital stay with acute MI", len(pi))

pi = pi.filter(~((pl.col("Source Dataset") == "MIMIC-III") & (pl.col("Source Dataset Version") != "v1.4 (CareVue)")))
step("after excluding MIMIC-III MetaVision/mixed stays (overlap with MIMIC-IV)", len(pi))
pi = pi.filter((pl.col("age") >= 18) & (pl.col("age") <= 100))
step("after excluding age <18 or >100 years", len(pi))
ckd5 = (dx.filter(pl.col("icd9").str.contains(r"^(5855|5856|V4511)")
                  | pl.col("icd10").str.contains(r"^(N185|N186|Z992)")
                  | pl.col("Diagnosis Description").str.to_lowercase().str.contains(
                      "end stage renal|esrd|stage 5 chronic kidney"))
        .select("Global Hospital Stay ID").unique().collect().to_series())
pi = pi.filter(~pl.col("Global Hospital Stay ID").is_in(ckd5.implode()))
step("after excluding CKD stage 5, end-stage kidney disease or dialysis dependence", len(pi))

# --- laboratory values 0-7 days -----------------------------------------------------------------------------------
cols = {"Creatinine": "creatinine", "Urea nitrogen": "bun", "Sodium": "sodium", "Potassium": "potassium",
        "Chloride": "chloride", "Bicarbonate": "bicarbonate"}
ex = [pl.col("Global ICU Stay ID"), pl.col("Time Relative to Admission (seconds)").alias("t")]
for c, s in cols.items():
    v = pl.col(c).struct.field("value")
    ex.append((pl.when(pl.col(c).struct.field("system") == "Serum or Plasma").then(v) if c == "Creatinine" else v)
              .alias(s))
ids = pi.select("Global ICU Stay ID")
labs = (pl.scan_parquet(P / "timeseries_labs.parquet").select(ex)
        .filter((pl.col("t") >= 0) & (pl.col("t") <= END))
        .join(ids.lazy(), on="Global ICU Stay ID", how="semi").collect())
pre = labs.filter(pl.col("t") <= L).sort("Global ICU Stay ID", "t")
feat = pre.group_by("Global ICU Stay ID").agg(
    pl.col("creatinine").drop_nulls().median().alias("baseline_creatinine"),
    pl.col("creatinine").drop_nulls().first().alias("admit_creatinine"),
    *[pl.col(s).drop_nulls().median().alias(s) for s in ["bun", "sodium", "potassium", "chloride", "bicarbonate"]])

# --- NWICU bicarbonate from the raw laboratory table ------------------------------------------------------------
nw = pi.filter(pl.col("Source Dataset") == "NWICU").select(
    "Global ICU Stay ID", pl.col("Hospital Stay ID").cast(pl.Int64).alias("hadm_id"),
    pl.col("ICU Stay ID").cast(pl.Int64).alias("stay_id"))
nw_icu = pl.read_csv(NWICU / "nw_icu" / "icustays.csv.gz", columns=["stay_id", "intime"], try_parse_dates=True)
nw_labs = (pl.scan_csv(NWICU / "nw_hosp" / "labevents.csv.gz", infer_schema_length=0)
           .filter(pl.col("itemid").is_in(["100010", "100013"]))
           .select(pl.col("hadm_id").cast(pl.Int64), "itemid", pl.col("charttime").str.to_datetime(),
                   pl.col("valuenum").cast(pl.Float64, strict=False))
           .collect()
           .join(nw.join(nw_icu, on="stay_id"), on="hadm_id")
           .with_columns(((pl.col("charttime") - pl.col("intime")).dt.total_seconds()).alias("t"))
           .filter(pl.col("t").is_between(0, L) & pl.col("valuenum").is_between(1, 200))
           .group_by("Global ICU Stay ID", "itemid").agg(pl.col("valuenum").median())
           .pivot(on="itemid", index="Global ICU Stay ID", values="valuenum"))
chk = feat.join(nw_labs, on="Global ICU Stay ID").drop_nulls(["sodium", "100010"])
nw_check = float((chk["sodium"] - chk["100010"]).abs().le(0.5).mean()) if chk.height else float("nan")
print(f"NWICU check: raw sodium (itemid 100010) equals reprodICU sodium in {nw_check:.1%} of {chk.height} stays")
feat = (feat.join(nw_labs.select("Global ICU Stay ID", pl.col("100013").alias("bic_nw")), on="Global ICU Stay ID",
                  how="left")
        .with_columns(pl.coalesce("bicarbonate", "bic_nw").alias("bicarbonate")).drop("bic_nw"))

d = pi.join(feat, on="Global ICU Stay ID", how="inner")
FEATS = ["age", "sex", "baseline_creatinine", "admit_creatinine", "bun", "sodium", "potassium", "chloride",
         "bicarbonate"]
miss_by_db = (pi.join(feat, on="Global ICU Stay ID", how="left").to_pandas()
              .groupby("Source Dataset")[FEATS[2:]].apply(lambda g: g.isna().mean().round(3)))
print("Missing predictor values 0-24 h by database (before exclusion):\n", miss_by_db.to_string())
d = d.drop_nulls(subset=FEATS)
step("after excluding stays with a missing predictor in the first 24 h", len(d))

# --- creatinine series: AKI before and after the landmark --------------------------------------------------------
cr = (labs.filter(pl.col("creatinine").is_not_null())
      .join(d.select("Global ICU Stay ID"), on="Global ICU Stay ID", how="semi")
      .select("Global ICU Stay ID", "t", "creatinine").sort("Global ICU Stay ID", "t").to_pandas())
res = {}
for sid, g in cr.groupby("Global ICU Stay ID", sort=False):
    t, c = g["t"].to_numpy(), g["creatinine"].to_numpy()
    pre_m = t <= L
    if not pre_m.any():
        continue
    ref = c[pre_m].min()
    rise = np.array([c[j] - c[(t >= t[j] - 48 * H) & (t < t[j])].min() if ((t >= t[j] - 48 * H) & (t < t[j])).any()
                     else 0.0 for j in range(len(t))])
    crit = (rise >= 0.3) | (c >= 1.5 * ref)
    post = t > L
    peak = float(c[post].max()) if post.any() else None
    stage = 0
    if post.any() and crit[post].any():
        ratio = peak / ref
        stage = 3 if (ratio >= 3 or (peak >= 4.0 and peak - ref >= 0.5)) else 2 if ratio >= 2 else 1
    res[sid] = {"ref_creatinine": ref, "aki_pre": bool(crit[pre_m].any()), "n_cr_post": int(post.sum()),
                "aki": int(crit[post].any()) if post.any() else None, "aki_stage": stage, "peak_creatinine": peak,
                "t_aki_h": float(t[post][crit[post]][0] / H) if post.any() and crit[post].any() else None}
r = pd.DataFrame.from_dict(res, orient="index").rename_axis("Global ICU Stay ID").reset_index()
df = d.to_pandas().merge(r, on="Global ICU Stay ID", how="inner")
df_all = df.copy()                                            # for the sensitivity analysis (no creatinine after 24 h)
df = df[df["n_cr_post"] > 0]
step("after excluding stays without serum creatinine after the landmark", len(df))
df = df[~df["aki_pre"]]
step("after excluding stays meeting AKI criteria within the first 24 h", len(df))
cc = ["baseline_creatinine", "admit_creatinine", "ref_creatinine"]
df = df[df[cc].gt(0.1).all(axis=1) & df[cc].le(15).all(axis=1)]
step("after excluding implausible creatinine values", len(df))
df = df.sort_values(["Global Person ID", "t_first"]).groupby("Global Person ID", as_index=False).head(1)
step("after keeping the first eligible ICU stay per patient", len(df))

df["sex"] = df["sex"].astype(str).str.lower().str.startswith("m").astype(int)
df["bun_creat_ratio"] = df["bun"] / df["baseline_creatinine"]
df["aki"] = df["aki"].astype(int)
df = df.rename(columns={"Source Dataset": "dataset", "Global ICU Stay ID": "icu_stay_id",
                        "Global Person ID": "person_id"})
keep = ["person_id", "icu_stay_id", "dataset", "age", "sex", "baseline_creatinine", "admit_creatinine", "bun",
        "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate", "ref_creatinine", "peak_creatinine",
        "aki", "aki_stage", "t_aki_h", "n_cr_post", "icu_los", "icu_death", "hosp_death"]
df[keep].to_csv(HERE / "data" / "cohort_b.csv", index=False)

# --- reviewer revision: extra descriptors and sensitivity cohorts (cohort_b.csv itself is unchanged) ------------------
# (a) stays excluded only because no creatinine was measured after the landmark: counted as "no AKI" in a sensitivity
#     analysis; same remaining exclusions; one stay per patient; patients already in the main cohort are not added
nocr = df_all[(df_all["n_cr_post"] == 0) & ~df_all["aki_pre"]]
nocr = nocr[nocr[["baseline_creatinine", "admit_creatinine", "ref_creatinine"]].gt(0.1).all(axis=1)
            & nocr[["baseline_creatinine", "admit_creatinine", "ref_creatinine"]].le(15).all(axis=1)]
nocr = nocr[~nocr["Global Person ID"].isin(df["person_id"])]
nocr = nocr.sort_values(["Global Person ID", "t_first"]).groupby("Global Person ID", as_index=False).head(1)
nocr["sex"] = nocr["sex"].astype(str).str.lower().str.startswith("m").astype(int)
nocr["bun_creat_ratio"] = nocr["bun"] / nocr["baseline_creatinine"]
nocr["aki"], nocr["aki_stage"] = 0, 0
nocr = nocr.rename(columns={"Source Dataset": "dataset", "Global ICU Stay ID": "icu_stay_id",
                            "Global Person ID": "person_id"})
nocr[keep].to_csv(HERE / "data" / "cohort_b_nocr.csv", index=False)
print(f"sensitivity: {len(nocr):,} patients without creatinine after the landmark (counted as no AKI)")

# (b) MI as primary diagnosis, cardiac or other surgery, creatinine sampling frequency
stays = pd.concat([df[["person_id", "icu_stay_id"]], nocr[["person_id", "icu_stay_id"]]])
sid = pl.Series(stays.icu_stay_id.astype(str).tolist())
pix = (pl.read_parquet(P / "patient_information.parquet")
       .filter(pl.col("Global ICU Stay ID").is_in(sid.implode()))
       .select(pl.col("Global ICU Stay ID").alias("icu_stay_id"), "Admission Type", "Admission Origin", "Specialty",
               "Admission Diagnosis (APACHE)", "Unit Type").to_pandas())
surg = (pix["Admission Type"].astype(str).eq("Surgical")
        | pix["Specialty"].fillna("").str.contains("Surgery")
        | pix["Admission Diagnosis (APACHE)"].fillna("").str.startswith("Post-Operative")
        | pix["Admission Origin"].astype(str).isin(["Operating Room", "Recovery Room"]))
pix["surgical"] = surg.astype(int)
pix["cardiac_surgery"] = (pix["Specialty"].fillna("").eq("Cardiac Surgery")
                          | pix["Admission Diagnosis (APACHE)"].fillna("").str.contains(
                              "Post-Operative - Cardiovascular")).astype(int)
prio = (dx.filter(pl.col("icd9").str.starts_with("410") | pl.col("icd10").str.contains(r"^I2[12]"))
        .join(pl.scan_parquet(P / "patient_information.parquet").select("Global Hospital Stay ID", "Global ICU Stay ID"),
              on="Global Hospital Stay ID")
        .filter(pl.col("Global ICU Stay ID_right").is_in(sid.implode()))
        .group_by("Global ICU Stay ID_right").agg(pl.col("Diagnosis Priority").min().alias("mi_priority"))
        .rename({"Global ICU Stay ID_right": "icu_stay_id"}).collect().to_pandas())
ncr = (cr.assign(pre=cr["t"] <= L).groupby("Global ICU Stay ID")["pre"].agg(["sum", "size"])
       .rename(columns={"sum": "n_cr_pre"}).reset_index().rename(columns={"Global ICU Stay ID": "icu_stay_id"}))
ncr["n_cr_post_all"] = ncr["size"] - ncr["n_cr_pre"]
extra = (stays.merge(pix[["icu_stay_id", "surgical", "cardiac_surgery"]], on="icu_stay_id", how="left")
         .merge(prio, on="icu_stay_id", how="left").merge(ncr[["icu_stay_id", "n_cr_pre"]], on="icu_stay_id", how="left"))
extra["mi_primary"] = (extra["mi_priority"] == 1).astype(int)
extra.to_csv(HERE / "data" / "cohort_b_extra.csv", index=False)
print(extra.merge(pd.concat([df[["person_id", "dataset"]], nocr[["person_id", "dataset"]]]), on="person_id")
      .groupby("dataset")[["surgical", "cardiac_surgery", "mi_primary"]].mean().round(3))
by = df.groupby("dataset")["aki"].agg(["size", "sum", "mean"])
print(by)
print(f"AKI after the landmark: {df.aki.sum():,} of {len(df):,} ({df.aki.mean():.1%})")
summ = {"flow": flow, "n": int(len(df)), "aki": int(df.aki.sum()), "prevalence": float(df.aki.mean()),
        "by_dataset": {k: {"n": int(v["size"]), "aki": int(v["sum"])} for k, v in by.iterrows()},
        "stage": df.loc[df.aki == 1, "aki_stage"].value_counts().sort_index().to_dict(),
        "n_cr_post_median": float(df.n_cr_post.median()), "n_cr_post_iqr": df.n_cr_post.quantile([.25, .75]).tolist(),
        "t_aki_median_h": float(df.t_aki_h.median()), "nwicu_sodium_check": nw_check,
        "missing_by_db_before_exclusion": miss_by_db.to_dict(),
        "missing_n_by_db_before_exclusion": (pi.join(feat, on="Global ICU Stay ID", how="left").to_pandas()
                                             .groupby("Source Dataset")[FEATS[2:]].apply(lambda g: g.isna().sum())
                                             .to_dict()),
        "n_before_missing_exclusion_by_db": pi.to_pandas()["Source Dataset"].value_counts().to_dict(),
        "nocr_n": int(len(nocr))}
json.dump(summ, open(HERE / "results" / "cohort_b_flow.json", "w"), indent=2, default=str)
print("Saved data/cohort_b.csv")
