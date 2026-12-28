# TabPFN versus conventional machine learning for predicting acute kidney injury after myocardial infarction

Analysis code for:

> Zeiß N, Füller D, Safi W, Sasko B, Ritter O, Patschan D, Marahrens B. *Tabular Foundation Model versus Conventional
> Machine Learning for Predicting Acute Kidney Injury after Myocardial Infarction across Training-Set Sizes: A
> Multicohort and Simulation Study.* European Heart Journal – Digital Health (submitted).

The tabular foundation model TabPFN-2.5, used without dataset-specific weight fitting or hyperparameter tuning, was
compared with penalised logistic regression (cross-validated penalty, complexity scaled to the number of events) and
tuned and default random forest and XGBoost for predicting acute kidney injury (AKI) after myocardial infarction (MI)
in three settings:

* **Cohort A**: a single-centre hospital cohort (University Hospital Brandenburg an der Havel; 39 admission variables; 10 × 5-fold
  cross-validation);
* **Cohort B**: patients with MI in four ICU databases harmonised with [reprodICU](https://github.com/CUB-CORR/reprodICU)
  (MIMIC-III, MIMIC-IV, eICU-CRD for development; NWICU as external hospital), with training sets of 100 to 9,577
  patients and leave-one-database-out validation;
* two **semi-synthetic simulations** with known true risk: a main simulation (training sizes 100–10,000; AKI prevalence
  5%, 10%, 20%; including a correctly specified logistic regression as reference) and a second simulation with
  threshold effects, heavy-tailed predictors and covariate shift.

All analyses ran on one workstation with an 8-GB consumer GPU. No patient data were sent to external services.

## Data are not included

* **Cohort A** cannot be shared publicly (ethics committee of the State of Brandenburg; German data protection law).
  Deidentified data are available from the corresponding author on reasonable request, subject to approval.
* **Cohort B** is derived from MIMIC-III v1.4, MIMIC-IV v3.1, eICU-CRD v2.0 and NWICU v0.1.0, available to
  credentialed users on [PhysioNet](https://physionet.org). The derived cohort (predictors, outcomes, database and data
  split of each patient) has been submitted to PhysioNet for release under the PhysioNet Credentialed Health Data
  License; the link will be added here once it is published.

The repository contains code only; `.gitignore` excludes data, results and figures.

## Scripts

| Script | Content | Manuscript |
|---|---|---|
| `common.py` | Predictors, models (penalised logistic regression with event-scaled complexity, tuned and default random forest and XGBoost, TabPFN default and synthetic-only checkpoints), metrics, DeLong tests | – |
| `01_build_cohort_b.py` | Cohort B: MI codes, 24-hour landmark, KDIGO creatinine AKI to day 7, exclusions, one ICU stay per patient | Methods; Suppl. Table S1 |
| `02_cohort_b.py` | Cohort B: full training set, evaluation set and NWICU (`main`), training-set size (`size`), leave-one-database-out (`lodo`), sensitivity analyses (`sens`) | Tables 2–4; Figures 2–5; Suppl. Tables S8–S12 |
| `03_simulation.py` | Simulations (ADEMP): main (7 sizes × 3 prevalences × 20 replicates, incl. correctly specified LR) and second simulation with threshold effects, heavy tails and covariate shift (`nonlinear`) | Table 5; Figures 5b, 6; Suppl. Tables S14–S17 |
| `04_cohort_a.py` | Cohort A: recoding, Table 1, repeated cross-validation with per-repetition DeLong inference, sensitivity models | Tables 1–2; Figure 2a; Suppl. Table S8 |
| `04b_cohort_a_histograms.py` | Cohort A histograms (visual assessment of distributions) | Suppl. Figure S1 |
| `05_tables_figures.py` | All tables and figures | Tables 1–5; Figures 1–6; Suppl. Tables and Figures S3–S4 |
| `07_interpretability.py` | Permutation importance and partial dependence | Suppl. Figure S4 |
| `06_graphical_abstract.py` | Graphical abstract | – |

Code lists: acute MI = ICD-9-CM 410.x or ICD-10-CM I21.x/I22.x; exclusion of CKD stage 5, end-stage kidney disease or
dialysis = ICD-9-CM 585.5, 585.6, V45.11 or ICD-10-CM N18.5, N18.6, Z99.2 (see `01_build_cohort_b.py`).

## Reproduction

```bash
conda create -n tabpfn-aki python=3.10 && conda activate tabpfn-aki
pip install -r requirements.txt
# 1. run reprodICU (commit b60d967) on MIMIC-III, MIMIC-IV and eICU-CRD; download NWICU v0.1.0 from PhysioNet
# 2. the TabPFN-2.5 checkpoint is downloaded by the tabpfn package on first use (accept its licence on Hugging Face)
export REPRODICU_DIR=/path/to/reprodICU_output/reprodICU
export NWICU_DIR=/path/to/nwicu-0.1.0
export COHORT_A_FILE=/path/to/cohort_a.xlsx     # optional: Cohort A is not public
bash run_all.sh
```

Without Cohort A, scripts 01–03 and 07 reproduce all Cohort B and simulation results; `05_tables_figures.py` and
`06_graphical_abstract.py` also need the Cohort A results.

## Licences

The code is released under the MIT licence (`LICENSE`). The TabPFN-2.5 model weights are **not** part of this
repository; they are downloaded by the `tabpfn` package and are subject to the non-commercial TABPFN-2.5 License of
Prior Labs, which permits research and evaluation but not production or commercial use without a separate licence.
The synthetic-only checkpoint used as a sensitivity analysis (`tabpfn-v2.5-classifier-v2.5_default-2.ckpt`) is
located via the environment variable `TABPFN_SYNTHETIC_CKPT` (default: the tabpfn cache folder).

## How to cite

Please cite the article above. To cite this code, use the archived release on Zenodo: [doi:10.5281/zenodo.25198413](https://doi.org/10.5281/zenodo.25198413) (concept DOI, resolves to the latest version).
