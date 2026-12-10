#!/usr/bin/env bash
# Runs the complete analysis in the order of the manuscript. Requires a CUDA GPU for TabPFN (8 GB is sufficient).
set -euo pipefail
: "${REPRODICU_DIR:?set REPRODICU_DIR to the reprodICU output folder}"
: "${NWICU_DIR:?set NWICU_DIR to the raw NWICU v0.1.0 folder}"
mkdir -p data results figures
python 01_build_cohort_b.py              # Cohort B (four ICU databases), participant flow
python 02_cohort_b.py main               # full training set, evaluation set, NWICU, cut-offs, seeds, subgroups
python 02_cohort_b.py size               # training-set size (20 subsamples per size)
python 02_cohort_b.py lodo               # leave-one-database-out validation
python 02_cohort_b.py sens               # sensitivity analyses (selection, predictor sets)
python 03_simulation.py 20 main nonlinear  # both simulations, 20 replicates per scenario (resumable)
if [[ -n "${COHORT_A_FILE:-}" ]]; then   # Cohort A data are not public
  python 04b_cohort_a_histograms.py
  python 04_cohort_a.py
fi
python 07_interpretability.py            # permutation importance and partial dependence
python 05_tables_figures.py              # tables and figures of the manuscript
python 06_graphical_abstract.py
