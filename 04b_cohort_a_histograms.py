"""Histograms of the continuous Cohort A variables (visual distributional assessment; no normality tests).
Re-uses the loading/recoding block of 04_cohort_a.py (everything before its Table 1 section) without refitting."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
exec(open(HERE / "04_cohort_a.py").read().split("# --- 2. Table 1")[0])
cont = [c for c in FEAT if c not in BINARY]
nr = int(np.ceil(len(cont) / 5))
fig, axs = plt.subplots(nr, 5, figsize=(20, 3.2 * nr))
for ax, v in zip(axs.flat, cont):
    ax.hist(X[v].dropna(), bins=20, color="#0072B2", edgecolor="white")
    ax.set_title(f"{LABELS[v]} (n={X[v].notna().sum()})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
for ax in axs.flat[len(cont):]:
    ax.set_visible(False)
plt.tight_layout(); plt.savefig(HERE / "figures" / "supp_hist_cohort_a.png", dpi=300); plt.close()
print("saved")
