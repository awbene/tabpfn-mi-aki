"""Graphical abstract (EHJ Digital Health: 12.5 cm high x 18.0 cm wide, >=300 dpi, sans-serif). Numbers from results/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from common import COLORS, MARKERS, MODEL_LABEL

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
S = json.load(open(RES / "summary.json"))
t4 = pd.read_csv(RES / "table4_training_size.csv")
t2 = pd.read_csv(RES / "table2_performance.csv")
t5 = pd.read_csv(RES / "table6_simulation.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
cm = 1 / 2.54
fig = plt.figure(figsize=(18 * cm, 12.5 * cm))
b, a = S["cohort_b"], S["cohort_a"]

ax0 = fig.add_axes([0, 0, 1, 1]); ax0.axis("off"); ax0.set_xlim(0, 18); ax0.set_ylim(0, 12.5)
ax0.add_patch(FancyBboxPatch((0.25, 11.0), 17.5, 1.25, boxstyle="round,pad=0.05", fc="#E8F1F8", ec="0.4"))
ax0.text(9, 11.62, "Does the tabular foundation model TabPFN predict acute kidney injury after myocardial\n"
         "infarction better than conventional machine learning, especially with little training data?", ha="center",
         va="center", fontsize=9, fontweight="bold")
for i, (title, body) in enumerate([
        ("Hospital cohort", f"{a['n']} MI patients\n{a['aki']} AKI events\n{a['n_features']} admission variables"),
        ("Four ICU databases", f"{b['n']:,} MI patients\n{b['aki']:,} AKI events ({b['prev']:.0%})\n"
                               "10 routine predictors, 0–24 h\nexternal hospital (NWICU)"),
        ("Simulation", f"known true risk\nn = {t5.n_train.min():,}–{t5.n_train.max():,}\nprevalence 5–20%")]):
    y = 8.0 - i * 3.35
    ax0.add_patch(FancyBboxPatch((0.25, y), 4.6, 2.9, boxstyle="round,pad=0.05", fc="white", ec="0.4"))
    ax0.text(2.55, y + 2.45, title, ha="center", fontsize=9, fontweight="bold")
    ax0.text(2.55, y + 1.2, body, ha="center", va="center", fontsize=8)

ax = fig.add_axes([0.36, 0.14, 0.36, 0.66])
sizes = sorted(t4.n_train.unique())
for m in ["LR", "RF", "XGBoost", "TabPFN"]:
    sub = t4[(t4.test == "eval") & (t4.model == m)].sort_values("n_train")
    ax.plot(range(len(sizes)), sub.auc, marker=MARKERS[m], color=COLORS[m], lw=2.2 if m == "TabPFN" else 1.2,
            ms=4, label=MODEL_LABEL[m])
ax.set_xticks(range(len(sizes))); ax.set_xticklabels([f"{n:,}" for n in sizes], rotation=45, fontsize=7)
ax.set_xlabel("Training patients (ICU databases)"); ax.set_ylabel("AUC, evaluation set")
ax.set_title("Mean AUC by training-set size", fontsize=8.5, fontweight="bold")
ax.legend(fontsize=7, loc="lower right", frameon=False); ax.spines[["top", "right"]].set_visible(False)

nw = t2[(t2.test == "External validation (NWICU)") & t2.model.isin(["LR", "RF", "XGBoost", "TabPFN"])].set_index("model").auc
sp = pd.DataFrame(S["review"]["sim_paired"]); spb = sp[sp.comparator == "best comparator"]
szp = pd.DataFrame(S["review"]["size_paired"])
szb = szp[(szp.test == "eval") & (szp.comparator == "best") & (szp.n_train >= 250)]
ax0.add_patch(FancyBboxPatch((13.35, 0.3), 4.4, 10.3, boxstyle="round,pad=0.05", fc="#FFF4E5", ec="0.4"))
ax0.text(15.55, 10.05, "Key findings", ha="center", fontsize=9, fontweight="bold")
ev = t2[(t2.test == "Development evaluation set") & t2.model.isin(["LR", "RF", "XGBoost", "TabPFN"])].set_index("model").auc
ca = t2[(t2.cohort == "A") & t2.model.isin(["LR", "RF", "XGBoost", "TabPFN"])].set_index("model").auc
txt = (f"• ICU evaluation set:\n  AUC {ev['TabPFN']:.3f} vs\n  {ev.drop('TabPFN').min():.3f}–{ev.drop('TabPFN').max():.3f}\n\n"
       f"• External hospital:\n  AUC {nw['TabPFN']:.3f} vs\n  {nw.drop('TabPFN').min():.3f}–{nw.drop('TabPFN').max():.3f}\n\n"
       f"• Highest PR-AUC and\n  lowest Brier score in\n  every test set\n\n"
       f"• Best in all four\n  leave-one-database-out\n  tests and with 250–5,000\n  training patients\n\n"
       f"• Hospital cohort: AUC\n  {ca['TabPFN']:.2f} vs {ca.drop('TabPFN').min():.2f}–{ca.drop('TabPFN').max():.2f}\n\n"
       "Promising for local\nmodels; prospective\nstudies needed")
ax0.text(13.6, 9.6, txt.replace("-0", "−0"), ha="left", va="top", fontsize=7.6, linespacing=1.15)
plt.savefig(HERE / "figures" / "graphical_abstract.png", dpi=600)
print("saved")
