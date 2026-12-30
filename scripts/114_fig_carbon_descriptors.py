#!/usr/bin/env python
"""
114_fig_carbon_descriptors.py — figure of the two carbon-number descriptors (parity and modulo 5).
Reads only results/93_ablation_{per_category,cv,external}.csv. Nothing is trained.
Writes figures/fig_carbon_descriptors.pdf.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
OUT = BASE / "figures" / "fig_carbon_descriptors.pdf"

cat = pd.read_csv(RES / "93_ablation_per_category.csv").set_index("category")
cv = pd.read_csv(RES / "93_ablation_cv.csv")
ext = pd.read_csv(RES / "93_ablation_external.csv")

VARIANTS = [("R2", "R2 (neither)", "o", "#999999"), ("R2 + C mod 5", "+ modulo 5", "s", "#E69F00"),
            ("R2 + C parity", "+ parity", "^", "#0072B2"), ("R2C (both)", "both (R2C)", "D", "#000000")]
ORDER = ["Sterol Lipids", "Prenol Lipids", "Fatty Acyls", "Polyketides", "Glycerolipids",
         "Sphingolipids", "Saccharolipids", "Glycerophospholipids"]

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"width_ratios": [1.35, 1]})

for col, label, marker, colour in VARIANTS:
    a.plot(cat.loc[ORDER, col], range(len(ORDER)), marker, ms=5, ls="none", label=label,
           mfc="none" if col != "R2C (both)" else colour, mec=colour, mew=1.2)
a.set_yticks(range(len(ORDER)), [c.replace("Lipids", "lipids").replace("Acyls", "acyls") for c in ORDER])
a.invert_yaxis()
a.set_xlabel("F1 per category (%)")
a.grid(axis="x", lw=0.4, alpha=0.4)
a.legend(loc="lower left", frameon=False, fontsize=7)
a.set_title("(a)", loc="left", fontweight="bold")

rows = []
for model, label in (("RF-weighted", "Forest, cross-validation"), ("XGB", "Boosted trees, cross-validation")):
    t = cv[(cv.task == "A") & (cv.model == model)].set_index("variant").accuracy
    rows.append((label, t["R2C (both)"] - t["R2"]))
for s, label in (("GNPS", "Forest, GNPS"), ("MassBank", "Forest, MassBank"), ("NIST", "Forest, NIST")):
    t = ext[ext.set == s].set_index("variant").accuracy
    rows.append((label, t["R2C (both)"] - t["R2"]))
b.barh(range(len(rows)), [v for _, v in rows], color="#555555", height=0.6)
b.set_yticks(range(len(rows)), [r for r, _ in rows])
b.invert_yaxis()
for i, (_, v) in enumerate(rows):
    b.text(v + 0.05, i, f"+{v:.1f}", va="center", fontsize=7)
b.set_xlim(0, 3.3)
b.set_xlabel("Gain in category accuracy,\nR2 to R2C (points)")
b.spines[["top", "right"]].set_visible(False)
a.spines[["top", "right"]].set_visible(False)
b.set_title("(b)", loc="left", fontweight="bold")

fig.tight_layout()
fig.savefig(OUT)
for r in rows:
    print(f"{r[0]:35s} {r[1]:+.2f}")
print(OUT)
