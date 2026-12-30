#!/usr/bin/env python
"""Graphical abstract, JCIM size (8.25 x 4.45 cm), drawn by code from the data.
Two maps on the same axes (neutral mass, log scale; H/C atom ratio): the 9 935 LIPID MAPS formulas and the
21 836 RefMet formulas not listed there. Every formula is a dot; none is cut or dropped (asserted).
A formula with more than one category is black. Numbers: abstract of the paper.
Usage: python scripts/113_graphical_abstract_jcim.py
"""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

B = Path(__file__).resolve().parents[1]
OUT = B / "figures"
MINPT = 5.0
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "mathtext.default": "regular"})
INK, GREY, NAVY, SHARED = "#111111", "#555555", "#1f3a6e", "#000000"
CATS = {"Fatty Acyls": ("fatty acyls", "#E68310"), "Glycerolipids": ("glycerolipids", "#11A579"),
        "Glycerophospholipids": ("glycerophospholipids", "#3969AC"), "Sphingolipids": ("sphingolipids", "#80BA5A"),
        "Sterol Lipids": ("sterol lipids", "#8E44AD"), "Prenol Lipids": ("prenol lipids", "#E73F74"),
        "Polyketides": ("polyketides", "#00A6B4"), "Saccharolipids": ("saccharolipids", "#B8860B")}
MASS = dict(C=12, H=1.00782503, D=2.01410178, N=14.003074, O=15.994915, P=30.973762, S=31.972071,
            F=18.998403, Cl=34.968853, Br=78.918338, I=126.904473, Si=27.976927, As=74.921595, Fe=55.934936, Na=22.98977, Se=79.916522, B=11.009305)


def table(formulas, cats):
    """One row per formula: mass, H/C (D counted as H), colour."""
    rows = []
    for f, c in zip(formulas, cats):
        n = {}
        for el, k in re.findall(r"([A-Z][a-z]?)(\d*)", f):
            n[el] = n.get(el, 0) + int(k or 1)
        col = CATS[next(iter(c))][1] if len(c) == 1 else SHARED
        rows.append((sum(MASS[el] * k for el, k in n.items()), (n.get("H", 0) + n.get("D", 0)) / n["C"], col, len(c) > 1))
    return pd.DataFrame(rows, columns=["mass", "hc", "col", "shared"])


e = pd.read_csv(B / "data" / "lmsd_extended.csv", low_memory=False).dropna(subset=["hill"])
s = e.CATEGORY.str.replace(r"\s*\[.*", "", regex=True).groupby(e.hill).agg(set)
L = table(s.index, s)
u = pd.read_csv(B / "results" / "99_unlisted_predictions.csv")
U = table(u.formula, u.accepted.str.split("|").map(set))
assert len(L) == 9935 and len(U) == 21836
c20 = e[e.hill == "C20H30O2"].CATEGORY.str.extract(r"\[(\w+)\]")[0].value_counts()
assert set(c20.index) == {"PR", "FA", "ST"}
everything = pd.concat([L, U])
XLIM = (everything["mass"].min() / 1.08, everything["mass"].max() * 1.08)
# one RefMet formula, CH160, has H/C = 160: it is drawn as a labelled triangle at the top edge, not dropped
TOP = 3.0
assert list(u.formula[U.hc > TOP]) == ["CH160"] and not (L.hc > TOP).any()
YLIM = (everything.hc.min() - .1, TOP)

W, H = 82.5, 44.5
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def T(x, y, t, fs, c=INK, **k):
    assert fs >= MINPT
    k.setdefault("va", "center")
    return ax.text(x, y, t, fontsize=fs, color=c, **k)


PW, LX, RX, PY, PH = 36.6, 7.0, 45.2, 12.0, 21.0


def header(x, fc, c, big, l1, l2, l3):
    ax.add_patch(FancyBboxPatch((x, 34.3), PW, 9.8, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec="none"))
    T(x + 7.0, 39.2, big, 11.0, c, ha="center", weight="bold")
    for y, t, w in ((42.0, l1, "bold"), (39.2, l2, "normal"), (36.4, l3, "normal")):
        T(x + 13.8, y, t, 5.0, c, weight=w)


header(LX, NAVY, "white", "95 %", "in LIPID MAPS", "model alone", "upper limit 97.5 %")
header(RX, "#e6e6e6", INK, "67 %", "not listed there", "model alone; with", "post hoc search 82 %")

rng = np.random.default_rng(0)
for x0, d, name in ((LX, L, "9 935 formulas"), (RX, U, "21 836 formulas")):
    m = fig.add_axes([x0 / W, PY / H, PW / W, PH / H])
    o = rng.permutation(len(d))
    m.scatter(d["mass"].to_numpy()[o], d.hc.to_numpy()[o], c=d.col.to_numpy()[o], s=.55, lw=0, rasterized=True)
    for _, r in d[d.hc > TOP].iterrows():
        m.plot(r["mass"], TOP - .09, "^", ms=3, color=r.col, mec="none")
        m.text(r["mass"] * 1.14, TOP - .09, "off scale", fontsize=5.0, va="center", color=INK)
    m.set_xscale("log"); m.set_xlim(*XLIM); m.set_ylim(*YLIM)
    m.xaxis.set_minor_locator(NullLocator())
    m.set_xticks([100, 300, 1000, 3000], ["100", "300", "1000", "3000"])
    m.set_yticks([1, 2, 3], ["1", "2", "3"] if x0 == LX else [])
    for sp in ("top", "right"):
        m.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        m.spines[sp].set_linewidth(.5)
    m.tick_params(labelsize=MINPT, length=1.5, width=.5, pad=.6, colors=INK)
    m.text(.99, 1.0, name, transform=m.transAxes, ha="right", va="top", fontsize=5.2, color=INK, weight="bold")
    if x0 == LX:
        # the example formula of the article, with its number of entries per category
        px, py = table(["C20H30O2"], [{"Fatty Acyls", "Prenol Lipids"}]).loc[0, ["mass", "hc"]]
        m.plot(px, py, "o", ms=4.2, mfc="none", mec=INK, mew=.8)
        m.annotate(r"$C_{20}H_{30}O_{2}$", (px, py), xytext=(.83, .17), textcoords="axes fraction", fontsize=7.2,
                   ha="center", va="center", color=INK, arrowprops=dict(arrowstyle="-", lw=.5, color=INK, shrinkA=1, shrinkB=2.2))
        m.text(.83, .03, "in 3 categories", transform=m.transAxes, fontsize=5.0, ha="center", va="bottom", color=INK)

T(1.0, PY + PH / 2, "H/C ratio", 5.2, rotation=90, ha="center")
T(W / 2 + 2, 7.9, "neutral mass / Da", 5.2, ha="center")

legend = [(v[0], v[1]) for v in CATS.values()] + [("2 or more categories", SHARED)]
# order: three columns sized to their longest label
names = {n: c for n, c in legend}
cols = [["fatty acyls", "glycerolipids"], ["glycerophospholipids", "sphingolipids"], ["sterol lipids", "prenol lipids"],
        ["polyketides", "saccharolipids"]]
for x, col in zip((1.6, 17.2, 41.0, 58.0), cols):
    for y, n in zip((4.8, 1.9), col):
        ax.plot(x, y, "o", ms=2.8, color=names[n], mec="none")
        T(x + 1.1, y, n, 5.0)
ax.plot(75.0, 4.8, "o", ms=2.8, color=SHARED, mec="none")
T(76.1, 4.8, "shared", 5.0)

fig.savefig(OUT / "graphical_abstract.pdf", dpi=600)
fig.savefig(OUT / "graphical_abstract.png", dpi=600)
print("shared LIPID MAPS", L.shared.sum(), "shared unlisted", U.shared.sum(), c20.to_dict(), XLIM, YLIM)
