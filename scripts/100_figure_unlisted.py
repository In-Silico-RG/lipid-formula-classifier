#!/usr/bin/env python
"""
100_figure_unlisted.py — figure and table of the test on lipid formulas not listed in LIPID MAPS.

Reads only results/99_unlisted_formulas.csv, 99_unlisted_breakdown.csv and 99_unlisted_predictions.csv (nothing is trained or
recomputed). Writes figures/m8_unlisted.pdf and results/tab_unlisted.tex.
Style and category codes as in 56_figures_redesign.py.

Usage:  python 100_figure_unlisted.py [preview.png]     (the optional PNG is only for checking the layout)
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
RES, FIG = BASE / "results", BASE / "figures"

INK, GRID = "#000000", "#ececec"
BLUE, ORANGE, GREY = "#3969AC", "#E68310", "#9a9a9a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK, "text.color": INK,
                     "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})

CODE = {"Glycerophospholipids": "GP", "Sphingolipids": "SP", "Glycerolipids": "GL", "Polyketides": "PK",
        "Fatty Acyls": "FA", "Prenol Lipids": "PR", "Sterol Lipids": "ST"}
# name in the result files -> (name in the figure and table, colour)
METHODS = {"model": ("Classifier", BLUE),
           "nearest neighbours k=5 (T12)": ("Nearest neighbours, k = 5", GREY),
           "nearest neighbours k=1 (T12)": ("Nearest neighbours, k = 1", GREY),
           "chemical rules": ("Chemical rules", ORANGE),
           "most common category": ("Most common category", GREY)}
IN_B = ["model", "nearest neighbours k=5 (T12)", "chemical rules"]   # classifier, best balanced, best plain


def tag(ax, letter, x):
    ax.text(x, 1.02, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", ha="left", va="bottom")


def figure(res, cats, preview=None):
    fig = plt.figure(figsize=(7.0, 3.7))
    a = fig.add_axes([0.185, 0.19, 0.255, 0.69])
    b = fig.add_axes([0.665, 0.19, 0.315, 0.69])

    # (a) balanced accuracy with its 95 % interval, and plain accuracy, per method
    y = np.arange(len(METHODS))[::-1]
    best = {k: res[k].idxmax() for k in ("balanced_accuracy", "accuracy")}
    for yi, (m, (_, col)) in zip(y, METHODS.items()):
        r = res.loc[m]
        a.plot([r.low, r.high], [yi + 0.14] * 2, color=INK, lw=0.9, zorder=3)
        for end in (r.low, r.high):
            a.plot([end] * 2, [yi + 0.04, yi + 0.24], color=INK, lw=0.9, zorder=3)
        a.plot(r.balanced_accuracy, yi + 0.14, "o", ms=6, color=col, mec=INK, mew=0.7, zorder=4)
        a.plot(r.accuracy, yi - 0.18, "D", ms=5, mfc="white", mec=col, mew=1.5, zorder=4)
        for xt, k in ((1.13, "balanced_accuracy"), (1.34, "accuracy")):
            a.text(xt, yi, f"{r[k]:.1f}", transform=a.get_yaxis_transform(), ha="center", va="center",
                   fontsize=7, fontweight="bold" if best[k] == m else "normal")
    for xt, head in ((1.13, "balanced"), (1.34, "plain")):
        a.text(xt, 1.02, head, transform=a.transAxes, ha="center", va="bottom", fontsize=6.6)
    a.set_yticks(y, [n.replace(", k", ",\nk").replace("common c", "common\nc") for n, _ in METHODS.values()],
                 fontsize=7)
    a.tick_params(axis="y", length=0)
    a.set_xlim(0, 80)
    a.set_xticks([0, 20, 40, 60, 80])
    a.set_ylim(-0.55, len(METHODS) - 0.45)
    a.grid(axis="x", color=GRID)
    a.set_xlabel("accuracy (%)")
    a.legend(handles=[Line2D([], [], marker="o", ls="-", lw=0.9, color=INK, ms=5.5, mfc="white",
                             label="balanced, 95 % interval"),
                      Line2D([], [], marker="D", ls="", ms=5, mfc="white", mec=INK, mew=1.2, label="plain")],
             loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6.4, handletextpad=0.4,
             columnspacing=1.0)
    tag(a, "a", -0.70)

    # (b) accuracy per category
    h = 0.27
    y = np.arange(len(cats))[::-1]
    for k, m in enumerate(IN_B):
        yy = y + (1 - k) * h
        b.barh(yy, cats[m], height=h * 0.92, color=METHODS[m][1], lw=0)
        for yv, v in zip(yy, cats[m]):
            b.text(v + 1.2, yv, f"{v:.1f}", va="center", fontsize=5.4)
    b.set_yticks(y, [f"{CODE[c]}  (n = {n:,})" for c, n in zip(cats.index, cats.formulas)], fontsize=6.8)
    b.tick_params(axis="y", length=0)
    b.set_xlim(0, 111)
    b.set_xticks([0, 20, 40, 60, 80, 100])
    b.spines["bottom"].set_bounds(0, 100)
    b.set_ylim(-0.6, len(cats) - 0.4)
    b.grid(axis="x", color=GRID)
    b.set_xlabel("formulas of the category assigned correctly (%)")
    b.legend(handles=[Patch(color=METHODS[m][1], label=METHODS[m][0]) for m in IN_B], loc="lower center",
             bbox_to_anchor=(0.40, 1.0), ncol=3, fontsize=6.3, handlelength=1.0, handletextpad=0.4,
             columnspacing=0.9)
    tag(b, "b", -0.33)

    out = FIG / "m8_unlisted.pdf"
    fig.savefig(out, bbox_inches="tight")
    if preview:
        fig.savefig(preview, bbox_inches="tight")
    plt.close(fig)
    print(out)


def table(res, n, n_single, n_cat):
    best = {k: res[k].idxmax() for k in ("balanced_accuracy", "accuracy", "accuracy_single_category")}

    def cell(m, k):
        s = f"{res.at[m, k]:.2f}"
        return rf"\textbf{{{s}}}" if best[k] == m else s

    rows = "\n".join(
        f"{name.replace('k = 5', '$k=5$').replace('k = 1', '$k=1$')} & {cell(m, 'balanced_accuracy')} & "
        f"{res.at[m, 'low']:.2f}--{res.at[m, 'high']:.2f} & {cell(m, 'accuracy')} & "
        f"{cell(m, 'accuracy_single_category')} \\\\" for m, (name, _) in METHODS.items())
    num = lambda v: f"{v:,}".replace(",", "{,}")
    out = RES / "tab_unlisted.tex"
    out.write_text(rf"""% written by scripts/100_figure_unlisted.py from results/99_unlisted_*.csv; do not edit by hand
\begin{{table}}[!t]
\caption{{Category of ${num(n)}$ RefMet lipid formulas not listed in \lm{{}} (values in \%; the highest of each column in bold). Balanced accuracy is the mean over the {n_cat} categories with at least 20 formulas; its \SI{{95}}{{\percent}} interval comes from a bootstrap over families of related formulas. A prediction is correct if it is any category that RefMet gives the formula; the last column counts only the ${num(n_single)}$ formulas with a single category.}}
\label{{tab:unlisted}}
\small
\begin{{tabular}}{{lrcrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{Balanced accuracy}} & \multicolumn{{2}}{{c}}{{Plain accuracy}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
Method & Value & \SI{{95}}{{\percent}} interval & All & Single category \\
\midrule
{rows}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    print(out)


def main():
    res = pd.read_csv(RES / "99_unlisted_formulas.csv").set_index("method")
    br = pd.read_csv(RES / "99_unlisted_breakdown.csv")
    cats = br[br.breakdown == "category"].set_index("group").sort_values("formulas", ascending=False)
    n = int(cats.formulas.sum())
    # number of single-category formulas: from the predictions file written by the same run
    pred = pd.read_csv(RES / "99_unlisted_predictions.csv", usecols=["accepted"])
    assert len(pred) == n
    figure(res, cats, sys.argv[1] if len(sys.argv) > 1 else None)
    table(res, n, int((~pred.accepted.str.contains("|", regex=False)).sum()), int((cats.formulas >= 20).sum()))


if __name__ == "__main__":
    main()
