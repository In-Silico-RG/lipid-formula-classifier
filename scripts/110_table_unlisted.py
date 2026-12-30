#!/usr/bin/env python
"""
110_table_unlisted.py — table of the test on unlisted lipid formulas, with the composition search.
Reads only results/99_unlisted_predictions.csv, 99_unlisted_formulas.csv, 105_predictions.csv and 105_methods.csv.
Nothing is trained. Writes results/tab_unlisted_search.tex.
"""
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
RES = BASE / "results"
a = pd.read_csv(RES / "99_unlisted_predictions.csv")
b = pd.read_csv(RES / "105_predictions.csv")
assert (a.formula == b.formula).all() and len(a) == 21836
acc = a.accepted.str.split("|")
single = acc.str.len() == 1
y = a.refmet_category

P = {"model": a["pred model"], "nn5": a["pred nearest neighbours k=5 (T12)"],
     "nn1": a["pred nearest neighbours k=1 (T12)"], "rules": a["pred chemical rules"],
     "common": a["pred most common category"]}
for s in "GC":
    p = b[f"pred search {s}"]
    P[s] = p.fillna("none")
    P[s + "_model"] = p.fillna(P["model"])
    P[s + "_rules"] = p.fillna(P["rules"])


def scores(pred):
    hit = pd.Series([p in v for p, v in zip(pred, acc)])
    bal = lambda keep: 100 * np.mean([hit[keep & (y == c)].mean() for c, n in y[keep].value_counts().items() if n >= 20])
    every = pd.Series(True, index=y.index)
    return bal(every), 100 * hit.mean(), 100 * hit[single].mean(), bal(y != "Polyketides")


S = {k: scores(v) for k, v in P.items()}
# cross-check with the stored results of scripts 99 and 105
m = pd.read_csv(RES / "105_methods.csv")
ci = m[(m.subset == "all") & (m.on == "overall")].set_index("method")
name = {"model": "classifier", "nn5": "kNN-5", "nn1": "kNN-1", "rules": "rules", "G": "search G", "C": "search C",
        "G_model": "G then classifier", "G_rules": "G then rules", "C_model": "C then classifier",
        "C_rules": "C then rules"}
for k, n in name.items():
    assert abs(S[k][0] - ci.at[n, "balanced_accuracy"]) < 1e-6 and abs(S[k][1] - ci.at[n, "accuracy"]) < 1e-6, n
r99 = pd.read_csv(RES / "99_unlisted_formulas.csv").set_index("method")
interval = {k: (ci.at[n, "bal_low"], ci.at[n, "bal_high"]) for k, n in name.items()}
interval["common"] = (r99.at["most common category", "low"], r99.at["most common category", "high"])

GROUPS = [("Fixed before the test", [("model", "Classifier"), ("nn5", "Nearest neighbours, $k=5$"),
                                     ("nn1", "Nearest neighbours, $k=1$"), ("rules", "Chemical rules"),
                                     ("common", "Most common category")]),
          ("Composition search, added afterwards", [
              ("G", "Search, own rules"), ("G_model", "\\quad then classifier"), ("G_rules", "\\quad then chemical rules"),
              ("C", "Search, COMP\\_DB"), ("C_model", "\\quad then classifier"), ("C_rules", "\\quad then chemical rules")])]
best = [max(v[i] for v in S.values()) for i in range(4)]
cell = lambda k, i: (rf"\textbf{{{S[k][i]:.1f}}}" if S[k][i] == best[i] else f"{S[k][i]:.1f}")
rows = []
for title, members in GROUPS:
    rows.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    rows += [f"{label} & {cell(k, 0)} & {interval[k][0]:.1f}--{interval[k][1]:.1f} & {cell(k, 1)} & {cell(k, 2)} & "
             f"{cell(k, 3)} \\\\" for k, label in members]
n1 = f"{int(single.sum()):,}".replace(",", "\\,")
(RES / "tab_unlisted_search.tex").write_text(rf"""% written by scripts/110_table_unlisted.py; do not edit by hand
\begin{{table}}[!t]
\caption{{Category of 21\,836 RefMet lipid formulas not listed in \lm{{}} (\%; highest of each column in bold). Balanced accuracy is the mean over the categories with at least 20 formulas (seven; six without the polyketides), with a \SI{{95}}{{\percent}} interval from a bootstrap over families of related formulas. A prediction is correct if it is any category that RefMet gives the formula; `single' counts only the {n1} formulas with one category. `Then' means that the second method answers the formulas for which the search finds no candidate.}}
\label{{tab:unlisted}}
\footnotesize
\begin{{adjustbox}}{{max width=\linewidth}}
\begin{{tabular}}{{lrcrrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{Balanced}} & \multicolumn{{2}}{{c}}{{Plain}} & Balanced \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}
Method & Value & \SI{{95}}{{\percent}} interval & All & Single & without PK \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{adjustbox}}
\end{{table}}
""")
for k, v in S.items():
    print(k, [round(x, 2) for x in v])
