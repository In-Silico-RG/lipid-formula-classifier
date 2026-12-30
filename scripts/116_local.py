#!/usr/bin/env python
"""
116_local.py — Parts of docs/10_followup_analyses_plan.md that use stored predictions only (POST HOC):
implausible unlisted formulas, glycerolipids among them, literature-supported LIPID MAPS entries.

Usage:  python 116_local.py <folder with 40_oof_R2C_{A,C}_RF-weighted.npz>
Output: results/116_implausible*.csv, 116_glycerolipids.csv, 116_literature_supported.csv, 116_local.log
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import merged_common as mc
import review_common as rc

GL = "Glycerolipids"
RES = mc.RES


def heteros(e):
    return "".join(sorted(k for k in e if k not in ("C", "H", "O", "_carga")))


def parts(f):
    e = mc.parsear(f)[0]
    x = sum(e.get(k, 0) for k in ("F", "Cl", "Br", "I"))
    n, p, h, c = e.get("N", 0), e.get("P", 0), e.get("H", 0) + e.get("D", 0), e.get("C", 0)
    return dict(C=c, H=h, O=e.get("O", 0), N=n, P=p, rdbe=c - (h + x) / 2 + (n + p) / 2 + 1,
                maxH=2 * c + 2 + n + p - x, elements=heteros(e))


def implausible(log, pr):
    q = pd.DataFrame([parts(f) for f in pr.formula])
    bad = (q.H > q.maxH).to_numpy()
    log(f"\n######## 1. implausible unlisted formulas (H > 2C+2+N+P-X): {bad.sum()} of {len(pr):,}: "
        f"{pr.formula[bad].tolist()}")
    log(f"non-integer rings plus double bonds (ions written without a charge sign, kept): "
        f"{int(((q.rdbe % 1 != 0) & ~bad).sum())}")
    pr[bad].to_csv(RES / "116_implausible_formulas.csv", index=False)
    s = pd.read_csv(RES / "105_predictions.csv")
    assert (s.formula == pr.formula).all()
    acc = [set(a.split("|")) for a in pr.accepted]
    y = pr.refmet_category.to_numpy()
    preds = {"model": pr["pred model"], "chemical rules": pr["pred chemical rules"],
             "kNN-5": pr["pred nearest neighbours k=5 (T12)"]}
    for sp in "GC":
        base = s[f"pred search {sp}"]
        preds[f"search {sp}"] = base
        for m in ("model", "chemical rules", "kNN-5"):
            preds[f"search {sp} then {m}"] = base.where(base.notna(), preds[m])
    rows = []
    for name, p in preds.items():
        h = np.array([v in a for v, a in zip(p, acc)])
        r = {"method": name}
        for tag, keep in (("all", np.ones(len(pr), bool)), ("excluded", ~bad)):
            cats = [c for c, n in pd.Series(y[keep]).value_counts().items() if n >= 20]
            r[f"accuracy_{tag}"] = 100 * h[keep].mean()
            r[f"balanced_{tag}"] = 100 * np.mean([h[keep & (y == c)].mean() for c in cats])
        rows.append(r)
    t = pd.DataFrame(rows)
    log(t.to_string(index=False, float_format="%.3f"))
    t.to_csv(RES / "116_implausible_effect.csv", index=False)


def glycerolipids(log, d, pr):
    log("\n######## 3. glycerolipids among the unlisted formulas")
    g = pr[pr.refmet_category == GL].reset_index(drop=True)
    ok = np.array([p in a.split("|") for p, a in zip(g["pred model"], g.accepted)])
    log(f"{len(g):,} formulas, model correct {100 * ok.mean():.2f} %; wrong answers: "
        f"{g['pred model'][~ok].value_counts().to_dict()}")
    q = pd.DataFrame([parts(f) for f in g.formula])
    train = d[d.CATEGORY == GL]
    t = pd.DataFrame([parts(f) for f in train.hill])
    log(f"LIPID MAPS glycerolipids: {len(t):,} entries, {train.hill.nunique():,} formulas; C {t.C.min()}-{t.C.max()}, "
        f"O {t.O.min()}-{t.O.max()}, rings+double bonds {t.rdbe.min():g}-{t.rdbe.max():g}, "
        f"other elements {t.elements.value_counts().to_dict()}")
    all_t = pd.DataFrame([parts(f) for f in d.hill])
    inside = (q.C.between(t.C.min(), t.C.max()) & q.O.between(t.O.min(), t.O.max())
              & q.rdbe.between(t.rdbe.min(), t.rdbe.max()) & q.elements.isin(set(t.elements)))
    series = {rc.series_key(f) for f in train.hill}
    in_series = np.array([rc.series_key(f) in series for f in g.formula])
    ref = pd.read_csv(mc.DATOS / "refmet_2026-12-26.csv", low_memory=False)
    ref.columns = [c.strip() for c in ref.columns]
    ref = ref[(ref.super_class == GL) & ref.formula.notna()].copy()
    ref["hill"] = [None if (p := mc.parsear(f))[1] else mc.hill(p[0]) for f in ref.formula]
    first = ref.groupby("hill")[["main_class", "sub_class", "refmet_name"]].first().reindex(g.formula)
    q["correct"], q["pred"] = ok, g["pred model"].to_numpy()
    q["inside LIPID MAPS GL range"], q["series in LIPID MAPS GL"] = inside.to_numpy(), in_series
    q["has P"] = q.P > 0
    q["oxygens"] = pd.cut(q.O, [-1, 4, 5, 6, 8, 10, 15, 99], labels=["<=4", "5", "6", "7-8", "9-10", "11-15", ">15"])
    q["carbons"] = pd.cut(q.C, [0, 35, 50, 65, 80, 999], labels=["<=35", "36-50", "51-65", "66-80", ">80"])
    q["double bonds"] = pd.cut(q.rdbe, [-99, 5, 9, 13, 999], labels=["<=5", "6-9", "10-13", ">13"])
    q["main_class"], q["sub_class"] = first.main_class.to_numpy(), first.sub_class.to_numpy()
    rows = []
    for col in ("main_class", "sub_class", "elements", "oxygens", "carbons", "double bonds",
                "inside LIPID MAPS GL range", "series in LIPID MAPS GL"):
        for k, x in q.groupby(col, observed=True, dropna=False):
            rows.append({"breakdown": col, "group": k, "formulas": len(x), "percent_of_GL": 100 * len(x) / len(q),
                         "model_correct": 100 * x.correct.mean(),
                         "most_common_wrong": x.pred[~x.correct].value_counts().idxmax() if (~x.correct).any() else ""})
    r = pd.DataFrame(rows)
    r.to_csv(RES / "116_glycerolipids.csv", index=False)
    log(r[(r.breakdown != "sub_class") | (r.formulas >= 100)].to_string(index=False, float_format="%.1f"))
    log("\nexample names of failed formulas: " + str(first.refmet_name[~ok].sample(12, random_state=0).tolist()))
    log("training: oxygens of LIPID MAPS glycerolipid entries " + str(t.O.value_counts().sort_index().to_dict()))
    log(f"unlisted GL oxygens {q.O.value_counts().sort_index().to_dict()}")
    hi = all_t.assign(c=d.CATEGORY.to_numpy())
    log("LIPID MAPS categories of entries with no N/P/S and O >= 9: " +
        str(hi[(hi.elements == "") & (hi.O >= 9)].c.value_counts().to_dict()))


def literature(log, d, oof):
    log("\n######## 4. literature-supported LIPID MAPS entries")
    keys = ("CITATION", "KEGG_ID", "HMDB_ID", "LIPIDBANK_ID", "CAYMAN_ID")
    flags, rec, key = {}, {}, None
    for line in open(mc.DATOS / "structures_extended.sdf", errors="replace"):
        if line.startswith("$$$$"):
            flags[rec["LM_ID"]] = (rec.get("CITATION", "-") != "-", any(rec.get(k, "-") != "-" for k in keys))
            rec, key = {}, None
        elif line.startswith("> <"):
            key = line[3:line.index(">", 3)]
        elif key:
            rec[key], key = line.strip() or "-", None
    subsets = {"all entries": np.ones(len(d), bool),
               "literature-supported": np.array([flags[i][1] for i in d.LM_ID]),
               "CITATION only": np.array([flags[i][0] for i in d.LM_ID])}
    z111 = np.load(RES / "111_splits_predictions.npz", allow_pickle=True)
    rows = []
    for level, col, task in (("category", "CATEGORY", "A"), ("class", "MAIN_CLASS", "C")):
        y = d[col].to_numpy().astype(str)
        z = np.load(oof / f"40_oof_R2C_{task}_RF-weighted.npz", allow_pickle=True)
        assert len(z["y"]) == len(y) and (z["y"].astype(str) == y).all(), task
        splits = {"formula (seed 0)": [z["classes"].astype(str)[z["proba"].argmax(1)]]}
        for sp in ("family", "series"):
            splits[f"{sp} (seeds 0-2)"] = [z111[f"{level}|{sp}|final model (RF balanced, R2C)|{s}"].astype(str)
                                          for s in (0, 1, 2)]
        for name, keep in subsets.items():
            n = pd.DataFrame({"f": d.hill[keep], "c": y[keep]}).value_counts()
            limit = 100 * n.groupby(level="f").max().sum() / keep.sum()
            r = {"level": level, "subset": name, "entries": int(keep.sum()), "formulas": int(d.hill[keep].nunique()),
                 "upper_limit_per_entry": limit}
            labels = pd.Series(y[keep]).value_counts()
            for sp, preds in splits.items():
                hits = [p[keep] == y[keep] for p in preds]
                r[f"accuracy {sp}"] = 100 * np.mean([h.mean() for h in hits])
                r[f"balanced {sp}"] = 100 * np.mean([pd.Series(h).groupby(y[keep]).mean().mean() for h in hits])
            r["labels"] = len(labels)
            rows.append(r)
            if level == "category":
                log(f"{name}: by category {labels.to_dict()}")
    t = pd.DataFrame(rows)
    log(t.T.to_string())
    t.to_csv(RES / "116_literature_supported.csv", index=False)


def main():
    log = mc.logger("116_local")
    log("116 — STORED PREDICTIONS (docs/10_followup_analyses_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    pr = pd.read_csv(RES / "99_unlisted_predictions.csv")
    implausible(log, pr)
    glycerolipids(log, d, pr)
    literature(log, d, Path(sys.argv[1]))


if __name__ == "__main__":
    main()
