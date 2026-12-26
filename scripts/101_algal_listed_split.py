#!/usr/bin/env python
"""
101_algal_listed_split.py — Category agreement on the microalgae MALDI formulas, split by
whether LIPID MAPS lists the formula. Descriptive only.

Reads (never writes) the peak tables and released-classifier predictions of
../chlorella-maldi-lipids (data/derived/*peaks_classified.csv, steps 1-4): lipid peaks
of the five microalgae tables with a classified formula (the cocoa control is left out).
"Listed" = in set(d.hill) of merged_common.load_entries(), as in 99_unlisted_formulas.py:
the LIPID MAPS entries the released category model was fitted on.
Agreement = predicted category equals the category of the published annotation.
The model is not loaded.

Usage:  python 101_algal_listed_split.py [--chlorella=PATH]
Output: results/101_algal_listed_split.csv and .log
"""
import sys
from pathlib import Path

import pandas as pd

import merged_common as mc

OPT = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
CHL = Path(OPT.get("chlorella", mc.BASE.parent / "chlorella-maldi-lipids")) / "data/derived"
SETS = [("Calderón 2024", ""), ("Bianco 2024", "bianco2024_"), ("Krismer 2015", "krismer2015_"),
        ("Shanta 2020", "shanta2020_"), ("Li 2022", "li2022_")]


def canon(f):
    e, why = mc.parsear(f)
    if why:
        raise ValueError(f"formula {f!r} rejected: {why}")
    return mc.hill(e)


def main():
    log = mc.logger("101_algal_listed_split")
    d, acc = mc.load_entries()
    listed = set(d.hill)

    parts = []
    for name, tag in SETS:
        p = pd.read_csv(CHL / f"{tag}peaks_classified.csv")
        p = p[(p.kind == "lipid") & p.printed_p_lipid.notna()]
        parts.append(p[["peak", "compound", "ion", "formula_printed", "consistent", "name_category",
                        "printed_category", "category_agrees"]].assign(source=name))
    pk = pd.concat(parts, ignore_index=True)
    pk["formula"] = pk.formula_printed.map(canon)
    assert pk.name_category.notna().all()
    for col in ("name_category", "printed_category"):      # one published and one predicted category per formula
        assert (pk.groupby("formula")[col].nunique() == 1).all(), col
    pk["agrees"] = pk.printed_category == pk.name_category
    assert (pk.agrees == (pk.category_agrees == "yes")).all()
    pk["listed"] = pk.formula.isin(listed)

    def count(s, scope, subset):
        out = []
        for group, g in (("listed", s[s.listed]), ("not listed", s[~s.listed]), ("all", s)):
            f = g.drop_duplicates("formula")
            out.append({"subset": subset, "source": scope, "group": group,
                        "formulas_agree": int(f.agrees.sum()), "formulas": len(f),
                        "peaks_agree": int(g.agrees.sum()), "peaks": len(g)})
        return out

    rows = []
    for subset, s in (("all formulas", pk), ("formula matches printed m/z", pk[pk.consistent != "NO"])):
        rows += count(s, "all five", subset)
        for name, _ in SETS:
            rows += count(s[s.source == name], name, subset)
    res = pd.DataFrame(rows)
    res.to_csv(mc.RES / "101_algal_listed_split.csv", index=False)

    log("101 — ALGAL MALDI FORMULAS, LISTED AND NOT LISTED IN LIPID MAPS (descriptive only)")
    log("NOTE: the released classifier was fitted on the LIPID MAPS catalogue, so every 'listed' formula WAS IN")
    log("TRAINING (category model). Agreement in that group is not a test on unseen formulas.")
    log("'Not listed' formulas were not in the category model's training. Predictions: peaks_classified.csv of")
    log("chlorella-maldi-lipids (not recomputed here). Distinct formulas are counted once per scope,")
    log("so the per-source formula counts add up to more than the pooled ones.\n")
    log(res.to_string(index=False))

    master = pd.read_parquet(mc.DATOS / "master.parquet")
    f = pk.drop_duplicates("formula")
    log(f"\nlisted formulas that master.parquet does not flag in_lipidmaps: "
        f"{(~f[f.listed].formula.isin(set(master[master.in_lipidmaps].formula))).sum()}; "
        f"not-listed formulas it does flag: {f[~f.listed].formula.isin(set(master[master.in_lipidmaps].formula)).sum()}")
    lab = master.set_index("formula").label.to_dict()
    log("not-listed formulas by master.parquet label (the lipid-detection model, not the category model, "
        f"is trained on 'lipid' and 'non_lipid'): {f[~f.listed].formula.map(lab).fillna('absent').value_counts().to_dict()}")

    log("\nFormulas that disagree with the published category:")
    for formula, g in pk[~pk.agrees].groupby("formula"):
        x = g.iloc[0]
        cats = "|".join(sorted(c.split(" [")[0] for c in acc["category"][formula])) if x.listed else "-"
        log(f"  {formula:12s} {'listed' if x.listed else 'not listed':10s} published {x.name_category} -> "
            f"{x.printed_category}; LIPID MAPS categories of the formula: {cats}; "
            f"{'; '.join(f'{r.source} #{r.peak} {r.compound}' for r in g.itertuples())}")

    hit = f[f.listed]
    other = [x.formula for x in hit.itertuples() if x.name_category not in
             {c.split(" [")[0] for c in acc["category"][x.formula]}]
    log(f"\nlisted formulas whose published category is none of the LIPID MAPS categories of the formula: "
        f"{len(other)} {other}")
    bad = pk[pk.consistent == "NO"]
    log(f"peaks whose formula does not match the printed m/z (kept in 'all formulas'): {len(bad)} "
        f"{bad.source.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
