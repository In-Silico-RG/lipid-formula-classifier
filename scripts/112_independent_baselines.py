#!/usr/bin/env python
"""
112_independent_baselines.py — Simple methods against the final model on GNPS, MassBank and NIST.
Protocol (fixed before any result): docs/08_hard_test_baselines_plan.md. POST HOC.

Sets and withholding as 44_external.py; methods of 111_hard_splits_baselines.py. The final model's seed-0
predictions are compared with those stored by script 44.

Usage:  python 112_independent_baselines.py [--jobs=16]
Output: results/112_independent_methods.csv, 112_independent_differences.csv, 112_independent_predictions.csv, .log
"""
from collections import defaultdict

import numpy as np
import pandas as pd

import merged_common as mc

s111 = mc._load("s111", "111_hard_splits_baselines.py")
ext11 = mc._load("ext11", "11_external_validation.py")
rc, m40, FINAL = s111.rc, s111.m40, s111.FINAL
SPECTRA = mc.DATOS / "spectra"
NIST = mc.DATOS / "NIST" / "nist_srm1950_consensus.csv"
PUBLISHED = {("GNPS", "category"): 95.23, ("MassBank", "category"): 87.55,
             ("NIST", "category"): 98.58, ("NIST", "class"): 86.52}
SIZES = {"GNPS": 866, "MassBank": 1719, "NIST": 329}


def canon(f):
    e, mo = mc.parsear(f)
    return None if mo else mc.hill(e)


def sets(maj_cat):
    """(set, task, {formula: accepted labels}), built as in script 44."""
    g = pd.read_csv(SPECTRA / "formulas_experimental.csv").fillna("")
    g["formula"] = g.formula.map(canon)
    g = g[g.formula.notna()]
    truth = defaultdict(set)
    for f, ab in zip(g.formula, g.abrev):
        if ab:
            c = ext11.ABREV.get(ab)
            if c is None:
                continue
            truth[f].add(c)
        else:
            truth.setdefault(f, set())
    for f in list(truth):
        if not truth[f] and f in maj_cat:
            truth[f] = {maj_cat[f]}
    yield "GNPS", "category", {f: truth[f] for f in sorted(truth) if truth[f]}
    mb = pd.read_csv(SPECTRA / "formulas_massbank.csv")
    mb["formula"] = mb.formula.map(canon)
    mb = mb[mb.formula.notna()]
    lip = [f for f in mb.formula[mb.en_lipidmaps] if f in maj_cat]
    assert len(lip) == len(set(lip))
    yield "MassBank", "category", {f: {maj_cat[f]} for f in lip}
    ni = pd.read_csv(NIST)
    ni["formula"] = ni.formula.map(canon)
    ni["category"] = ni.category.map(lambda x: mc.RE_CODIGO.sub("", str(x)).strip())
    ni["main_class"] = ni.main_class.astype(str).str.strip()
    yield "NIST", "category", ni.groupby("formula").category.agg(set).to_dict()
    yield "NIST", "class", ni.groupby("formula").main_class.agg(set).to_dict()


def main():
    log = mc.logger("112_independent")
    log("112 — SIMPLE METHODS ON THE INDEPENDENT SETS (docs/08_hard_test_baselines_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    X = mc.features(d.hill.tolist(), sets=["R1", "R2", "R2C", "T12"])
    hill = d.hill.to_numpy()
    maj = {c: d.groupby("hill")[c].agg(lambda x: x.value_counts().index[0]).to_dict()
           for c in ("CATEGORY", "MAIN_CLASS")}
    old = pd.read_csv(mc.RES / "44_external_R2C_RF-weighted_predictions.csv")

    rows, diffs, preds = [], [], []
    for setname, task, truth in sets(maj["CATEGORY"]):
        col = "CATEGORY" if task == "category" else "MAIN_CLASS"
        forms = list(truth)
        assert len(forms) == SIZES[setname], (setname, len(forms))
        acc = [truth[f] for f in forms]
        keep = ~d.hill.isin(set(forms)).to_numpy()
        ytr_lab = d[col].to_numpy()[keep]
        labels, ytr = np.unique(ytr_lab, return_inverse=True)
        Xte = mc.features(forms, sets=["R1", "R2", "R2C", "T12"])
        main_lab = [maj[col].get(f) if maj[col].get(f) in truth[f] else sorted(truth[f])[0] for f in forms]
        all_lab = np.unique(np.concatenate([labels, main_lab]))
        yi = np.searchsorted(all_lab, main_lab)
        counts = np.bincount(yi, minlength=len(all_lab))
        boot = s111.Boot(rc.family_groups(np.array(forms)), yi, len(all_lab), bal_labels=np.flatnonzero(counts >= 20))
        log(f"\n######## {setname}, {task}: {len(forms):,} formulas; {int((~keep).sum()):,} entries withheld; "
            f"labels with >= 20 formulas {int((counts >= 20).sum())}")
        vals = {}
        for name, (kind, make, fit_kw, inp, seeds) in s111.methods(task).items():
            per = []
            for s in seeds:
                if kind == "model":
                    m = make(s)
                    m.fit(X[inp][keep], ytr, **(fit_kw(ytr) if fit_kw else {}))
                    p = labels[m.predict(Xte[inp]).astype(int)]
                elif kind == "chemical rules":
                    p = m40.rules(Xte["R2"])
                else:
                    table = pd.Series(ytr_lab).groupby(hill[keep]).agg(lambda x: x.value_counts().index[0]).to_dict()
                    common = pd.Series(ytr_lab).value_counts().index[0]
                    p = np.array([table.get(f, common) for f in forms], dtype=object)
                hit = np.array([v in a for v, a in zip(p, acc)])
                pi = np.searchsorted(all_lab, p.astype(str))
                per.append(boot.metrics(pi, hit, f1=False))
                preds += [{"set": setname, "level": task, "method": name, "seed": s, "formula": f, "predicted": v,
                           "truth": ";".join(sorted(a))} for f, v, a in zip(forms, p, acc)]
                if name == FINAL and s == 0:
                    o = old[(old["set"] == setname) & (old.level == ("category" if task == "category" else "main_class"))]
                    same = o.set_index("formula").predicted[forms].to_numpy() == p
                    log(f"  CHECK seed 0 predictions identical to script 44: {int(same.sum())} of {len(forms)}")
            vals[name] = {k: np.mean([v[k] for v in per], axis=0) for k in per[0]}
            log(f"  {name:32s} " + "  ".join(f"{k} {v[0]:6.2f}" for k, v in vals[name].items()))
            if name == FINAL:
                got, want = vals[name]["accuracy"][0], PUBLISHED[(setname, task)]
                log(f"    CHECK final model: {got:.2f} against published {want:.2f}")
                if abs(got - want) > 0.05:
                    raise SystemExit("final model does not reproduce the published value: stop")
        r, df = s111.summarise(vals, FINAL, {"set": setname, "task": task})
        rows += r
        diffs += df
    pd.DataFrame(rows).to_csv(mc.RES / "112_independent_methods.csv", index=False)
    pd.DataFrame(diffs).to_csv(mc.RES / "112_independent_differences.csv", index=False)
    pd.DataFrame(preds).to_csv(mc.RES / "112_independent_predictions.csv", index=False)
    log("\nPAIRED DIFFERENCES, final model minus method (points, 95 % interval over families)")
    log(pd.DataFrame(diffs).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("DONE")


if __name__ == "__main__":
    main()
