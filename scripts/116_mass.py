#!/usr/bin/env python
"""
116_mass.py — From a measured m/z (surviving precursor peak of MS2 spectra) to the category
(docs/10_followup_analyses_plan.md, part 2). Candidates and methods of script 108. POST HOC.

Usage:  python 116_mass.py --jobs=16
Output: results/116_mass_{methods,differences,candidates}.csv, 116_mass_predictions.csv.gz, 116_mass.log
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
import merged_common as mc  # noqa: E402
import review_common as rc  # noqa: E402

s108 = mc._load("s108", "108_mass_search.py")
JOBS = s108.JOBS
POS = {"M+H", "M+NH4", "M+Na", "M+K"}
IONS = {"M+H": 1.007276, "M+NH4": 18.033823, "M+Na": 22.989218, "M+K": 38.963158,
        "M-H": -1.007276, "M+Cl": 34.969402, "M+HCOO": 44.998201, "M+CH3COO": 59.013851}


def cand(args):
    return s108.candidates(args)


def feats(chunk):
    return mc.features(chunk, sets=["R2", "R2C", "T12"])


def predict_all(formulas, rf, classes, knn):
    """Same result as s108.predictions, with the descriptors computed once and in parallel."""
    formulas = sorted(formulas)
    chunks = [formulas[a:a + 2000] for a in range(0, len(formulas), 2000)]
    P = np.zeros((len(formulas), len(s108.CATS)), dtype=np.float32)
    cols = [s108.CI[c] for c in s108.clean(classes)[rf.classes_.astype(int)]]
    rules, near = [], []
    with Pool(JOBS) as pool:
        for k, X in enumerate(pool.imap(feats, chunks)):
            a = 2000 * k
            P[a:a + len(chunks[k]), cols] = rf.predict_proba(X["R2C"])
            rules += list(s108.s99.rules(X["R2"]))
            near += list(knn.predict(X["T12"]))
    return {f: i for i, f in enumerate(formulas)}, P, rules, near


def candidates_of(t, adduct, ppm):
    args = []
    for mz, ion in zip(t.mz, t.adduct):
        mode = {k: v for k, v in IONS.items() if (k in POS) == (ion in POS)}
        ions = mode if adduct == "unknown" else {ion: IONS[ion]}
        args.append((mz, ions, ppm / 3))          # candidates() searches +-3 x its argument
    with Pool(JOBS) as pool:
        return pool.map(cand, args, chunksize=4)


def main():
    log = mc.logger("116_mass")
    show = lambda t: log(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("116 — FROM A MEASURED m/z (docs/10_followup_analyses_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    s108.SPACES.update(s108.spaces())
    items = pd.read_csv(mc.RES / "116_measured_ions.csv")
    X = mc.features(d.hill.tolist(), sets=["R2C"])["R2C"]
    allm, alld, allc, allp = [], [], [], []
    for setname, t in items.groupby("set"):
        t = t.reset_index(drop=True)
        forms = t.formula.tolist()
        accepted = [set(a.split("|")) for a in t.accepted]
        main_cat = t.category.to_numpy(object)
        # every formula of the set (not only those with a measured ion) is withheld, as in script 44
        s112 = mc._load("s112", "112_independent_baselines.py")
        maj = d.groupby("hill").CATEGORY.agg(lambda x: x.value_counts().index[0]).to_dict()
        withheld = next(tr for n, task, tr in s112.sets(maj) if n == setname)
        keep = ~d.hill.isin(set(withheld)).to_numpy()
        classes, yi = np.unique(d.CATEGORY.to_numpy()[keep], return_inverse=True)
        rf = RandomForestClassifier(n_estimators=500, n_jobs=JOBS, random_state=0,
                                    class_weight="balanced").fit(X[keep], yi)
        knn = s108.knn_fit(d.hill[keep].tolist(), d.CATEGORY[keep])
        family = rc.family_groups(np.array(forms))
        log(f"\n######## {setname}: {len(t):,} items, {t.formula.nunique():,} formulas; "
            f"{int((~keep).sum()):,} entries withheld; categories {pd.Series(main_cat).value_counts().to_dict()}")
        # every other window is a subset of this one, so each candidate formula is predicted once
        widest = candidates_of(t, "unknown", 10)
        everything = set(forms).union(*(set(e) for e, _ in widest),
                                      {f for _, h in widest for v in h.values() for _, f, _ in v})
        log(f"{len(everything):,} candidate formulas")
        pred = predict_all(everything, rf, classes, knn)
        known = pred
        for m in s108.MODELS:
            h = np.array([s108.apply_model(m, [f], known) in a for f, a in zip(forms, accepted)])
            log(f"formula known: {m} accuracy {100 * h.mean():.2f} %")
            allc.append({"set": setname, "scenario": "formula known", "space": m, "accuracy": 100 * h.mean()})
        for adduct in ("unknown", "known"):
            for ppm in (10, 5):
                got = candidates_of(t, adduct, ppm)
                searches = [s108.search_variants(h) for _, h in got]
                preds = [s108.methods(s, e, pred) for s, (e, _) in zip(searches, got)]
                sc = f"adduct {adduct}, {ppm} ppm"
                for s in ("G nearest", "G pooled", "C nearest", "C pooled", "all valid"):
                    if s == "all valid":
                        cov = {"with_candidates": 100 * np.mean([bool(e) for e, _ in got]),
                               "true_formula_among": 100 * np.mean([f in e for f, (e, _) in zip(forms, got)]),
                               "median_compositions": float(np.median([len(e) for e, _ in got]))}
                    else:
                        cov = {"with_candidates": 100 * np.mean([bool(x[s][0]) for x in searches]),
                               "true_formula_among": 100 * np.mean([f in x[s][1] for f, x in zip(forms, searches)]),
                               "true_category_among": 100 * np.mean(
                                   [bool(set(x[s][0]) & a) for x, a in zip(searches, accepted)]),
                               "median_compositions": float(np.median([len(x[s][1]) for x in searches]))}
                    allc.append({"set": setname, "scenario": sc, "space": s, **cov})
                res, diffs = s108.score(preds, main_cat, accepted, family,
                                        ["G nearest", "G pooled", "C nearest", "C pooled"])
                allm.append(res.assign(set=setname, scenario=sc))
                alld.append(diffs.assign(set=setname, scenario=sc))
                allp.append(pd.DataFrame(preds).assign(set=setname, scenario=sc, formula=forms, adduct=t.adduct))
                log(f"\n=== {setname} | {sc}")
                show(pd.DataFrame([c for c in allc if c["set"] == setname and c["scenario"] == sc])
                     .drop(columns=["set", "scenario", "accuracy"], errors="ignore"))
                show(res[["method", "accuracy", "acc_low", "acc_high", "balanced_accuracy", "bal_low", "bal_high"]])
                pd.concat(allm).to_csv(mc.RES / "116_mass_methods.csv", index=False)
                pd.concat(alld).to_csv(mc.RES / "116_mass_differences.csv", index=False)
                pd.DataFrame(allc).to_csv(mc.RES / "116_mass_candidates.csv", index=False)
    pd.concat(allp).to_csv(mc.RES / "116_mass_predictions.csv.gz", index=False)
    log("\nDONE")


if __name__ == "__main__":
    main()
