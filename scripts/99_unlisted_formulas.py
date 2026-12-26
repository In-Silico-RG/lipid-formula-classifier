#!/usr/bin/env python
"""
99_unlisted_formulas.py — Category of RefMet lipid formulas that LIPID MAPS does not list.

Model: classifier/lipid_classifier.joblib as released (no retraining, no tuning).
Truth: RefMet super_class. A prediction is correct if it is any category RefMet gives the formula; the formula counts
under the category with most RefMet rows (ties: alphabetical). Balanced accuracy over categories with >= 20 formulas.
Pass: model minus best comparison >= 5 points, 95 % interval of the difference above zero (bootstrap over families).

    python 99_unlisted_formulas.py --count    # counts only, the model is not loaded
    python 99_unlisted_formulas.py            # the test
"""
import hashlib
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import merged_common as mc
import review_common as rc

REFMET = mc.DATOS / "refmet_2026-12-26.csv"
MASTER = mc.DATOS / "master_before_audit.parquet"
MODEL = mc.BASE / "classifier" / "lipid_classifier.joblib"
MIN_FORMULAS, MARGIN, BOOT = 20, 5.0, 2000
CATS = ["Fatty Acyls", "Glycerolipids", "Glycerophospholipids", "Polyketides",
        "Prenol Lipids", "Saccharolipids", "Sphingolipids", "Sterol Lipids"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def rules(F):
    """Five hand-written rules; inputs from R2 columns."""
    cols = list(mc.rep.R2_COLS)
    P, N, OC, DBE, C = (F[:, cols.index(k)] for k in ("P", "N", "O_C", "DBE", "C"))
    p = np.full(len(F), "Fatty Acyls", dtype=object)
    p[P >= 1] = "Glycerophospholipids"
    p[(P == 0) & (N >= 1)] = "Sphingolipids"
    p[(P == 0) & (N == 0) & (OC < 0.12) & (DBE >= 4) & (C <= 30)] = "Sterol Lipids"
    p[(P == 0) & (N == 0) & (OC >= 0.12) & (OC < 0.30) & (C >= 35)] = "Glycerolipids"
    return p


def main():
    count_only = "--count" in sys.argv
    log = mc.logger("99_unlisted_count" if count_only else "99_unlisted_formulas")
    log(f"RefMet file sha256 {sha(REFMET)}\nmodel sha256 {sha(MODEL)}")

    d, _ = mc.load_entries()
    listed = set(d.hill)
    log(f"master table sha256 {sha(MASTER)}")
    m = pd.read_parquet(MASTER)   # written by 55_exclude_audited.py: the master table before the audit
    test = m[(m.label == "discarded") & m.in_refmet_lipid & ~m.in_lipidmaps].formula
    test = sorted(set(test) - listed)
    log(f"set-aside RefMet lipid formulas not in LIPID MAPS: {len(test):,}")
    assert len(test) == 21836, len(test)

    ref = pd.read_csv(REFMET, low_memory=False)
    ref.columns = [c.strip() for c in ref.columns]
    ref = ref[ref.super_class.isin(CATS) & ref.formula.notna()].copy()
    parsed = [mc.parsear(f) for f in ref.formula]
    ref["hill"] = [None if why else mc.hill(e) for e, why in parsed]
    ref = ref[ref.hill.isin(set(test))]
    accepted = ref.groupby("hill").super_class.agg(set).to_dict()
    main_cat = ref.groupby("hill").super_class.agg(lambda s: s.value_counts().sort_index().idxmax()).to_dict()
    forms = [f for f in test if f in accepted]
    log(f"with a lipid category in this RefMet file: {len(forms):,} (not found: {len(test) - len(forms):,})")

    y = np.array([main_cat[f] for f in forms], dtype=object)
    single = np.array([len(accepted[f]) == 1 for f in forms])
    relative = np.array([any(r in listed for r in rc.relatives(f)) for f in forms])
    carbons = np.array([mc.parsear(f)[0].get("C", 0) for f in forms])
    family = rc.family_groups(np.array(forms))
    n = pd.Series(y).value_counts()
    scored = sorted(n[n >= MIN_FORMULAS].index)
    fsize = pd.Series(family).value_counts()
    log("\nformulas per category:\n" + n.to_string())
    log(f"scored categories (>= {MIN_FORMULAS}): {len(scored)}")
    log(f"single-category formulas: {single.sum():,}; with a one-step relative in LIPID MAPS: {relative.sum():,}")
    log(f"families: {len(fsize):,}; largest holds {fsize.iloc[0]:,} formulas ({100 * fsize.iloc[0] / len(forms):.1f} %)")
    if count_only:
        return

    import joblib
    sys.path.insert(0, str(mc.BASE / "classifier"))   # the pickle imports detectors.py
    pkg = joblib.load(MODEL)
    cat = pkg["levels"]["CATEGORY"]
    X = mc.features(forms, sets=[pkg["input_list"]])[pkg["input_list"]]
    clean = lambda a: np.array([str(x).split(" [")[0] for x in a], dtype=object)
    preds = {"model": clean(np.asarray(cat["classes"])[cat["model"].classes_])[cat["model"].predict_proba(X).argmax(1)]}

    ytr = clean(d.CATEGORY)
    preds["most common category"] = np.full(len(forms), pd.Series(ytr).value_counts().idxmax(), dtype=object)
    preds["chemical rules"] = rules(mc.features(forms, sets=["R2"])["R2"])
    Ttr, Tte = mc.features(d.hill.tolist(), sets=["T12"])["T12"], mc.features(forms, sets=["T12"])["T12"]
    for k in (1, 5):
        knn = make_pipeline(StandardScaler(), KNeighborsClassifier(k, n_jobs=-1)).fit(Ttr, ytr)
        preds[f"nearest neighbours k={k} (T12)"] = knn.predict(Tte)

    hit = {name: np.array([p in accepted[f] for p, f in zip(pr, forms)]) for name, pr in preds.items()}
    masks = np.array([y == c for c in scored])
    bal = lambda h, w: 100 * np.mean((masks * (w * h)).sum(1) / (masks * w).sum(1))

    one = np.ones(len(forms))
    _, fam = np.unique(family, return_inverse=True)
    rng = np.random.default_rng(0)
    boot = {name: [] for name in hit}
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, fam.max() + 1, fam.max() + 1), minlength=fam.max() + 1)[fam]
        if ((masks * w).sum(1) == 0).any():
            continue
        for name, h in hit.items():
            boot[name].append(bal(h, w))
    rows = []
    for name, h in hit.items():
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        rows.append({"method": name, "balanced_accuracy": bal(h, one), "low": lo, "high": hi,
                     "accuracy": 100 * h.mean(), "accuracy_single_category": 100 * h[single].mean()})
    res = pd.DataFrame(rows)
    log(f"\nbootstrap resamples used: {len(boot['model']):,}\n" + res.to_string(index=False, float_format="%.2f"))
    res.to_csv(mc.RES / "99_unlisted_formulas.csv", index=False)

    base = res[res.method != "model"].sort_values("balanced_accuracy").iloc[-1]
    diff = bal(hit["model"], one) - base.balanced_accuracy
    lo, hi = np.percentile(np.array(boot["model"]) - np.array(boot[base.method]), [2.5, 97.5])
    log(f"\nmodel minus best comparison ({base.method}): {diff:.2f} points, 95 % interval {lo:.2f} to {hi:.2f}")
    log("RESULT: " + ("PASS" if diff >= MARGIN and lo > 0 else "FAIL"))

    band = pd.cut(carbons, [0, 15, 25, 35, 50, 1000], labels=["C<=15", "C16-25", "C26-35", "C36-50", "C>50"])
    groups = [("category", c, y == c) for c in sorted(set(y))]
    groups += [("carbons", b, np.asarray(band == b)) for b in band.categories]
    groups += [("relative in LIPID MAPS", "yes", relative), ("relative in LIPID MAPS", "no", ~relative)]
    br = pd.DataFrame([{"breakdown": a, "group": g, "formulas": int(mk.sum()),
                        **{name: 100 * h[mk].mean() for name, h in hit.items()}} for a, g, mk in groups if mk.any()])
    log("\naccuracy by group (%):\n" + br.to_string(index=False, float_format="%.1f"))
    br.to_csv(mc.RES / "99_unlisted_breakdown.csv", index=False)
    pd.DataFrame({"formula": forms, "refmet_category": y, "accepted": ["|".join(sorted(accepted[f])) for f in forms],
                  "relative_in_lipidmaps": relative, **{f"pred {k}": v for k, v in preds.items()}}
                 ).to_csv(mc.RES / "99_unlisted_predictions.csv", index=False)


if __name__ == "__main__":
    main()
