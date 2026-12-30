#!/usr/bin/env python
"""
108_mass_search.py — Search first, classify second, starting from a MASS.
Protocol fixed before any result. POST HOC.

Test sets: T1, the 1,000 LIPID MAPS lipids of script 36; T2, 1,000 unlisted RefMet formulas.
Search spaces G and COMP_DB of script 105, unchanged. Also defines functions used by script 116_mass.py.

Usage:  python 108_mass_search.py [--jobs=16] [--n=1000]
Output: results/108_mass_*.csv and results/108_mass_search.log
"""
import sys
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
import merged_common as mc  # noqa: E402
import review_common as rc  # noqa: E402

OPT = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
JOBS = int(OPT.get("jobs", 16))
m15 = mc._load("m15", "15_phase6_adversarial.py")
s105 = mc._load("s105", "105_composition_baseline.py")
s99 = s105.s99

PPMS = (1, 2, 5, 10)
N_TEST = int(OPT.get("n", 1000))
BOOT, MIN_N = 2000, 20
SCEN = {"neutral": {"M": 0.0},
        "positive": {"[M+H]+": 1.007276, "[M+NH4]+": 18.033823, "[M+Na]+": 22.989218, "[M+K]+": 38.963158},
        "negative": {"[M-H]-": -1.007276, "[M+Cl]-": 34.969402, "[M+HCOO]-": 44.998201}}
CATS = sorted(s99.CATS)
CI = {c: i for i, c in enumerate(CATS)}
RANK = s105.RANK
clean = lambda a: np.array([str(x).split(" [")[0] for x in a], dtype=object)


# ------------------------------------------------------------------ search spaces (grammar of 105, unchanged)
class Everything(s105.Space):
    """Space that keeps every composition of the grammar, not only queried ones."""

    def __init__(self, queries):
        self.q, self.hit = None, {}

    def put(self, c, cat, extra):
        h = self.hit.setdefault(c, {})
        h[cat] = min(extra, h.get(cat, extra))


def spaces():
    """{name: (masses sorted, formulas, category dicts)} for G and C."""
    s105.Space = Everything
    out = {}
    for name, table in (("G", s105.grammar([])), ("C", s105.comp_db([])[0])):
        comps = [c for c in table if len(c) == 6]
        mass = np.array([sum(m15.MASA[e] * v for e, v in zip("CHNOPS", c)) for c in comps])
        order = np.argsort(mass)
        forms = [mc.hill({e: v for e, v in zip("CHNOPS", comps[i]) if v}) for i in order]
        out[name] = (mass[order], forms, [table[comps[i]] for i in order])
    return out


# ------------------------------------------------------------------ predictions of formulas
def proba_matrix(model, classes, formulas, input_list):
    """Category probabilities (columns CATS) of the formulas, in chunks."""
    P = np.zeros((len(formulas), len(CATS)), dtype=np.float32)
    cols = [CI[c] for c in clean(classes)[model.classes_.astype(int)]]
    for a in range(0, len(formulas), 20000):
        X = mc.features(formulas[a:a + 20000], sets=[input_list])[input_list]
        P[a:a + 20000, cols] = model.predict_proba(X)
    return P


def knn_fit(forms, cats):
    X = mc.features(forms, sets=["T12"])["T12"]
    return make_pipeline(StandardScaler(), KNeighborsClassifier(5, n_jobs=JOBS)).fit(X, clean(cats))


def knn_predict(knn, formulas):
    out = []
    for a in range(0, len(formulas), 20000):
        out += list(knn.predict(mc.features(formulas[a:a + 20000], sets=["T12"])["T12"]))
    return out


def rules_predict(formulas):
    out = []
    for a in range(0, len(formulas), 20000):
        out += list(s99.rules(mc.features(formulas[a:a + 20000], sets=["R2"])["R2"]))
    return out


def predictions(formulas, rf, classes, input_list, knn):
    """(row of each formula, probabilities, rules category, kNN category)."""
    formulas = sorted(formulas)
    return ({f: i for i, f in enumerate(formulas)}, proba_matrix(rf, classes, formulas, input_list),
            rules_predict(formulas), knn_predict(knn, formulas))


# ------------------------------------------------------------------ methods for one test item
def plan_choice(cats):
    """The plan-05 rule on {category: fewest extra oxygens}."""
    return min(cats, key=lambda k: (cats[k], RANK[k])) if cats else None


def apply_model(name, formulas, pred, allowed=None):
    """Category given by a model to a set of candidate formulas (nearest in mass first), or None."""
    row, P, rules, knn = pred
    if not formulas:
        return None
    if name == "classifier":
        mean = P[[row[f] for f in formulas]].mean(0)
        idx = range(len(CATS)) if allowed is None else sorted(CI[c] for c in allowed)
        return CATS[max(idx, key=lambda i: mean[i])]
    lab = rules if name == "rules" else knn
    votes = {}
    for f in formulas:
        c = lab[row[f]]
        if allowed is None or c in allowed:
            votes[c] = votes.get(c, 0) + 1
    return max(votes, key=votes.get) if votes else None      # first seen wins a tie: nearest in mass


MODELS = ("classifier", "rules", "kNN-5")


def methods(searches, fallback, pred):
    """All methods for one item.

    searches: {"G nearest": (cats, formulas of those candidates), ...}; fallback: all valid formulas."""
    alone = {m: apply_model(m, fallback, pred) for m in MODELS}
    out = {f"{m} alone": v for m, v in alone.items()}
    for s, (cats, forms) in searches.items():
        base = plan_choice(cats)
        out[f"search {s}"] = base
        for m in MODELS:
            out[f"search {s} then {m}"] = base or alone[m]
        for m in MODELS:
            tied = apply_model(m, forms, pred, allowed=set(cats)) if len(cats) > 1 else None
            out[f"search {s} (ties {m}) then {m}"] = (tied or base) if base else alone[m]
    return out


# ------------------------------------------------------------------ scoring
def pairs_of(names, variants):
    """Differences asked by the plan: (a, b)."""
    out = []
    for s in variants:
        for m in MODELS:
            out.append((f"search {s} then {m}", f"{m} alone"))
            out.append((f"search {s} then {m}", "classifier alone"))
        out += [(f"search {s} then classifier", f"search {s} then rules"),
                (f"search {s} then classifier", f"search {s} then kNN-5"),
                (f"search {s} then classifier", f"search {s}"),
                (f"search {s} (ties classifier) then classifier", f"search {s} then classifier"),
                (f"search {s} (ties classifier) then classifier", f"search {s} (ties rules) then rules"),
                (f"search {s} (ties classifier) then classifier", f"search {s} (ties kNN-5) then kNN-5")]
    return [(a, b) for a, b in dict.fromkeys(out) if a in names and b in names and a != b]


def score(preds, main, accepted, family, variants, extra=None):
    """Accuracy and balanced accuracy of every method with family-bootstrap intervals, and differences.

    extra: {column: boolean mask} of subsets for plain accuracy."""
    names = list(preds[0])
    n = len(preds)
    H = np.array([[p[m] in a for m in names] for p, a in zip(preds, accepted)], dtype=float)
    counts = pd.Series(main).value_counts()
    cats = sorted(counts[counts >= MIN_N].index)
    M = np.array([np.asarray(main) == c for c in cats], dtype=float).T
    _, fam = np.unique(family, return_inverse=True)
    rng = np.random.default_rng(0)
    W = np.array([np.bincount(rng.integers(0, fam.max() + 1, fam.max() + 1), minlength=fam.max() + 1)[fam]
                  for _ in range(BOOT)], dtype=float)
    W = W[((W @ M) > 0).all(1)]

    def both(w):
        acc = 100 * (w @ H) / w.sum(1, keepdims=True)
        den = w @ M
        bal = 100 * np.mean([((w * M[:, i]) @ H) / den[:, [i]] for i in range(M.shape[1])], axis=0)
        return acc, bal

    acc0, bal0 = (x[0] for x in both(np.ones((1, n))))
    accb, balb = both(W)
    rows = []
    for j, m in enumerate(names):
        r = {"method": m, "n": n, "categories": len(cats),
             "accuracy": acc0[j], "acc_low": np.percentile(accb[:, j], 2.5), "acc_high": np.percentile(accb[:, j], 97.5),
             "balanced_accuracy": bal0[j], "bal_low": np.percentile(balb[:, j], 2.5),
             "bal_high": np.percentile(balb[:, j], 97.5)}
        for k, mask in (extra or {}).items():
            r[k] = 100 * H[mask, j].mean() if mask.any() else np.nan
        rows.append(r)
    diffs = []
    for a, b in pairs_of(set(names), variants):
        i, j = names.index(a), names.index(b)
        d = {"a": a, "b": b}
        for tag, v0, vb in (("acc", acc0, accb), ("bal", bal0, balb)):
            d[f"{tag}_diff"] = v0[i] - v0[j]
            d[f"{tag}_low"], d[f"{tag}_high"] = np.percentile(vb[:, i] - vb[:, j], [2.5, 97.5])
        diffs.append(d)
    return pd.DataFrame(rows), pd.DataFrame(diffs)


# ------------------------------------------------------------------ candidates of one measurement
SPACES = {}


def candidates(args):
    """For one measured m/z: all valid formulas and the search candidates, nearest in mass first."""
    mz, ions, ppm = args
    tol = mz * 3 * ppm * 1e-6
    enum, hits = {}, {s: [] for s in SPACES}
    for add in ions.values():
        M = mz - add
        for f in m15.enumerar_cerca(M, tol / M * 1e6, set()):
            d = abs(M - m15.masa_de(mc.parsear(f)[0])) / mz * 1e6
            enum[f] = min(d, enum.get(f, np.inf))
        for s, (mass, forms, cats) in SPACES.items():
            lo, hi = np.searchsorted(mass, M - tol), np.searchsorted(mass, M + tol, side="right")
            hits[s] += [(abs(M - mass[i]) / mz * 1e6, forms[i], cats[i]) for i in range(lo, hi)]
    for h in hits.values():
        h.sort(key=lambda t: (t[0], t[1]))
    return sorted(enum, key=lambda f: (enum[f], f)), hits


def search_variants(hits):
    """{"G nearest": (cats, formulas), "G pooled": ...}."""
    out = {}
    for s, h in hits.items():
        for how in ("nearest", "pooled"):
            keep = [t for t in h if how == "pooled" or t[0] <= h[0][0] + 1e-9]
            cats = {}
            for _, _, c in keep:
                for k, x in c.items():
                    cats[k] = min(x, cats.get(k, x))
            out[f"{s} {how}"] = (cats, list(dict.fromkeys(f for _, f, _ in keep)))
    return out


# ------------------------------------------------------------------ test sets and models
def set_t1(d):
    """The 1,000 lipids of script 36, with the model trained on the other four folds."""
    y, g = d.CATEGORY.to_numpy(), d.hill.to_numpy()
    tr, te = next(iter(mc.splits(y, g, 0)))
    classes, yi = np.unique(y, return_inverse=True)
    X = mc.features(d.hill.tolist(), sets=["R2C"])["R2C"]
    seen, ytr = np.unique(yi[tr], return_inverse=True)
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=500, n_jobs=JOBS, random_state=0,
                                class_weight="balanced").fit(X[tr], ytr)
    chnops = np.array([set(k for k in mc.parsear(f)[0] if k != "_carga") <= set("CHNOPS") for f in g])
    rng = np.random.default_rng(0)
    test = rng.choice(te[chnops[te]], size=min(N_TEST, chnops[te].sum()), replace=False)
    forms = list(g[test])
    truth = clean(y[test])
    return {"forms": forms, "main": truth, "accepted": [{t} for t in truth], "rf": rf, "classes": classes[seen],
            "input": "R2C", "knn": knn_fit(d.hill.iloc[tr].tolist(), y[tr]), "rng": rng}


def set_t2(d):
    """1,000 unlisted RefMet formulas, with the released classifier."""
    import joblib
    sys.path.insert(0, str(mc.BASE / "classifier"))
    pkg = joblib.load(mc.BASE / "classifier/lipid_classifier.joblib")
    L = pkg["levels"]["CATEGORY"]
    p = pd.read_csv(mc.RES / "99_unlisted_predictions.csv")
    ok = [i for i, f in enumerate(p.formula) if set(k for k in mc.parsear(f)[0] if k != "_carga") <= set("CHNOPS")]
    rng = np.random.default_rng(0)
    pick = rng.choice(ok, size=min(N_TEST, len(ok)), replace=False)
    t = p.iloc[pick]
    L["model"].n_jobs = JOBS
    return {"forms": t.formula.tolist(), "main": t.refmet_category.to_numpy(object),
            "accepted": [set(a.split("|")) for a in t.accepted], "rf": L["model"], "classes": L["classes"],
            "input": pkg["input_list"], "knn": knn_fit(d.hill.tolist(), d.CATEGORY), "rng": rng}


def main():
    log = mc.logger("108_mass_search")
    show = lambda t: log(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("108 — SEARCH FIRST FROM A MASS. POST HOC.")
    d, _ = mc.load_entries()
    SPACES.update(spaces())
    for s, (mass, _, _) in SPACES.items():
        log(f"space {s}: {len(mass):,} compositions")

    allm, alld, allc, allp = [], [], [], []
    for tag, build in (("T1", set_t1), ("T2", set_t2)):
        t = build(d)
        forms, accepted, main_cat = t["forms"], t["accepted"], t["main"]
        mass = np.array([m15.masa_de(mc.parsear(f)[0]) for f in forms])
        family = rc.family_groups(np.array(forms))
        log(f"\n######## {tag}: {len(forms):,} items; categories: {pd.Series(main_cat).value_counts().to_dict()}")
        known = predictions(set(forms), t["rf"], t["classes"], t["input"], t["knn"])
        for m in MODELS:
            h = np.mean([apply_model(m, [f], known) in a for f, a in zip(forms, accepted)])
            log(f"formula known: {m} accuracy {100 * h:.2f} %")
        # measurements: neutral first, with the noise draws of script 36 for T1
        jobs = []
        for k, (sc, ions) in enumerate(SCEN.items()):
            rng = t["rng"] if sc == "neutral" else np.random.default_rng([k, int(tag[1])])
            names = list(ions)
            true_ion = rng.integers(0, len(names), len(mass)) if len(names) > 1 else np.zeros(len(mass), int)
            add = np.array([ions[names[i]] for i in true_ion])
            for ppm in PPMS:
                mz = (mass + add) * (1 + rng.normal(0, ppm, len(mass)) * 1e-6)
                jobs.append((sc, ppm, [(m, ions, ppm) for m in mz]))
        for sc, ppm, args in jobs:
            with Pool(JOBS) as pool:                     # fork: SPACES inherited
                got = pool.map(candidates, args, chunksize=4)
            searches = [search_variants(h) for _, h in got]
            need = set().union(*(set(e) for e, _ in got),
                               *(set(f) for s in searches for _, f in s.values()))
            pred = predictions(need, t["rf"], t["classes"], t["input"], t["knn"])
            preds = [methods(s, e, pred) for s, (e, _) in zip(searches, got)]
            n = len(forms)
            for s in ("G nearest", "G pooled", "C nearest", "C pooled", "all valid"):
                if s == "all valid":
                    ncomp = [len(e) for e, _ in got]
                    cov = {"with_candidates": 100 * np.mean([bool(e) for e, _ in got]),
                           "true_formula_among": 100 * np.mean([f in e for f, (e, _) in zip(forms, got)])}
                else:
                    sets = [set(x[s][0]) for x in searches]
                    one = np.array([len(c) == 1 for c in sets])
                    right = np.array([bool(c & a) for c, a in zip(sets, accepted)])
                    ncomp = [len(x[s][1]) for x in searches]
                    cov = {"with_candidates": 100 * np.mean([bool(c) for c in sets]),
                           "true_category_among": 100 * right.mean(),
                           "single_category_share": 100 * one.mean(),
                           "single_category_precision": 100 * right[one].mean() if one.any() else np.nan,
                           "true_formula_among": 100 * np.mean([f in x[s][1] for f, x in zip(forms, searches)])}
                allc.append({"set": tag, "scenario": sc, "ppm": ppm, "space": s, "n": n,
                             "median_compositions": float(np.median(ncomp)), **cov})
            res, diffs = score(preds, main_cat, accepted, family,
                               ["G nearest", "G pooled", "C nearest", "C pooled"])
            allm.append(res.assign(set=tag, scenario=sc, ppm=ppm))
            alld.append(diffs.assign(set=tag, scenario=sc, ppm=ppm))
            allp.append(pd.DataFrame(preds).assign(set=tag, scenario=sc, ppm=ppm, formula=forms))
            log(f"\n=== {tag} | {sc} | {ppm} ppm ({len(need):,} candidate formulas)")
            show(pd.DataFrame([c for c in allc if (c["set"], c["scenario"], c["ppm"]) == (tag, sc, ppm)])
                 .drop(columns=["set", "scenario", "ppm", "n"]))
            show(res[["method", "accuracy", "acc_low", "acc_high", "balanced_accuracy"]])
            pd.concat(allm).to_csv(mc.RES / "108_mass_methods.csv", index=False)
            pd.concat(alld).to_csv(mc.RES / "108_mass_differences.csv", index=False)
            pd.DataFrame(allc).to_csv(mc.RES / "108_mass_candidates.csv", index=False)
    pd.concat(allp).to_csv(mc.RES / "108_mass_predictions.csv.gz", index=False)
    log("\nDONE")


if __name__ == "__main__":
    main()
