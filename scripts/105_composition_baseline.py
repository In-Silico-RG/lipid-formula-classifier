#!/usr/bin/env python
"""
105_composition_baseline.py — Head group + sum composition search as a baseline for script 99.
Rules: the grammar coded below, fixed before any score (POST HOC, the test set had been seen).

Two search spaces: G, the grammar coded here; C, LIPID MAPS COMP_DB as distributed (data/comp_db_2026-11-16.zip).
The classifier, rules and kNN predictions on the unlisted formulas are read from results/99_unlisted_predictions.csv.
Nothing new is trained beyond the comparison models of script 99.

    python 105_composition_baseline.py
Output: results/105_*.csv and results/105_composition_baseline.log
"""
import hashlib
import io
import re
import sys
import zipfile
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import merged_common as mc
import review_common as rc

s99 = mc._load("s99", "99_unlisted_formulas.py")
COMPDB = mc.DATOS / "comp_db_2026-11-16.zip"
FA, GL, GP, PR, SP, ST = ("Fatty Acyls", "Glycerolipids", "Glycerophospholipids", "Prenol Lipids",
                          "Sphingolipids", "Sterol Lipids")
ORDER = [GP, SP, GL, ST, PR, FA]
RANK = {c: i for i, c in enumerate(ORDER)}


# ------------------------------------------------------------------ compositions: (C, H, N, O, P, S)
def comp(formula):
    e = {k: int(v or 1) for k, v in re.findall(r"([A-Z][a-z]?)(\d*)", formula)}
    if not set(e) <= set("CHNOPS"):
        return (formula,)          # halogens etc.: no head-group rule, never found
    return tuple(e.get(k, 0) for k in "CHNOPS")


def add(*cs):
    return tuple(map(sum, zip(*cs)))


def chain_sums(k, chains):
    out = {(0, 0)}
    for _ in range(k):
        out = {(a + n, b + d) for a, b in out for n, d in chains}
    return out


CHAINS = [(n, d) for n in range(2, 37) for d in range(0, max(0, min(6, n // 2 - 1)) + 1)]
SUMS = {k: sorted(chain_sums(k, CHAINS)) for k in (1, 2, 3, 4)}
ACYL = [(n, 2 * n - 2 * d - 2, 0, 1, 0, 0) for n, d in SUMS[1]]

HEX, HEXNAC, DHEX = comp("C6H10O5"), comp("C8H13NO5"), comp("C6H10O4")
NEUAC, NEUGC = comp("C11H17NO8"), comp("C11H17NO9")
HPO3, SO3, IP = comp("HO3P"), comp("O3S"), comp("C6H11O8P")


class Space:
    """Candidates of the query compositions only: {composition: {category: fewest extra oxygens}}."""

    def __init__(self, queries):
        self.q = set(queries)
        self.hit = {}

    def put(self, c, cat, extra):
        if c in self.q:
            h = self.hit.setdefault(c, {})
            h[cat] = min(extra, h.get(cat, extra))


def acylated(sp, core, k, cat, max_ox, max_ether=0):
    cC, cH, cN, cO, cP, cS = core
    for N, D in SUMS[k]:
        C, H, O = cC + N, cH + 2 * N - 2 * D - 2 * k, cO + k
        for e in range(max_ether + 1):
            for ox in range(max_ox + 1):
                sp.put((C, H + 2 * e, cN, O - e + ox, cP, cS), cat, ox)


def grammar(queries):
    sp = Space(queries)
    # fatty acyls, 0-4 extra O
    for x in range(5):
        for n, d in SUMS[1]:
            for c, h, nn, o in ((n, 2 * n - 2 * d, 0, 2), (n, 2 * n + 2 - 2 * d, 0, 1), (n, 2 * n - 2 * d, 0, 1),
                                (n, 2 * n + 2 - 2 * d, 0, 0), (n, 2 * n - 1 - 2 * d, 1, 0)):
                sp.put((c, h, nn, o + x, 0, 0), FA, x)
        for n, d in SUMS[2]:
            sp.put((n, 2 * n - 2 * d, 0, 2 + x, 0, 0), FA, x)          # wax ester
            sp.put((n, 2 * n - 2 * d - 2, 0, 4 + x, 0, 0), FA, x)      # FAHFA
    amino = ["C2H5NO2", "C3H7NO2", "C3H7NO3", "C5H9NO2", "C5H11NO2", "C4H9NO3", "C3H7NO2S", "C6H13NO2", "C4H8N2O3",
             "C4H7NO4", "C5H10N2O3", "C6H14N2O2", "C5H9NO4", "C5H11NO2S", "C6H9N3O2", "C9H11NO2", "C6H14N4O2",
             "C9H11NO3", "C11H12N2O2"]                                   # 19: Leu and Ile share one formula
    for f in ["H3N", "C2H7NO", "C2H7NO3S", "C7H15NO3", "C21H36N7O16P3S"] + amino:
        acylated(sp, comp(f), 1, FA, 4)
    # glycerolipids
    G = comp("C3H8O3")
    for k in (1, 2, 3):
        acylated(sp, G, k, GL, 2, min(2, k))
    glyco = [add(G, HEX), add(G, HEX, HEX), add(G, HEX, HEX, HEX), add(G, comp("C6H10O7S")),
             add(G, comp("C6H8O6")), comp("C10H21NO5"), comp("C10H21NO6")]
    for core in glyco:
        for k in (1, 2):
            acylated(sp, core, k, GL, 2, min(2, k))
    # glycerophospholipids
    PA, PE, PG, PI = comp("C3H9O6P"), comp("C5H14NO6P"), comp("C6H15O8P"), comp("C9H19O11P")
    heads = [PA, comp("C8H20NO6P"), PE, add(PE, comp("CH2")), add(PE, comp("C2H4")), comp("C6H14NO8P"),
             comp("C7H16NO8P"), PG, PI, add(PI, HPO3), add(PI, HPO3, HPO3), add(PI, HPO3, HPO3, HPO3),
             add(PG, HPO3), add(PA, comp("CH2")), add(PA, comp("C2H4")), comp("C12H21N3O13P2")]
    for core in heads:
        for k in (1, 2):
            acylated(sp, core, k, GP, 2, min(2, k))
    acylated(sp, PE, 3, GP, 2, 2)
    for k in (1, 2, 3, 4):
        acylated(sp, comp("C9H22O13P2"), k, GP, 2, min(2, k))
    # sphingolipids
    pc, pe = comp("C5H12NO3P"), comp("C2H6NO3P")
    mipc = add(IP, HEX)
    heads = {(0, 0, 0, 0, 0, 0), HPO3, pc, pe, IP, mipc, add(mipc, IP), add(HEX, SO3), add(HEX, HEX, SO3)}
    for a in range(1, 5):
        for b in range(3):
            for c in range(2):
                for s in range(4):
                    for g in range(2):
                        heads.add(add(*[HEX] * a, *[HEXNAC] * b, *[DHEX] * c, *[NEUAC] * s, *[NEUGC] * g,
                                      (0,) * 6))
    base = [(n, d) for n in range(14, 27) for d in range(4)]
    cer = sorted({(n + a, d + da) for n, d in base for a, da in SUMS[1]})
    backbones = []
    for x in range(1, 5):
        ex = max(0, x - 2)
        backbones += [((n, 2 * n + 3 - 2 * d, 1, x, 0, 0), ex) for n, d in base]
        backbones += [((n, 2 * n + 1 - 2 * d, 1, x + 1, 0, 0), ex) for n, d in cer]
    for c, ex in backbones:
        for h in heads:
            sp.put(add(c, h), SP, ex)
    for x in range(1, 5):                                               # O-acylceramides
        for N, D in sorted({(n + a, d + da) for n, d in cer for a, da in SUMS[1]}):
            sp.put((N, 2 * N - 1 - 2 * D, 1, x + 2, 0, 0), SP, max(0, x - 2))
    # sterol lipids
    conj = [comp(f) for f in ("C2H3NO", "C2H5NO2S", "O3S", "C6H8O6", "C6H10O5", "C8H13NO5")]
    sets = [(r, add((0,) * 6, *c)) for r in range(3) for c in combinations_with_replacement(conj, r)]
    for n in (18, 19, 21) + tuple(range(23, 31)):
        for d in range(9):
            for x in range(1, 9):
                for r, cj in sets:
                    c = add((n, 2 * n - 6 - 2 * d, 0, x, 0, 0), cj)
                    sp.put(c, ST, 0)
                    if r <= 1:
                        for ac in ACYL:
                            sp.put(add(c, ac), ST, 0)
    # prenol lipids
    for k in range(2, 25):
        for h in (8 * k + 2, 8 * k + 4):
            for p in range(3):
                sp.put(add((5 * k, h, 0, 1, 0, 0), *[HPO3] * p, (0,) * 6), PR, 0)
    for u in range(1, 16):
        sp.put((9 + 5 * u, 14 + 8 * u, 0, 4, 0, 0), PR, 0)
        sp.put((11 + 5 * u, 8 + 8 * u, 0, 2, 0, 0), PR, 0)
        sp.put((8 + 5 * u, 8 + 8 * u, 0, 2, 0, 0), PR, 0)
    for f in ("C27H46O2", "C28H48O2", "C29H50O2", "C27H40O2", "C28H42O2", "C29H44O2",
              "C20H30O", "C20H28O", "C20H28O2"):
        sp.put(comp(f), PR, 0)
    for h in range(48, 65, 2):
        for o in range(7):
            sp.put((40, h, 0, o, 0, 0), PR, 0)
    return sp.hit


def comp_db(queries):
    with zipfile.ZipFile(COMPDB) as z:
        d = pd.read_csv(io.BytesIO(z.read("COMP_DB_tsv/COMP_DB.tsv")), sep="\t")
    cat_of = {**{h: FA for h in "FA CAR CoA NAE NAT".split()},
              **{h: GL for h in "MG DG TG MGDG DGDG SQDG DGTS DGTA DGCC".split()},
              **{h: GP for h in "BMP CL PA PC PE PEth PG PI PIP PS PT".split()},
              **{h: ST for h in ("ST", "CE")}}
    sphingo = re.compile(r"Cer|SM$|SPB|MIPC|M\(IP\)2C")
    sp = Space(queries)
    for head, abbrev, formula in zip(d.headgroup, d.abbrev, d.formula):
        cat = cat_of.get(head) or (SP if sphingo.search(head) else None)
        assert cat, head
        m = re.search(r";O(\d*)", abbrev)
        x = int(m.group(1) or 1) if m else 0
        sp.put(comp(formula), cat, 0 if cat == ST else max(0, x - 2) if cat == SP else x)
    return sp.hit, sorted(set(d.formula))


def choose(cands, prefer=None, order_only=False):
    """One category per formula (plan, 'One category per formula'); None if nothing was found."""
    out = np.empty(len(cands), dtype=object)
    for i, c in enumerate(cands):
        if c:
            if prefer is not None and prefer[i] in c:
                out[i] = prefer[i]
            else:
                out[i] = min(c, key=lambda k: (0 if order_only else c[k], RANK[k]))
    return out


def then(search, fallback):
    return np.array([f if s is None else s for s, f in zip(search, fallback)], dtype=object)


# ------------------------------------------------------------------ scoring (as script 99)
def score(forms, y, hit, family, subset, keep):
    """Metrics of every method on the formulas in `subset & keep`; bootstrap over the families of script 99."""
    use = subset & keep
    n = pd.Series(y[use]).value_counts()
    scored = sorted(n[n >= s99.MIN_FORMULAS].index)
    masks = np.array([(y == c) & use for c in scored])

    def bal(h, w):
        return 100 * np.mean((masks * (w * h)).sum(1) / (masks * w).sum(1))

    def acc(h, w):
        return 100 * (w * use * h).sum() / (w * use).sum()

    _, fam = np.unique(family, return_inverse=True)
    rng = np.random.default_rng(0)
    bb, aa = {m: [] for m in hit}, {m: [] for m in hit}
    for _ in range(s99.BOOT):
        w = np.bincount(rng.integers(0, fam.max() + 1, fam.max() + 1), minlength=fam.max() + 1)[fam]
        if ((masks * w).sum(1) == 0).any():
            continue
        for m, h in hit.items():
            bb[m].append(bal(h, w))
            aa[m].append(acc(h, w))
    one = np.ones(len(forms))
    rows = []
    for m, h in hit.items():
        rows.append({"method": m, "formulas": int(use.sum()), "categories": len(scored),
                     "balanced_accuracy": bal(h, one), "bal_low": np.percentile(bb[m], 2.5),
                     "bal_high": np.percentile(bb[m], 97.5), "accuracy": acc(h, one),
                     "acc_low": np.percentile(aa[m], 2.5), "acc_high": np.percentile(aa[m], 97.5)})
    pairs = [("classifier", m) for m in hit if m != "classifier"]
    for s in ("G", "C"):
        pairs += [(f"{s} then classifier", m) for m in (f"search {s}", f"{s} then rules", f"{s} then kNN-5")]
    for s in ("G", "C"):                        # tie-breaking by the classifier (sensitivity b and c)
        t = f"search {s} (ties classifier) then classifier"
        pairs += [(t, m) for m in (f"search {s} (ties rules) then rules", f"{s} then classifier", f"{s} then rules")]
    diffs = []
    for a, b in pairs:
        d = {"a": a, "b": b}
        for tag, f, boot in (("bal", bal, bb), ("acc", acc, aa)):
            d[f"{tag}_diff"] = f(hit[a], one) - f(hit[b], one)
            d[f"{tag}_low"], d[f"{tag}_high"] = np.percentile(np.array(boot[a]) - np.array(boot[b]), [2.5, 97.5])
        diffs.append(d)
    return pd.DataFrame(rows), pd.DataFrame(diffs), scored


def in_silico_sterols(forms, y):
    ref = pd.read_csv(s99.REFMET, low_memory=False)
    ref.columns = [c.strip() for c in ref.columns]
    ref = ref[ref.super_class.isin(s99.CATS) & ref.formula.notna()].copy()
    ref["hill"] = [None if why else mc.hill(e) for e, why in map(mc.parsear, ref.formula)]
    ref["silico"] = (ref.main_class.fillna("") + ref.sub_class.fillna("")).str.contains("(In-silico)", regex=False)
    only = ref.groupby("hill").silico.all().to_dict()
    return np.array([c == ST and only[f] for f, c in zip(forms, y)])


def main():
    log = mc.logger("105_composition_baseline")
    show = lambda t: log(t.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("105 — HEAD GROUP + SUM COMPOSITION SEARCH")
    log("POST HOC: the test set had been seen before the grammar was written. Not a pre-registered test.")
    log("CIRCULARITY: RefMet names many species with the same shorthand grammar, so a search is favoured here.")
    log(f"COMP_DB sha256 {hashlib.sha256(COMPDB.read_bytes()).hexdigest()}\nRefMet sha256 {s99.sha(s99.REFMET)}")

    p = pd.read_csv(mc.RES / "99_unlisted_predictions.csv")
    forms = p.formula.tolist()
    y = p.refmet_category.to_numpy(object)
    acc = [set(a.split("|")) for a in p.accepted]
    family = rc.family_groups(np.array(forms))
    queries = [comp(f) for f in forms]

    _, compdb_forms = comp_db([])
    G = grammar(queries + [comp(f) for f in compdb_forms])
    C, _ = comp_db(queries)
    log(f"\nCheck: {sum(comp(f) in G for f in compdb_forms):,} of {len(compdb_forms):,} COMP_DB formulas "
        "are generated by grammar G")

    stored = {"classifier": p["pred model"].to_numpy(object), "rules": p["pred chemical rules"].to_numpy(object),
              "kNN-1": p["pred nearest neighbours k=1 (T12)"].to_numpy(object),
              "kNN-5": p["pred nearest neighbours k=5 (T12)"].to_numpy(object)}
    preds, cands = dict(stored), {}
    for s, table in (("G", G), ("C", C)):
        cands[s] = [table.get(comp(f), {}) for f in forms]
        alone = choose(cands[s])
        preds[f"search {s}"] = alone
        for m in ("classifier", "rules", "kNN-5"):
            preds[f"{s} then {m}"] = then(alone, stored[m])
        preds[f"search {s}, order only"] = choose(cands[s], order_only=True)
        preds[f"search {s}, ties by classifier"] = choose(cands[s], prefer=stored["classifier"])
        preds[f"search {s}, ties by rules"] = choose(cands[s], prefer=stored["rules"])
        preds[f"search {s} (ties classifier) then classifier"] = then(preds[f"search {s}, ties by classifier"],
                                                                     stored["classifier"])
        preds[f"search {s} (ties rules) then rules"] = then(preds[f"search {s}, ties by rules"], stored["rules"])
    hit = {m: np.array([v in a for v, a in zip(pr, acc)]) for m, pr in preds.items()}

    silico = in_silico_sterols(forms, y)
    poly = y == "Polyketides"
    subsets = {"all": np.ones(len(forms), bool), "no polyketides": ~poly,
               "no in-silico sterols": ~silico, "no polyketides, no in-silico sterols": ~poly & ~silico}
    log(f"\nformulas {len(forms):,}; polyketides {poly.sum()}; sterol formulas only (In-silico) in RefMet "
        f"{silico.sum():,} of {(y == ST).sum():,}")

    cov = []
    for s in ("G", "C"):
        found = np.array([bool(c) for c in cands[s]])
        recall = np.array([bool(set(c) & a) for c, a in zip(cands[s], acc)])
        ncat = np.array([len(c) for c in cands[s]])
        for sub, mk in subsets.items():
            for cat in ["all"] + sorted(set(y[mk])):
                g = mk & ((y == cat) if cat != "all" else True)
                cov.append({"search": s, "subset": sub, "category": cat, "formulas": int(g.sum()),
                            "coverage": 100 * found[g].mean(), "candidate_recall": 100 * recall[g].mean(),
                            "one_category": 100 * (ncat[g] == 1).mean(),
                            "mean_categories": ncat[g & found].mean() if (g & found).any() else 0})
    cov = pd.DataFrame(cov)
    cov.to_csv(mc.RES / "105_coverage.csv", index=False)
    log("\nCOVERAGE (%): any candidate; a RefMet category among the candidates; exactly one candidate category")
    show(cov[cov.subset == "all"].drop(columns="subset"))

    everything = np.ones(len(forms), bool)
    allm, alld = [], []
    for sub, mk in subsets.items():
        for where, keep in (("overall", everything),
                            ("covered by G", np.array([bool(c) for c in cands["G"]])),
                            ("covered by C", np.array([bool(c) for c in cands["C"]])),
                            ("not covered by G", np.array([not c for c in cands["G"]])),
                            ("not covered by C", np.array([not c for c in cands["C"]]))):
            res, diffs, scored = score(forms, y, hit, family, mk, keep)
            allm.append(res.assign(subset=sub, on=where))
            alld.append(diffs.assign(subset=sub, on=where))
            log(f"\n=== {sub} | {where}: {res.formulas.iloc[0]:,} formulas, {len(scored)} categories ===")
            show(res.drop(columns=["formulas", "categories"]))
            log("differences a - b (points, 95 % interval)")
            show(diffs[diffs.a.isin(["classifier", "G then classifier", "C then classifier"])
                       & ~diffs.b.str.contains("order only|ties")])
            show(diffs[diffs.a.str.contains("ties")])
    pd.concat(allm).to_csv(mc.RES / "105_methods.csv", index=False)
    pd.concat(alld).to_csv(mc.RES / "105_differences.csv", index=False)

    rows = []
    for cat in sorted(set(y)):
        g = y == cat
        for where, keep in (("overall", everything), ("covered by G", np.array([bool(c) for c in cands["G"]])),
                            ("not covered by G", np.array([not c for c in cands["G"]])),
                            ("covered by C", np.array([bool(c) for c in cands["C"]])),
                            ("not covered by C", np.array([not c for c in cands["C"]]))):
            k = g & keep
            rows.append({"category": cat, "on": where, "formulas": int(k.sum()),
                         **{m: 100 * h[k].mean() if k.any() else np.nan for m, h in hit.items()}})
    percat = pd.DataFrame(rows)
    percat.to_csv(mc.RES / "105_per_category.csv", index=False)
    cols = ["category", "on", "formulas", "classifier", "rules", "kNN-5", "search G", "G then classifier",
            "G then rules", "search C", "C then classifier", "C then rules"]
    log("\nACCURACY BY CATEGORY (%)")
    show(percat[cols])

    pd.DataFrame({"formula": forms, "refmet_category": y, "accepted": p.accepted, "in_silico_sterol": silico,
                  "candidates G": ["|".join(sorted(c)) for c in cands["G"]],
                  "candidates C": ["|".join(sorted(c)) for c in cands["C"]],
                  **{f"pred {k}": preds[k] for k in ("search G", "search C")}}
                 ).to_csv(mc.RES / "105_predictions.csv", index=False)



if __name__ == "__main__":
    main()
