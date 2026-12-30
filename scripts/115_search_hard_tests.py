#!/usr/bin/env python
"""
115_search_hard_tests.py — Composition search (script 105) under the tests of scripts 111 and 112.
Rules in docs/09_search_comparator_plan.md (fixed before any score). POST HOC.

No model is fitted: final-model and chemical-rule predictions are those stored by 111 and 112. Light; runs on a laptop.

Usage:  python 115_search_hard_tests.py
Output: results/115_search_methods.csv, 115_search_differences.csv, 115_search_coverage.csv, .log
"""
import io
import sys
import zipfile

import numpy as np
import pandas as pd

import merged_common as mc
import review_common as rc

s105 = mc._load("s105", "105_composition_baseline.py")
s111 = mc._load("s111", "111_hard_splits_baselines.py")
s112 = mc._load("s112", "112_independent_baselines.py")
FINAL = s111.FINAL
NONE = "none"
SEARCHES = ("G-train", "C-train", "G", "C")


# ------------------------------------------------------------------ references with the rule of each candidate
class Recorder(s105.Space):
    """Space of script 105 that also records which rule (category, head group, chains) gave each candidate."""

    def __init__(self, queries):
        super().__init__(queries)
        self.rules = {}                                   # composition -> {(category, rule): fewest extra O}

    def put(self, c, cat, extra):
        if c not in self.q:
            return
        f = sys._getframe(1)
        v = f.f_locals
        if f.f_code.co_name == "acylated":
            rule = ("acyl", v["core"], v["k"])
        elif cat == s105.SP:
            rule = (f.f_lineno, v.get("h"))
        elif cat == s105.ST:
            rule = (f.f_lineno, v["cj"])
        elif cat == s105.PR:
            rule = (f.f_lineno, v.get("p"))
        else:                                             # fatty acyls written directly in grammar()
            n, d = v["n"], v["d"]
            rule = (f.f_lineno,) + ((v["h"] - 2 * n + 2 * d, v["nn"], v["o"]) if "nn" in v else ())
        r = self.rules.setdefault(c, {})
        r[cat, rule] = min(extra, r.get((cat, rule), extra))


def grammar_rules(queries):
    old = s105.Space
    made = []

    class Keep(Recorder):
        def __init__(self, q):
            Recorder.__init__(self, q)
            made.append(self)

    # Recorder was built on the original class; only the name used by grammar() is replaced
    s105.Space = Keep
    try:
        s105.grammar(queries)
    finally:
        s105.Space = old
    return made[0].rules


def compdb_rules(queries):
    q = set(queries)
    with zipfile.ZipFile(s105.COMPDB) as z:
        d = pd.read_csv(io.BytesIO(z.read("COMP_DB_tsv/COMP_DB.tsv")), sep="\t")
    out = {}
    for head, part in d.groupby("headgroup"):
        hit, _ = one_head(part, q)
        for c, cats in hit.items():
            for cat, extra in cats.items():
                out.setdefault(c, {})[cat, head] = extra
    return out


def one_head(part, q):
    """s105.comp_db restricted to the rows of one head group (same category map and extra-oxygen rule)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("COMP_DB_tsv/COMP_DB.tsv", part.to_csv(sep="\t", index=False))
    old = s105.COMPDB
    s105.COMPDB = buf
    try:
        return s105.comp_db(q)
    finally:
        s105.COMPDB = old


def candidates(rules, comps, attested=None):
    """[{category: fewest extra O}] per query; only rules in `attested` when given."""
    out = []
    for c in comps:
        cats = {}
        for (cat, rule), extra in rules.get(c, {}).items():
            if attested is None or (cat, rule) in attested:
                cats[cat] = min(extra, cats.get(cat, extra))
        out.append(cats)
    return out


def attest(rules, train_pairs):
    """Rules that generate at least one (training composition, category)."""
    return {(cat, rule) for c, y in train_pairs for (cat, rule) in rules.get(c, {}) if cat == y}


def search_preds(refs, comps, model, rules_pred, train_pairs):
    """{method: predictions} and {search: found mask} for one block of test formulas."""
    preds, found = {}, {}
    for s in SEARCHES:
        table = refs[s[0]]
        cands = candidates(table, comps, attest(table, train_pairs) if s.endswith("train") else None)
        alone = s105.choose(cands)
        tied = s105.choose(cands, prefer=model)
        found[s] = np.array([bool(c) for c in cands])
        preds[f"search {s}"] = np.where(found[s], alone, NONE)
        preds[f"{s} then model"] = s105.then(alone, model)
        preds[f"{s} then rules"] = s105.then(alone, rules_pred)
        preds[f"{s} (ties model) then model"] = s105.then(tied, model)
    return preds, found


class Boot(s111.Boot):
    """s111.Boot with one extra last label, 'no candidate', that has no F1 of its own."""

    def metrics(self, pred, hit, f1=True):
        out = super().metrics(pred, hit, f1=False)
        if f1:
            TP = self.W @ self.table(self.y, hit)
            D = self.S + self.W @ self.table(pred, None)
            with np.errstate(invalid="ignore", divide="ignore"):
                out["macro_f1"] = 100 * np.nanmean(np.where(D > 0, 2 * TP / D, np.nan)[:, :-1], axis=1)
        return out


def summarise(vals, tag):
    rows, diffs = s111.summarise(vals, FINAL, tag)
    for d in diffs:
        d["a"], d["b"], d["a_minus_b"] = "final model", d.pop("method"), d.pop("final_minus_method")
        d["verdict_for_a"] = d.pop("final_model")
    for s in SEARCHES:
        for k in vals[FINAL]:
            x = vals[f"{s} then model"][k] - vals[f"search {s}"][k]
            lo, hi = np.percentile(x[1:], [2.5, 97.5])
            diffs.append({**tag, "metric": k, "low": lo, "high": hi, "a": f"{s} then model", "b": f"search {s}",
                          "a_minus_b": x[0], "verdict_for_a": "wins" if lo > 0 else "loses" if hi < 0
                          else "not distinguished"})
    return rows, diffs


def check(log, name, got, want):
    log(f"  CHECK {name}: final model {got:.2f} against published {want:.2f}")
    if abs(got - want) > 0.05:
        raise SystemExit("final model does not reproduce the published value: stop")


def report(log, vals):
    for m, v in vals.items():
        log(f"  {m:32s} " + "  ".join(f"{k} {x[0]:6.2f} [{np.percentile(x[1:], 2.5):.2f}, "
                                      f"{np.percentile(x[1:], 97.5):.2f}]" for k, x in v.items()))


def main():
    log = mc.logger("115_search")
    log("115 — COMPOSITION SEARCH UNDER THE STRICT TESTS (docs/09_search_comparator_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    hill = d.hill.to_numpy()
    cat = d.CATEGORY.to_numpy()
    labels = np.unique(cat)
    all_lab = np.append(labels, NONE)                     # "none" last
    assert set(s105.ORDER) <= set(labels)
    y = np.searchsorted(labels, cat)

    def code(p):
        ix = {v: i for i, v in enumerate(all_lab)}
        return np.array([ix[v] for v in p])

    queries = sorted(set(hill))
    for _, task, truth in s112.sets(d.groupby("hill").CATEGORY.agg(lambda x: x.value_counts().index[0]).to_dict()):
        queries += [f for f in truth if task == "category"]
    comp_of = {f: s105.comp(f) for f in set(queries)}
    comps = list(comp_of.values())
    refs = {"G": grammar_rules(comps), "C": compdb_rules(comps)}

    # the recorded rules must give exactly the candidates of script 105
    for key, want in (("G", s105.grammar(comps)), ("C", s105.comp_db(comps)[0])):
        got = candidates(refs[key], comps)
        assert got == [want.get(c, {}) for c in comps], key
    log("  CHECK candidates with all rules identical to script 105: G and C")

    hcomp = [comp_of[f] for f in hill]
    keys = {f: rc.series_key(f) for f in pd.Series(hill).drop_duplicates()}
    ids = {k: i for i, k in enumerate(sorted(set(keys.values()), key=str))}
    groups = {"family": rc.family_groups(hill), "series": np.array([ids[keys[f]] for f in hill])}
    stored = np.load(mc.RES / "111_splits_predictions.npz", allow_pickle=True)

    rows, diffs, cover = [], [], []
    boot = Boot(groups["family"], y, len(all_lab))
    for split, g in groups.items():
        per = {}
        for seed in mc.SEEDS:
            model = stored[f"category|{split}|{FINAL}|{seed}"].astype(object)
            rules_pred = stored[f"category|{split}|chemical rules|0"].astype(object)
            preds = {m: np.empty(len(d), dtype=object) for m in ()}
            found = {}
            for tr, te in mc.splits(y, g, seed):
                pairs = set(zip((hcomp[i] for i in tr), cat[tr]))
                p, fd = search_preds(refs, [hcomp[i] for i in te], model[te], rules_pred[te], pairs)
                for m, v in p.items():
                    preds.setdefault(m, np.empty(len(d), dtype=object))[te] = v
                for s, v in fd.items():
                    found.setdefault(s, np.zeros(len(d), bool))[te] = v
            preds = {FINAL: model, "chemical rules": rules_pred, **preds}
            for m, p in preds.items():
                per.setdefault(m, []).append(boot.metrics(code(p), p == cat))
            cover += [{"test": f"{split} split", "seed": seed, "search": s, "coverage": 100 * v.mean()}
                      for s, v in found.items()]
        vals = {m: {k: np.mean([v[k] for v in vs], axis=0) for k in vs[0]} for m, vs in per.items()}
        log(f"\n######## {split} split, category: {len(d):,} entries")
        check(log, split, vals[FINAL]["accuracy"][0], s111.PUBLISHED[(split, "category")])
        report(log, vals)
        r, df = summarise(vals, {"test": f"{split} split"})
        rows += r
        diffs += df

    old = pd.read_csv(mc.RES / "112_independent_predictions.csv")
    old = old[old.level == "category"]
    maj = d.groupby("hill").CATEGORY.agg(lambda x: x.value_counts().index[0]).to_dict()
    for setname, task, truth in s112.sets(maj):
        if task != "category":
            continue
        forms = list(truth)
        assert len(forms) == s112.SIZES[setname]
        acc = [truth[f] for f in forms]
        main_lab = [maj.get(f) if maj.get(f) in truth[f] else sorted(truth[f])[0] for f in forms]
        yi = np.searchsorted(labels, main_lab)
        assert list(labels[yi]) == main_lab
        counts = np.bincount(yi, minlength=len(all_lab))
        boot = Boot(rc.family_groups(np.array(forms)), yi, len(all_lab), bal_labels=np.flatnonzero(counts >= 20))
        keep = ~d.hill.isin(set(forms)).to_numpy()
        pairs = {(hcomp[i], cat[i]) for i in np.flatnonzero(keep)}
        o = old[old["set"] == setname]

        def got(method, seed):
            return o[(o.method == method) & (o.seed == seed)].set_index("formula").predicted[forms] \
                .to_numpy(object)

        per = {}
        for seed in mc.SEEDS:
            model, rules_pred = got(FINAL, seed), got("chemical rules", 0)
            preds, found = search_preds(refs, [comp_of[f] for f in forms], model, rules_pred, pairs)
            preds = {FINAL: model, "chemical rules": rules_pred, **preds}
            for m, p in preds.items():
                hit = np.array([v in a for v, a in zip(p, acc)])
                per.setdefault(m, []).append(boot.metrics(code(p), hit, f1=False))
        cover += [{"test": setname, "seed": 0, "search": s, "coverage": 100 * v.mean()} for s, v in found.items()]
        vals = {m: {k: np.mean([v[k] for v in vs], axis=0) for k in vs[0]} for m, vs in per.items()}
        log(f"\n######## {setname}, category: {len(forms):,} formulas; {int((~keep).sum()):,} entries withheld")
        check(log, setname, vals[FINAL]["accuracy"][0], s112.PUBLISHED[(setname, "category")])
        report(log, vals)
        r, df = summarise(vals, {"test": setname})
        rows += r
        diffs += df

    cover = pd.DataFrame(cover).groupby(["test", "search"], sort=False).coverage.mean().reset_index()
    pd.DataFrame(rows).to_csv(mc.RES / "115_search_methods.csv", index=False)
    pd.DataFrame(diffs).to_csv(mc.RES / "115_search_differences.csv", index=False)
    cover.to_csv(mc.RES / "115_search_coverage.csv", index=False)
    log("\nCOVERAGE (% of test entries or formulas with a candidate)")
    log(cover.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("\nPAIRED DIFFERENCES a - b (points, 95 % interval over families)")
    log(pd.DataFrame(diffs)[["test", "a", "b", "metric", "a_minus_b", "low", "high", "verdict_for_a"]]
        .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("DONE")


if __name__ == "__main__":
    main()
