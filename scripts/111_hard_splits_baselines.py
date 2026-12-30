#!/usr/bin/env python
"""
111_hard_splits_baselines.py — Simple methods against the final model under the family and series splits.
Protocol (fixed before any result): docs/08_hard_test_baselines_plan.md. POST HOC.

Same data, groups, folds and seeds as 90_homologous_split.py; methods reused from 40_models.py,
review_common.py and merged_common.py. Intervals: paired bootstrap over formula families.

Usage:  python 111_hard_splits_baselines.py [--jobs=16] [--smoke]
Output: results/111_splits_methods.csv, 111_splits_differences.csv, 111_splits.log, 111_splits_predictions.npz
"""
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import merged_common as mc  # noqa: E402
import review_common as rc  # noqa: E402

SMOKE = "--smoke" in sys.argv
JOBS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--jobs=")), 16)
BOOT = 2000
FINAL = "final model (RF balanced, R2C)"


def load_m40():
    """40_models.py reads its options from the command line when it is imported."""
    argv, sys.argv = sys.argv, ["40_models.py", "--set=R2C", f"--jobs={JOBS}"]
    try:
        return mc._load("m40", "40_models.py")
    finally:
        sys.argv = argv


m40 = load_m40()
rc.JOBS = JOBS


def methods(task):
    """{name: (kind, factory, fit_kw, input list, seeds)}; kind 'model' or a baseline of 40_models."""
    f = m40.model_factories()
    seeds = mc.SEEDS
    out = {FINAL: ("model", rc.rf_weighted, None, "R2C", seeds),
           "1-NN (T12)": ("model", f["kNN-1"][0], None, "T12", [0]),
           "5-NN (T12)": ("model", f["kNN-5"][0], None, "T12", [0]),
           "boosted trees (R2C)": ("model", *f["XGB"], "R2C", seeds),
           "boosted trees balanced (R2C)": ("model", *f["XGB-weighted"], "R2C", seeds),
           "RF balanced on Mitchell R1": ("model", rc.rf_weighted, None, "R1", seeds),
           "RF plain on Mitchell R1": ("model", rc.rf_plain, None, "R1", seeds),
           "look-up / most common label": ("look-up table", None, None, None, seeds)}
    if task == "category":
        out["chemical rules"] = ("chemical rules", None, None, None, [0])
    return out


class Boot:
    """Paired bootstrap over families. Labels are integers 0..K-1; `hit` marks a correct prediction."""

    def __init__(self, family, truth, k, bal_labels=None, big=None, n_boot=BOOT):
        _, self.fam = np.unique(family, return_inverse=True)
        self.n, self.k = self.fam.max() + 1, k
        self.y = truth
        rng = np.random.default_rng(0)
        W = np.array([np.bincount(rng.integers(0, self.n, self.n), minlength=self.n) for _ in range(n_boot)])
        self.W = np.vstack([np.ones(self.n), W]).astype(float)        # row 0 = point estimate
        self.bal_labels = np.arange(k) if bal_labels is None else np.asarray(bal_labels)
        self.big = big
        self.S = self.W @ self.table(truth, None)

    def table(self, labels, mask):
        T = np.zeros((self.n, self.k))
        m = np.ones(len(labels), bool) if mask is None else mask
        np.add.at(T, (self.fam[m], labels[m]), 1)
        return T

    def metrics(self, pred, hit, f1=True):
        """{metric: vector of length 1 + n_boot}."""
        TP = self.W @ self.table(self.y, hit)
        out = {"accuracy": 100 * TP.sum(1) / self.S.sum(1)}
        with np.errstate(invalid="ignore", divide="ignore"):
            S, T = self.S[:, self.bal_labels], TP[:, self.bal_labels]
            out["balanced_accuracy"] = 100 * np.nanmean(np.where(S > 0, T / S, np.nan), axis=1)
            if f1:
                D = self.S + self.W @ self.table(pred, None)
                F = np.where(D > 0, 2 * TP / D, np.nan)
                out["macro_f1"] = 100 * np.nanmean(F, axis=1)
                if self.big is not None:
                    out["macro_f1_classes_ge20"] = 100 * np.nanmean(F[:, self.big], axis=1)
        return out


def summarise(vals, final, tag):
    """vals: {method: {metric: vector}} -> method rows and paired-difference rows (final - method)."""
    rows, diffs = [], []
    for m, v in vals.items():
        for k, x in v.items():
            lo, hi = np.percentile(x[1:], [2.5, 97.5])
            rows.append({**tag, "method": m, "metric": k, "value": x[0], "low": lo, "high": hi})
            if m != final:
                d = vals[final][k] - x
                lo, hi = np.percentile(d[1:], [2.5, 97.5])
                diffs.append({**tag, "method": m, "metric": k, "final_minus_method": d[0], "low": lo, "high": hi,
                              "final_model": "wins" if lo > 0 else "loses" if hi < 0 else "not distinguished"})
    return rows, diffs


PUBLISHED = {("family", "category"): 91.22, ("family", "class"): 72.53,
             ("series", "category"): 94.95, ("series", "class"): 82.38}


def main():
    log = mc.logger("111_splits")
    log("111 — SIMPLE METHODS UNDER THE FAMILY AND SERIES SPLITS (docs/08_hard_test_baselines_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    if SMOKE:
        d = d.sample(2500, random_state=0).reset_index(drop=True)
    forms = d.hill.to_numpy()
    X = mc.features(d.hill.tolist(), sets=["R1", "R2", "R2C", "T12"])
    keys = {f: rc.series_key(f) for f in pd.Series(forms).drop_duplicates()}
    ids = {k: i for i, k in enumerate(sorted(set(keys.values()), key=str))}
    groups = {"family": rc.family_groups(forms), "series": np.array([ids[keys[f]] for f in forms])}
    log(f"entries {len(d):,}; formulas {len(keys):,}; families {len(np.unique(groups['family'])):,}; "
        f"series {len(ids):,}; jobs {JOBS}; smoke {SMOKE}")

    rows, diffs, store = [], [], {}
    for task, col in (("category", "CATEGORY"), ("class", "MAIN_CLASS")):
        labels, y = np.unique(d[col].to_numpy(), return_inverse=True)
        big = np.flatnonzero(np.bincount(y) >= 20) if task == "class" else None
        boot = Boot(groups["family"], y, len(labels), big=big, n_boot=200 if SMOKE else BOOT)
        for split, g in groups.items():
            vals = {}
            for name, (kind, make, fit_kw, inp, seeds) in methods(task).items():
                t0, per = time.time(), []
                for s in (seeds[:1] if SMOKE else seeds):
                    if kind == "model":
                        p = mc.oof(make, X[inp], y, g, s, fit_kw=fit_kw)
                    else:
                        lab = m40.baseline_oof(kind, d[col].to_numpy(), g, forms, X["R2"], s)
                        unknown = sorted(set(lab) - set(labels))
                        assert not unknown or SMOKE, unknown
                        p = np.minimum(np.searchsorted(labels, lab.astype(str)), len(labels) - 1)
                    store[f"{task}|{split}|{name}|{s}"] = labels[p]
                    per.append(boot.metrics(p, p == y))
                vals[name] = {k: np.mean([v[k] for v in per], axis=0) for k in per[0]}
                log(f"  {task:8s} {split:6s} {name:32s} " + "  ".join(f"{k} {v[0]:6.2f}" for k, v in vals[name].items())
                    + f"  [{time.time() - t0:.0f} s]")
                if name == FINAL and not SMOKE:
                    got, want = vals[name]["accuracy"][0], PUBLISHED[(split, task)]
                    log(f"    CHECK final model: {got:.2f} against published {want:.2f}")
                    if abs(got - want) > 0.05:
                        raise SystemExit("final model does not reproduce the published value: stop")
            r, df = summarise(vals, FINAL, {"task": task, "split": split})
            rows += r
            diffs += df
            pd.DataFrame(rows).to_csv(mc.RES / "111_splits_methods.csv", index=False)
            pd.DataFrame(diffs).to_csv(mc.RES / "111_splits_differences.csv", index=False)
            np.savez_compressed(mc.RES / "111_splits_predictions.npz", **store)
    log("\nPAIRED DIFFERENCES, final model minus method (points, 95 % interval over families)")
    log(pd.DataFrame(diffs).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    log("DONE")


if __name__ == "__main__":
    main()
