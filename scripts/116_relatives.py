#!/usr/bin/env python
"""
116_relatives.py — Independent sets with close relatives removed from training
(docs/10_followup_analyses_plan.md, part 4). Final model (RF balanced, R2C), seeds 0-2. POST HOC.

Usage:  python 116_relatives.py --jobs=16
Output: results/116_relatives.csv, 116_relatives.log
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")
import merged_common as mc  # noqa: E402
import review_common as rc  # noqa: E402

JOBS = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--jobs=")), 16))
s111 = mc._load("s111", "111_hard_splits_baselines.py")
s112 = mc._load("s112", "112_independent_baselines.py")


def main():
    log = mc.logger("116_relatives")
    log("116 — INDEPENDENT SETS WITH RELATIVES REMOVED (docs/10_followup_analyses_plan.md). POST HOC.")
    d, _ = mc.load_entries()
    X = mc.features(d.hill.tolist(), sets=["R2C"])["R2C"]
    hill = d.hill.to_numpy()
    series = np.array([str(rc.series_key(f)) for f in hill])
    maj = {c: d.groupby("hill")[c].agg(lambda x: x.value_counts().index[0]).to_dict()
           for c in ("CATEGORY", "MAIN_CLASS")}
    rows = []
    for setname, task, truth in s112.sets(maj["CATEGORY"]):
        col = "CATEGORY" if task == "category" else "MAIN_CLASS"
        forms = list(truth)
        acc = [truth[f] for f in forms]
        Xte = mc.features(forms, sets=["R2C"])["R2C"]
        exact = set(forms)
        step = exact | {r for f in forms for r in rc.relatives(f)}
        ser = {str(rc.series_key(f)) for f in forms}
        variants = {"formulas withheld": np.isin(hill, list(exact)),
                    "and one-step relatives": np.isin(hill, list(step)),
                    "and homologous series": np.isin(hill, list(exact)) | np.isin(series, list(ser))}
        main_lab = [maj[col].get(f) if maj[col].get(f) in truth[f] else sorted(truth[f])[0] for f in forms]
        all_lab = np.unique(np.concatenate([d[col].to_numpy().astype(str), main_lab]))
        yi = np.searchsorted(all_lab, main_lab)
        counts = np.bincount(yi, minlength=len(all_lab))
        boot = s111.Boot(rc.family_groups(np.array(forms)), yi, len(all_lab), bal_labels=np.flatnonzero(counts >= 20))
        log(f"\n######## {setname}, {task}: {len(forms):,} formulas")
        base = None
        for name, drop in variants.items():
            keep = ~drop
            labels, ytr = np.unique(d[col].to_numpy()[keep], return_inverse=True)
            per = []
            for s in mc.SEEDS:
                m = RandomForestClassifier(n_estimators=500, n_jobs=JOBS, random_state=s,
                                           class_weight="balanced").fit(X[keep], ytr)
                p = labels[m.predict(Xte).astype(int)]
                hit = np.array([v in a for v, a in zip(p, acc)])
                per.append(boot.metrics(np.searchsorted(all_lab, p.astype(str)), hit, f1=False))
            v = {k: np.mean([x[k] for x in per], axis=0) for k in per[0]}
            base = base or v
            train = set(hill[keep])
            left = 100 * np.mean([any(r in train for r in rc.relatives(f)) for f in forms])
            row = {"set": setname, "level": task, "training": name, "formulas": len(forms),
                   "entries_removed": int(drop.sum()), "percent_with_relative_in_training": left,
                   "labels_left": len(labels)}
            for k, x in v.items():
                row[k] = x[0]
                row[f"{k}_low"], row[f"{k}_high"] = np.percentile(x[1:], [2.5, 97.5])
                dif = x - base[k]
                row[f"{k}_diff"] = dif[0]
                row[f"{k}_diff_low"], row[f"{k}_diff_high"] = np.percentile(dif[1:], [2.5, 97.5])
            rows.append(row)
            log(f"  {name:24s} removed {int(drop.sum()):6,} entries; relative left {left:5.1f} %; " +
                "; ".join(f"{k} {row[k]:.2f} (diff {row[f'{k}_diff']:+.2f}, {row[f'{k}_diff_low']:+.2f} to "
                          f"{row[f'{k}_diff_high']:+.2f})" for k in v))
            pd.DataFrame(rows).to_csv(mc.RES / "116_relatives.csv", index=False)
    log("\nDONE")


if __name__ == "__main__":
    main()
