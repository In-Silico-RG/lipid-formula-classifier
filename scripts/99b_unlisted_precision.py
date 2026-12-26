#!/usr/bin/env python
"""
99b_unlisted_precision.py — Precision of the classifier per predicted category on the RefMet
lipid formulas not listed in LIPID MAPS. A prediction is correct if it is any category that
RefMet gives the formula, as in 99_unlisted_formulas.py.

Input:  results/99_unlisted_predictions.csv
Output: results/99_unlisted_precision.csv
"""
from pathlib import Path

import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"


def main():
    p = pd.read_csv(RES / "99_unlisted_predictions.csv")
    p["correct"] = [pred in acc.split("|") for pred, acc in zip(p["pred model"], p.accepted)]
    t = p.groupby("pred model").correct.agg(predictions="size", correct="sum").reset_index()
    t = t.rename(columns={"pred model": "predicted_category"})
    t["precision_percent"] = (100 * t.correct / t.predictions).round(1)
    t.to_csv(RES / "99_unlisted_precision.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
