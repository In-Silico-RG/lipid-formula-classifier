#!/usr/bin/env python
"""
116_extract_ions.py — Surviving precursor peaks of lipid spectra, as measured m/z of known formula
(docs/10_followup_analyses_plan.md, part 2). POST HOC.

Usage:  python 116_extract_ions.py <folder with the four .msp files of data/MANIFEST.csv>
Output: results/116_measured_ions.csv, results/116_extract_ions.log
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merged_common as mc  # noqa: E402

m22 = mc._load("m22", "22_extract_spectra_formulas.py")
s112 = mc._load("s112", "112_independent_baselines.py")

WINDOW = 0.02   # Da around the recorded precursor
MASS = {"C": 12.0, "H": 1.00782503, "N": 14.003074, "O": 15.9949146, "P": 30.973762, "S": 31.972071}
IONS = {"M+H": 1.007276, "M+NH4": 18.033823, "M+Na": 22.989218, "M+K": 38.963158,
        "M-H": -1.007276, "M+Cl": 34.969402, "M+HCOO": 44.998201, "M+CH3COO": 59.013851}
LIBS = {"PNNL-LIPIDS-POSITIVE": "GNPS", "PNNL-LIPIDS-NEGATIVE": "GNPS", "HCE-CELL-LYSATE-LIPIDS": "GNPS",
        "MassBank_NISTformat": "MassBank"}


def peaks(rec):
    for i, line in enumerate(rec):
        if line.lower().startswith("num peaks"):
            for x in rec[i + 1:]:
                p = x.replace(";", " ").split()
                if len(p) >= 2:
                    yield float(p[0]), float(p[1])
            return


def main():
    folder = Path(sys.argv[1])
    log = mc.logger("116_extract_ions")
    d, _ = mc.load_entries()
    maj = d.groupby("hill").CATEGORY.agg(lambda x: x.value_counts().index[0]).to_dict()
    truth = {n: t for n, task, t in s112.sets(maj) if n in ("GNPS", "MassBank")}
    manifest = pd.read_csv(mc.DATOS / "MANIFEST.csv").set_index("file").sha256.to_dict()
    rows = []
    for lib, setname in LIBS.items():
        path = folder / f"{lib}.msp"
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == manifest[f"spectra/{lib}.msp"], lib
        n = dict.fromkeys(("records", "in set", "ion kept", "precursor peak"), 0)
        for rec in m22.registros(path):
            g = lambda k: m22.campo(rec, k)
            n["records"] += 1
            if lib.startswith("PNNL"):
                x = m22.neutra_pnnl(g("NAME")) if g("NAME") else None
                f = x[1] if x else None
            elif lib.startswith("MassBank"):
                f = g("Formula") if g("Spectrum_type") == "MS2" else None
            else:
                f = g("FORMULA")
            e = mc.parsear(f)[0] if f else None
            if e is None or e.get("_carga", 0) or not set(e) - {"_carga"} <= set(MASS):
                continue
            f = mc.hill(e)
            if f not in truth[setname]:
                continue
            n["in set"] += 1
            ion = (g("PRECURSORTYPE") or g("Precursor_type") or "").replace("[", "").replace("]", "").rstrip("+-")
            rec_mz = g("PRECURSORMZ")
            if ion not in IONS or not rec_mz or not rec_mz.split()[0].replace(".", "", 1).isdigit():
                continue
            n["ion kept"] += 1
            rec_mz = float(rec_mz.split()[0])
            near = [(i, mz) for mz, i in peaks(rec) if abs(mz - rec_mz) <= WINDOW]
            if not near:
                continue
            n["precursor peak"] += 1
            ion_mass = sum(MASS[k] * v for k, v in e.items() if k != "_carga") + IONS[ion]
            mz = max(near)[1]
            rows.append((setname, lib, f, ion, mz, ion_mass, 1e6 * (rec_mz - ion_mass) / ion_mass))
        log(f"{lib}: sha256 ok; " + ", ".join(f"{k} {v:,}" for k, v in n.items()))
    r = pd.DataFrame(rows, columns=["set", "library", "formula", "adduct", "mz", "calculated", "recorded_ppm"])
    t = r.groupby(["set", "formula", "adduct"], as_index=False).agg(
        mz=("mz", "median"), calculated=("calculated", "first"), records=("mz", "size"),
        library=("library", "first"))
    t["ppm"] = 1e6 * (t.mz - t.calculated) / t.calculated
    t["category"] = [sorted(truth[s][f])[0] if maj.get(f) not in truth[s][f] else maj[f]
                     for s, f in zip(t["set"], t.formula)]
    t["accepted"] = ["|".join(sorted(truth[s][f])) for s, f in zip(t["set"], t.formula)]
    t.to_csv(mc.RES / "116_measured_ions.csv", index=False)
    for s, g in t.groupby("set"):
        a = g.ppm.abs()
        log(f"\n{s}: {len(g):,} items, {g.formula.nunique():,} formulas of {len(truth[s]):,} in the set; "
            f"|error| median {a.median():.2f} ppm, 90 % {a.quantile(.9):.2f}, within 5 ppm {100 * (a <= 5).mean():.1f} %, "
            f"within 10 ppm {100 * (a <= 10).mean():.1f} %\n  adducts {g.adduct.value_counts().to_dict()}"
            f"\n  categories {g.category.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
