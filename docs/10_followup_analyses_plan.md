# 10 — Follow-up analyses for the referee report of jcim_v5 — plan

## Objective
Follow-up computations, and check one malformed formula (CH160) among the unlisted formulas.

## Status
FIXED 2026-12-30, before any classifier or search score of scripts 116_* was computed. ALL POST HOC.

Results (2026-12-30): `results/116_*`.

Already known when this was written: every score of scripts 99, 105, 111, 112 and 115; the category
breakdown of the unlisted formulas; the CH160 row; and a profile of the precursor m/z values of the four
spectral libraries (no category score).

## 1. Implausible formulas among the 21,836 unlisted (116_local)
- Criterion: neutral formula with more hydrogen than a saturated molecule can hold,
  H > 2C + 2 + N + P - X (X = halogens).
- Reported separately, not counted as errors: non-integer rings-plus-double-bonds (ions written without
  their charge sign).
- Effect: accuracy and balanced accuracy of every method of scripts 99 and 105 with and without the
  formulas that meet the criterion. Published files are not changed.

## 2. From a measured m/z (116_extract, 116_mass)
- The repository holds no MS1 data. What exists: MS2 libraries. Their recorded PrecursorMZ is often the
  calculated value, so it is NOT used as a measurement.
- Measurement used: the m/z of the most intense peak of the MS2 peak list within 0.02 Da of the recorded
  precursor (the surviving precursor ion). It is not an MS1 peak; MassBank peak lists may have been
  recalibrated by their depositors. Its error against the ion calculated from the formula is reported.
- Records: files of `data/MANIFEST.csv` (same SHA-256). GNPS (PNNL, HCE) and MassBank lipid formulas,
  sets and category truth exactly as in script 44. CHNOPS, neutral, adducts
  [M+H]+, [M+NH4]+, [M+Na]+, [M+K]+, [M-H]-, [M+Cl]-, [M+HCOO]-, [M+CH3COO]-.
- Item = (set, formula, adduct); measured m/z = median over its records.
- Search windows: +-10 ppm (primary) and +-5 ppm. Adduct: unknown within the ion mode (primary), known.
- Candidates and methods: functions of script 108 (all valid formulas; search G and COMP_DB nearest or
  pooled; classifier, rules, 5-NN; search then each).
- Classifier (RF balanced, R2C, seed 0) and 5-NN: LIPID MAPS without any entry whose formula is in the set.
  COMP_DB is a fixed LIPID MAPS list and still holds the test formulas, so that search is favoured.
- Accuracy, balanced accuracy (categories >= 20 items), 95 % bootstrap over formula families, 2,000
  resamples. No answer = wrong.

## 3. Glycerolipids among the unlisted formulas (116_local)
From stored predictions only: predicted categories, RefMet main class and subclass, carbons, oxygens,
double bonds, and whether the composition lies inside the range of LIPID MAPS glycerolipids
(carbons, oxygens, rings plus double bonds; same elements). Descriptive.

## 4. Curated entries and relatives (116_local, 116_relatives)
- The LIPID MAPS download has no flag for computer-generated entries. Proxy, declared now:
  "literature-supported" = the entry has a CITATION, KEGG, HMDB, LipidBank or Cayman identifier.
  Narrower variant: CITATION only.
- On those entries: upper limit per entry (category, main class), and accuracy of the stored out-of-fold
  predictions (formula split, seed 0, `40_oof_R2C_{A,C}_RF-weighted.npz`; family and series splits,
  `111_splits_predictions.npz`, mean of seeds 0-2). Models are still trained on all entries.
- Independent sets (GNPS, MassBank, NIST, category; NIST class): final model, seeds 0-2, refitted with
  (a) the set's formulas withheld (check against 112), (b) also every formula one step away
  (+-CH2, +-C2H4, +-H2), (c) also every formula of the same homologous series (same heteroatoms and
  rings plus double bonds, any number of carbons).

## Decisions
- All variants are reported; none is chosen after seeing results.

## References
`docs/08_hard_test_baselines_plan.md`, `docs/09_search_comparator_plan.md`.
