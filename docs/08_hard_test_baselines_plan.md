# 08 — Simple methods against the final model on the hard tests — plan

## Objective
Referees ask whether the final model (random forest, 500 trees, balanced weights, R2C) beats simple
methods when the test is hard: related formulas kept together, and independent sets.

## Status
FIXED 2026-12-26, before any result of scripts 111 and 112.

Results: `results/111_*`, `results/112_*`.

POST HOC. Already known when this was written: the final model's scores under the family and series
splits (script 90) and on the independent sets (script 44); every method's scores under the split by
formula (script 40); nearest neighbours, rules and classifier on the independent sets had also been computed
in unpublished exploratory work, not read by the author of this plan. Not a pre-registered test.

## Methods (all of them reported)
| Name | Definition (code reused) | Seeds | Tasks |
|---|---|---|---|
| final model | `review_common.rf_weighted`, R2C | 0, 1, 2 | category, class |
| 1-NN, 5-NN | standardised T12, as `40_models.py` | deterministic | category, class |
| chemical rules | five rules (`40_models.rules`, same as script 99), R2 | deterministic | category |
| boosted trees | XGBoost 500 trees, R2C, plain and balanced (`40_models.model_factories`) | 0, 1, 2 | category, class |
| RF on R1 | Mitchell's 13 descriptors (`21_r1_mitchell_exact`), forest of 500 trees, balanced and plain | 0, 1, 2 | category, class |
| look-up / most common label | label of the formula in the training part, else the most common (`40_models.baseline_oof`) | deterministic | category, class |

All settings are the defaults used in the paper. Nothing is tuned here. When a test formula is never in
training (all the tests below), the look-up table is the same as the most common label.

## Data
- LIPID MAPS entries of `merged_common.load_entries` (49,966), `data/lmsd_extended.csv`. The audit of
  scripts 54/55 changes only the non-lipid layer of `master.parquet` (lipid detection), which none of the
  two tasks here reads.
- Splits (script 90): 5-fold StratifiedGroupKFold, seeds 0, 1, 2; groups = connected formula families
  (`family_groups`) and homologous series (`series_key`).
- Independent sets (script 44): GNPS (formulas with a category), MassBank lipid formulas, NIST SRM 1950;
  the formulas of each set are removed from training. Truth = any label of the formula in the set.
  Category on the three sets; main class on NIST only. Lipid detection is not part of this plan.

## Check before comparing
The final model must give the published values (family split 91.22 / 72.53; series 94.95 / 82.38;
GNPS 95.23, MassBank 87.55, NIST 98.58 and 86.52) within 0.05 points. If not, stop and report.

## Metrics and intervals
- Splits: accuracy (primary), balanced accuracy, macro F1, over all labels; the class task also macro F1
  over classes with >= 20 entries. Value = mean over the three seeds.
- Independent sets: accuracy (primary) and balanced accuracy. For balanced accuracy a formula counts
  under its LIPID MAPS majority label if accepted, else the first accepted label; labels with >= 20
  formulas in the set.
- 95 % percentile intervals by bootstrap over formula families (`family_groups`: of all entries for the
  splits, of the set's formulas for the independent sets), 2,000 resamples, seed 0. Differences
  final model minus method are paired (same resamples). In a resample, the mean over labels uses the
  labels present in it. Intervals are conditional on the fitted models.
- Families are the unit under both splits.

## Reading the result, declared now
Per test and metric: the final model **wins** over a method if the interval of the difference is above
zero, **loses** if it is below zero, and is otherwise **not distinguished**. No correction for multiple
comparisons; every comparison is listed, losses included.

## Fixes after the first run
- 2026-12-26: no change to methods or rules. The first cluster jobs were cancelled and resubmitted with
  OMP_NUM_THREADS=16 because XGBoost ran on one thread; the values already printed were identical in the rerun.
