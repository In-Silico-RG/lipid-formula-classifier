# lipid-formula-classifier

Lipid classification from the molecular formula alone: LIPID MAPS category and main class,
lipid detection, 95 % prediction sets (Mondrian conformal prediction) and a check of whether the
formula resembles any known lipid. Code, results and trained classifier of the paper by
Edwin R. Buelvas, Wilson Castro, Himer Ávila-George and Aldo F. Combariza, Universidad de Sucre.

## Use the classifier

1. `conda env create -f environment.yml` (Python 3.11, scikit-learn 1.8.0, XGBoost 3.2.0; CPU only).
2. Download `lipid_classifier.joblib` (297 MB) from the
   [v1.0.0 release](https://github.com/In-Silico-RG/lipid-formula-classifier/releases/tag/v1.0.0)
   into `classifier/`. SHA-256:
   `1a6026d51ea1bf62b6308cd1623e2937abd8e2b2455be78d907d2e2448fcae7f`.
3. Then:

```python
from classifier.predict import LipidClassifier
LipidClassifier().predict("C44H82NO8P")
```

It returns, for the category, the main class and lipid detection, the most probable label, its
probability and the 95 % prediction set, plus whether the formula resembles any known lipid.

## Layout

| Folder | Contents |
|---|---|
| `classifier/` | `predict.py` and the feature code it shares with training (`features.py`, `detectors.py`) |
| `scripts/` | the whole pipeline. `01`–`29`: data, upper limit, leakage and benchmark analyses; `merged_common.py` and `30`–`55`: the protocol of the paper (`docs/PIPELINE_SPEC.md`); `49` trains the released classifier |
| `results/` | the log and table written by each script; every number of the paper traces to one of them |
| `figures/` | figures of the paper |
| `data/` | sources are not redistributed (licences, size): `README.md` and `MANIFEST.csv` list them and `download_data.sh` fetches them; `NIST/` and `HMDB/` hold small versioned pieces |
| `reproducibility/` | `reproduce_merged.sh` (pipeline in order), `cluster/` (SLURM jobs); see `RUN_ON_A_CLUSTER.md` |

## Lipid formulas not listed in LIPID MAPS

| Script | What it does | Needs |
|---|---|---|
| `99_unlisted_formulas.py` | category of RefMet lipid formulas that LIPID MAPS does not list, against simple comparisons → `results/99_unlisted_*` | the released classifier; `data/master_before_audit.parquet` (written by `55_exclude_audited.py`); the RefMet file listed in `data/MANIFEST.csv` |
| `99b_unlisted_precision.py` | precision of each predicted category → `results/99_unlisted_precision.csv` | `results/99_unlisted_predictions.csv` |
| `100_figure_unlisted.py` | figure and table of that test → `figures/m8_unlisted.pdf`, `results/tab_unlisted.tex` | `results/99_unlisted_*` |
| `105_composition_baseline.py` | head-group + sum-composition search on the same formulas, with our rules and with LIPID MAPS COMP_DB (post hoc) → `results/105_*` | `results/99_unlisted_*`; `data/comp_db_2026-11-16.zip` |
| `110_table_unlisted.py` | table of that test, with the search → `results/tab_unlisted_search.tex` | `results/99_unlisted_*`, `results/105_*` |

`results/99_unlisted_predictions.csv` includes lipid category names of RefMet (Metabolomics
Workbench, https://www.metabolomicsworkbench.org/databases/refmet/). They are used with
attribution, keep the terms of their source and are **not covered by the CC BY licence** below.

## Simple methods under the strict tests

Post hoc comparison; rules in `docs/08_hard_test_baselines_plan.md`.

| Script | What it does | Needs |
|---|---|---|
| `111_hard_splits_baselines.py` | final model against simple methods, split by formula family and by series → `results/111_*` | `data/lmsd_extended.csv`; hours of CPU (boosted trees) |
| `112_independent_baselines.py` | the same methods on the GNPS, MassBank and NIST sets → `results/112_*` | the data of script `44`; `results/44_external_R2C_RF-weighted_predictions.csv` |

## Licence

MIT (code, `LICENSE`). Derived datasets, result files (`results/`) and the trained classifier:
Creative Commons Attribution 4.0 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The
source databases keep their own licences (`data/README.md`) and are not redistributed.
