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
| `data/` | the datasets of the paper (formula table, LIPID MAPS entries, artificial non-lipids, formulas of the independent sets), described in `README.md` there; the source databases are not redistributed: `MANIFEST.csv` lists them and `download_data.sh` fetches them |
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
| `115_search_hard_tests.py` | composition search of `105` under the same tests (rules in `docs/09_search_comparator_plan.md`) → `results/115_*` | the data of script `112`; `data/comp_db_2026-11-16.zip`; `results/111_splits_predictions.npz`, `results/112_independent_predictions.csv` |

## Follow-up analyses

Post hoc; rules in `docs/10_followup_analyses_plan.md`.

| Script | What it does | Needs |
|---|---|---|
| `108_mass_search.py` | search, then classify, from a simulated mass; its functions are used by `116_mass.py` | the data of script `105`; the released classifier |
| `116_extract_ions.py` | precursor peaks of lipid MS2 spectra → `results/116_measured_ions.csv` | the four `.msp` files of `data/MANIFEST.csv` |
| `116_mass.py` | category from a measured m/z → `results/116_mass_*` | `results/116_measured_ions.csv`; data of `105` and `112`; many cores |
| `116_local.py` | implausible unlisted formulas, glycerolipids, literature-supported entries → `results/116_*` | `40_oof_R2C_{A,C}_RF-weighted.npz` (written by `40_models.py`); `data/structures_extended.sdf`, RefMet file |
| `116_relatives.py` | independent sets with close relatives removed from training → `results/116_relatives.*` | data of `112`; many cores |

## Figures drawn from the results

| Script | What it does | Needs |
|---|---|---|
| `113_graphical_abstract_jcim.py` | graphical abstract → `figures/graphical_abstract.{pdf,png}` | `data/lmsd_extended.csv`; `results/99_unlisted_predictions.csv` |
| `114_fig_carbon_descriptors.py` | carbon-number descriptors → `figures/fig_carbon_descriptors.pdf` | `results/93_ablation_*.csv` |

## Archive

A copy of the repository and the trained classifier are archived at Zenodo:
https://doi.org/10.5281/zenodo.25841188.

## Licence

MIT (code, `LICENSE`). Derived datasets, result files (`results/`) and the trained classifier:
Creative Commons Attribution 4.0 (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). The
source databases keep their own licences (`data/README.md`) and are not redistributed.

One result file is **not covered by CC BY 4.0**: `results/116_measured_ions.csv`, the precursor m/z read
from GNPS and MassBank spectra. Its MassBank rows (column `set`) are shared under CC BY-SA, as the
source records; its GNPS rows keep the terms of their source libraries.

Some datasets of `data/` also keep the licence of their source: MassBank formulas (CC BY-SA), GNPS
formulas (source terms) and the HMDB test set (CC BY-NC 4.0). See `data/README.md`.
