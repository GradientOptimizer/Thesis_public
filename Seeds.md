# Seeds

One seed per source of randomness (Bouthillier et al., 2021, App. A, p. 14). Every stage uses the same train/test
split: `EDA_Python` exports it (`data/train.csv`, `data/test.csv`) and `ml_cv.load_split_data(seed=0)` asserts that
seed 0 reproduces it.

## Model building

| Notebook | Source of randomness | Seed |
|---|---|---|
| `EDA_Python` | Train/test split (20% test, stratified by cohort × outcome) | 0 |
| `CFA_R_M3_M4` | Sign-flip test of the leukocyte triple product (`B_SIGN` draws) | 2026 |
| `CFA_R_M3_M4` | Bootstrap of loadings, AVE and CR (`bootstrapLavaan`) | 2026 |
| `LPA_R_M3_M4` | Random-start check; bootstrap likelihood-ratio test | 2026 |
| `FMM_R_M3_M4` | FMM random starts; LPA comparison; pseudo-class draws | 2026 |

## Machine learning (`ML_<feature set>_<model>`, `PCA_all`, `PCA_vif`)

| Source of randomness | Seed | Where |
|---|---|---|
| Train/test split | 0 | `SEED_SPLIT` (all notebooks except `PCA_vif` and `ML_PCA_vif_*`, see below) |
| Outer folds (`RepeatedStratifiedKFold`, 5 × 3) | 42 | `SEED_FOLDS` (`PCA_vif`, `ML_PCA_vif_*`: read from `results/cv_splits_seeds.csv`) |
| Inner CV, model randomness (`saga`, XGBoost subsampling, GPC optimizer restarts) | 67 | `SEED_INNER` (EN, XGBoost, KNN, GPC) |
| Forests and the tuning rule's bootstrap SE | 67 | `SEED_FOREST` (random forest) |
| Permutation importance, SHAP background, test-set bootstrap CIs | 69 | `SEED_CI` / `SEED_PERM` |
| PCA parallel analysis | 69 | `SEED_PA` (`PCA_all`, `PCA_vif`) |
| FMM random starts in the fold fits (`bridge/fit_fmm.R`) | 2026 | `SEED_FMM`; second round uses 2027 |
| CFA fold fits | — | deterministic |

**`PCA_vif` and `ML_PCA_vif_*` do not re-split.** They read the exported `data/train.csv` and `data/test.csv`
(`ml_cv.load_exported_data()`), assert that the patients equal the split-0 sets saved in `results/split_seeds.csv` and
put the rows in that order, and take the 15 outer folds from `results/cv_splits_seeds.csv`
(`ml_cv.saved_outer_splits()`). So no split or fold seed is used there, the patients, test set and folds are the same
as every other feature set's (checked: identical to `load_split_data(seed=0)` + `outer_splits(seed=42)`), and reading
the exported files is further evidence that every stage uses the same split (decided 2026-12-05).

## Shared code defaults

`ml/ml_cv.py` and `ml/forest_pruning.py` default to `SEED = 2026`; every current notebook passes its seeds
explicitly. Model classes (`ml/xgb_model.py`, `knn_model.py`, `gpc_model.py`) default to 67.

## Other notebooks

| Notebook(s) | Seeds |
|---|---|
| `Calibration_Curves` | none: reads the saved CV and test predictions (`results/{cv,test}_*_seeds_predictions.csv`); no refits, resampling or bootstrap |
| `NonInferiority_Tests` | none: reads the saved fold AUCs (`results/cv_*_seeds.csv`) and fold sizes (`cv_splits_seeds.csv`); no refits, resampling or bootstrap |
| `ExVal_Preprocessing` | 69 + copy index (0–19): multiple imputation of the exval data (`IterativeImputer` posterior draws and the censored-tPSA draws) |
| `seed2026/` (archive, including the pruning study `ML_raw_RandomForest*_2026seed`) | 2026 for everything, old split; frozen, do not re-execute |
| `old versions/ML_raw_RandomForest_OOB_unique` (archived 2026-12-06) | 0, 42, 67, 69 (same as the main analysis) |

Archived files carry the suffix `_2026seed`: `seed2026/data/{train,test,cleaning_log}_2026seed.csv`,
`seed2026/ml/ml_cv_2026seed.py`, the pruning study's results (`seed2026/results/cv_splits_2026seed.csv`,
`*_raw_randomforest*_2026seed.csv`, `rf_models/raw_2026seed/`). Exception: `seed2026/results/` files from the earlier
seed-2026 runs keep their old names (the folder marks them). Every move and rename is in `seed2026/ARCHIVE_LOG.json`.
The current `data/train.csv` and `data/test.csv` are the split-0 files.
