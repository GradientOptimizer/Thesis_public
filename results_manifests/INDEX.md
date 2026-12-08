# Results snapshots, progress and open items

Read this first in any new session. Plan: `C:\Users\Bush\.claude\plans\pasted-content-id-c687-i-am-cryptic-crab.md`
(organize, verify and document the project before the external validation; approved 2026-12-06).

- Tools: `tools/snapshot_results.py` (manifest + backup), `tools/diff_snapshots.py` (compare two manifests).
- Backups: `C:\Jan Bush Files\Thesis_results_backups\<name>\` (outside the project).
- Restore point for everything below: git commit `16758a6` ("Update 14 Safety commit before cleanup").

## Progress

| Step | Item | Status | Updated |
|---|---|---|---|
| 0 | Safety commit (`.gitignore`, notebooks, `ml/`, docs, `data/`, results CSV/JSON) | done: `16758a6` | 2026-12-06 |
| 1 | Snapshot tools, this INDEX.md | done (tested: baseline manifest, self-diff 0 changes) | 2026-12-06 |
| 2 | Audit of `results/` | done | 2026-12-06 |
| 2.1 | Baseline snapshot | done: `2026-12-06_1641_before_audit.tsv` (1,111 files) | 2026-12-06 |
| 2.2 | Reader/writer map (`tools/results_map.py` → `results_map.tsv`, `writer_map.json`) | done | 2026-12-06 |
| 2.3 | Notebook outputs vs CSVs (`tools/audit_notebooks.py` → `audit_notebooks.tsv`) | done | 2026-12-06 |
| 2.4 | Saved models reproduce test predictions (`tools/check_saved_models.py`) | done | 2026-12-06 |
| 2.5 | R notebooks vs bridge estimates | done | 2026-12-06 |
| 2.6 | Spot reruns: `ML_FA_M4_ElasticNet`, `ML_FA_M4_RandomForest` | done: both reproduce (see Snapshots) | 2026-12-06 |
| 3 | Archive (M3 random forests, orphans) | done: 24 items moved (142 files), logged in `seed2026/ARCHIVE_LOG.json` | 2026-12-06 |
| 4 | `Estimates_Results.md` | done (`tools/make_estimates_results.py`; value-by-value check; finding → waiting item 7) | 2026-12-06 |
| 5 | Notebook markdown (per-notebook list below) | done (34 of 34) | 2026-12-06 |
| 6 | `Changes.md` | done | 2026-12-06 |
| 7 | Streamlit preparation (later; outline only) | done: outline in the plan file (step 7) | 2026-12-06 |

Step 5 notebooks (backup of each in the scratchpad `nb_backups/` before editing):

1. `EDA_Python`: done (stale leukocyte correlations / De Ritis range fixed; imputation, engineered-ratio and Yeo-Johnson-pipeline claims corrected to what the code does; readings + Seeds note added; Comrey/MacCallum names removed)
2. `CFA_R_M3_M4`: done (all quoted numbers checked against outputs: current; old notebook names, "M3 vs M4 decided by ML" → M4 pointer, LMR-as-classifier-feature claims removed, section 17 handover notes rewritten to this notebook's results, Seeds note, American spelling)
3. `LPA_R_M3_M4`: done (numbers current; M4 pointer + Seeds note; old EDA name; K = 1–4 source no longer "CFA handover"; OpenMx timing labelled as an earlier test)
4. `FMM_R_M3_M4`: done (numbers current; old names FMM_R_2fv1/LPA_R_2fv1; M4 pointer + Seeds note; "M3 vs M4 decided by performance" removed)
5. `PCA_all`: done (cross-feature-set AUC comparison and "strongest protective predictor" removed; "agreed with the user" → pre-stated rule)
6. `PCA_vif`: done (same; Seeds note names split 0 / folds 42 read from files)
7. `ML_raw_ElasticNet`: done (seed-2026 + vs-RF readings removed, comparison cells labelled "not discussed", stale "no formal comparison yet" → NonInferiority_Tests)
8. `ML_raw_RandomForest_OOB`: done (archived ML_raw_RandomForest references pointed to seed2026/ + Changes.md; seed-2026 / EN comparisons removed)
9. `ML_raw_RandomForest_OOB_unique`: done, then **archived to `old versions/`** (user, 2026-12-06); (after its rerun: same split/folds as every notebook now, so the seed-check text was rewritten to its own results; status note points to Changes.md)
10. `ML_raw_XGBoost`: done (vs-other-models section labelled "not discussed", its readings removed)
11. `ML_raw_KNN`: done (vs-other-models section labelled "not discussed", its readings removed)
12. `ML_raw_GPC`: done (vs-other-models section labelled "not discussed", its readings removed)
13. `ML_FA_M4_ElasticNet`: done (vs-raw / vs-RF / seed-2026 sections labelled, readings now this notebook's only)
14. `ML_FA_M4_RandomForest`: done (vs-raw, seed-2026 and factor-vs-raw-doublet sections labelled; latter's table queued for Comparison.md)
15. `ML_FA_M4_XGBoost`: done (vs-raw / vs-other-models / factor-vs-doublet sections labelled; readings moved to Comparison queue)
16. `ML_FA_M4_KNN`: done (same as XGBoost)
17. `ML_FA_M4_GPC`: done (same as XGBoost)
18. `ML_FMM_M4_ElasticNet`: done (after its rerun; as FA-M4; seed-2026 reading → Changes.md)
19. `ML_FMM_M4_RandomForest`: done (after its rerun; as FA-M4)
20. `ML_FMM_M4_XGBoost`: done (as FA-M4; unprinted numbers recomputed from CSVs: match)
21. `ML_FMM_M4_KNN`: done (as FA-M4)
22. `ML_FMM_M4_GPC`: done (as FA-M4)
23. `ML_PCA_all_ElasticNet`: done (after its rerun)
24. `ML_PCA_all_RandomForest`: done (vs-references section labelled; readings own-only; archived-study numbers → Changes.md pointer)
25. `ML_PCA_all_XGBoost`: done (comparison section labelled; results table and reading own-only)
26. `ML_PCA_all_KNN`: done (same)
27. `ML_PCA_all_GPC`: done (same)
28. `ML_PCA_vif_ElasticNet`: done (after its rerun)
29. `ML_PCA_vif_RandomForest`: done (as PCA-all)
30. `ML_PCA_vif_XGBoost`: done (as PCA-all)
31. `ML_PCA_vif_KNN`: done (as PCA-all)
32. `ML_PCA_vif_GPC`: done (as PCA-all)
33. `Calibration_Curves`: done (comparisons kept by design; history sentence removed; Seeds note: none drawn)
34. `NonInferiority_Tests`: done (same)

### Audit findings so far
- **2.2 Map:** 1,111 files; no orphans (every file is written or read by a main-folder notebook). 16 files have no
  writer: the old seed-2026 outputs (`cv_/test_<set>_<model>.csv` without `_seeds`), each read only by a current
  notebook's side-by-side table (`R26`/`REF`). `split_seeds.csv` and `cv_splits_seeds.csv` are written by 5 random
  forest notebooks (raw OOB, FA/FMM M3, FA/FMM M4) and read by 23 notebooks.
- **2.3 Outputs vs CSVs:** all 342 values checked (per model: mean and SD of CV AUC, test AUC, test AUC CI) appear in
  the notebooks' saved outputs; 0 missing. No error outputs. stderr only harmless (R package/lavaan notices; a
  joblib DeprecationWarning repeated 828× / 1,425× in the two huge notebooks).
  Three notebooks did not run in order: `ML_FA_M4_RandomForest`, `ML_FMM_M4_RandomForest`, `ML_raw_RandomForest_OOB`.
  Their `test-cm95` figure cell was added later by a patch script with its figure inserted (execution count empty).
- **2.4 Saved models:** all 46 saved final models (GPC, KNN, random forest, XGBoost; all feature sets) reproduce
  their saved test predictions: max difference 1.7e-16 (XGBoost 3e-8, float32). The 5 elastic net notebooks do not
  save final models at all (only `final_<stem>_coefficients.csv`).
- **2.5 R notebooks vs bridge:**
  - Patient sets: the development set has 478 patients; the ML models (and the bridge) use the 475 complete on all
    indicators (3 lack PMN/MONOC). The R notebooks fit M4 on the same 475, but M3 on 478 (complete on its 6
    indicators).
  - **Corrected 2026-12-06 (step 4):** the first check only searched for each value as a string anywhere in the
    notebook output, which gave false matches. `tools/make_estimates_results.py` now compares value against value
    (see `Estimates_Results.md`):
  - CFA M4: matches within 0.001 (see item 7: the 0.007 was my comparison error).
  - CFA M3: differences up to 0.005, from 475 vs 478 patients.
  - FMM M4: matches the notebook's class means/variances (cell printing them exists; 2 dp) after re-referencing the
    swapped classes; largest difference 0.004.
  - FMM M3: differences up to 0.16 in the class variances (bridge 475 vs notebook 478 patients). M3 is
    not used by any remaining ML model.

## Waiting for you

> **Note:** `Comparison.md` section 7 (readings moved from the notebooks, 2026-12-06) was appended by hand. The
> generator (scratchpad `make_comparison_ni.py`) does not write it: re-append it (backup of the file before
> section 7: scratchpad `Comparison_before_s7.md`) if `Comparison.md` is ever regenerated.

> **Done 2026-12-06 (user OK): items 1 (strip), 3, 4, 5 and 8.** Seed-2026 code removed from the 7 notebooks of
> item 5 and the 12 old files moved to `seed2026/results/` (logged); elastic-net final models saved
> (`results/en_models/<TAG>_seeds/final_{untuned,tuned,ridge,unpenalized}.joblib`); 9 notebooks rerun and verified
> (Snapshots table); every cell now ran in order (item 4). Still open: item 2 (`grep.exe.stackdump`, my delete was
> blocked) and the git-history part of item 1.

Items that need the user's OK (not applied while unattended):

1. **Two very large notebooks.** *Checked 2026-12-06 with `git cat-file`: both are in git history — `ML_raw_RandomForest_OOB_unique` ~304 MB (Updates 12–14) and `ML_FMM_M3_RandomForest` ~169 MB (Update 14, safety commit); Update 15 is clean. A push needs both removed from history.* `ML_raw_RandomForest_OOB_unique.ipynb` is 290 MB (in git since Update 12) and
   `ML_FMM_M3_RandomForest.ipynb` 162 MB (to be archived in step 3). GitHub rejects files over 100 MB, so a future push
   would fail until their outputs are slimmed down (and, for the first, the git history rewritten). Not changed.
   **User decision 2026-12-06: leave it**; recorded in memory, `Clanker_Updates.md` and the Changes.md notes.
   Update: `ML_FMM_M3_RandomForest` is archived (git-ignored). `ML_raw_RandomForest_OOB_unique`'s size is 1,409
   stderr copies of the sklearn warning in item 8; removing those outputs (as done for `ML_FA_M4_RandomForest`)
   would shrink it, but the 290 MB version stays in git history (Update 12) until the history is rewritten.
2. **`grep.exe.stackdump`** in the project root: a crash dump (msys grep, 2026-12-03). User said delete (2026-12-06); my
   delete was blocked by the permission check, so the user deletes it or allows the command.
3. ~~Elastic net final models are not saved~~ **DONE 2026-12-06** (saved and checked, 20 files). (5 notebooks: raw, FA-M4, FMM-M4, PCA-all, PCA-vif). The Streamlit app
   needs them. Fix: add `joblib.dump(FINAL[name], MODEL_DIR / f"final_{VARIANT[name]}.joblib")` as in the other
   model notebooks, and rerun the 5 notebooks (about 3–5 min each). Code change, so not done.
4. ~~`test-cm95` cell never executed in sequence~~ **DONE 2026-12-06** (both notebooks rerun, all cells in order). in `ML_FMM_M4_RandomForest` and `ML_raw_RandomForest_OOB`
   (patched-in figure). Re-check 2026-12-06 of all 34 notebooks: these two are the only ones; each has 2 unexecuted
   cells (`test-cm95` and `waterfall-youden`), all others ran 1, 2, 3, … with none skipped. Fix: rerun both notebooks (about 8–12 min each; the FMM one also refits the final FMM through
   R). `ML_FA_M4_RandomForest` is covered by the spot rerun in 2.6.
5. ~~Seed-2026 side-by-side code~~ **DONE 2026-12-06** (cells removed, notebooks rerun, 12 files moved). still reads the old files (`R26`/`REF` cells) in `ML_raw_ElasticNet`,
   `ML_FA_M4_ElasticNet`, `ML_FMM_M4_ElasticNet`, `ML_FA_M4_RandomForest`, `ML_FMM_M4_RandomForest`,
   `ML_raw_RandomForest_OOB` and `ML_raw_RandomForest_OOB_unique`. Fix: remove those cells, then move the 12 old
   files to `seed2026/results/`, and rerun the notebooks. Code change, so not done.
6. ~~FMM estimates cannot be compared~~ (withdrawn: `FMM_R_M3_M4` does print class means/variances; FMM M4 matches).
   ~~Design choice to confirm: M3 on 478 vs 475~~ **accepted by the user 2026-12-06** (only M4 is used for ML).
7. ~~Equal vs free loadings~~ **WITHDRAWN (false alarm, 2026-12-06):** the bridge and `CFA_R_M3_M4` fit the same
   model (equal loadings within each pair, MLR, standardized indicators). My comparison set the bridge's residual
   variance on the z scale against the notebook's standardized residual (1 − R²). Like for like, CFA M4 matches
   within 0.001 (refit in R on the 475 complete patients reproduces the bridge exactly). The only remaining
   difference, standardizing on available values vs on complete cases, moves estimates by ≤ 0.001. The user's
   choice (a) "keep the bridge, no reruns" needs no further action.
8. **Fresh-kernel reruns flood `imp-run` with a sklearn warning** — **REOPENED 2026-12-06 (see item 9)**; the earlier "fix" below did not hold: the `warnings.filterwarnings` line alone did not stop it (the reruns still wrote 95–1,499 copies), because process workers do not inherit it. Tested: adding `os.environ["PYTHONWARNINGS"] = "ignore::UserWarning:sklearn.utils.parallel"` covers them (test script: 0 copies with both, 2–3 with either alone). Both lines are now in the 6 random-forest setup cells; the copies already written were stripped (outputs only, all other outputs identical; notebooks 1.4–1.8 MB). Original text: (seen in the `ML_FA_M4_RandomForest` spot rerun:
   820 stderr outputs, 153 MB). Any future rerun of a random forest notebook (e.g. item 4) will do the same. Fix: add
   `warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")` to the notebooks' import cell
   (code change), or strip the outputs after the rerun as done here.
   **Done 2026-12-06 (user OK):** filter line added to the setup cell of the 6 random forest notebooks; only that
   cell's source changed (outputs and execution counts untouched; checked). Backups: scratchpad `nb_backups/pre_filter/`.

9. ~~sklearn `delayed` warning still floods the random forest notebooks~~ **DONE 2026-12-07:** the showwarning hook below is in the 5 random forest notebooks and `ExVal_Pred`; all reran with 0 warnings, results identical (`Changes.md` section 11). Original text: **OPEN, deferred by user (2026-12-06).**
   - **Notebooks:** `ML_raw_RandomForest_OOB`, `ML_FA_M4_RandomForest`, `ML_FMM_M4_RandomForest`,
     `ML_PCA_all_RandomForest`, `ML_PCA_vif_RandomForest`; also **`ExVal_Pred`** (2026-12-07 rerun: 158 warning
     outputs, 34 MB, in the prediction cell where the saved random forests predict; stripped, results unaffected).
     The same `showwarning` hook would go in its setup cell.
   - **Evidence:** test rerun of `ML_raw_RandomForest_OOB` (21:14–21:25) with the filter + `PYTHONWARNINGS` lines wrote
     1,887 warning outputs (367 MB; 1,863 in the permutation-importance cell). Results unaffected: every CSV/JSON
     identical apart from `seconds` (float noise 2e-16); 60/60 saved models ok. Outputs stripped (1.8 MB).
   - **Cause:** inside each thread, `sklearn.utils.parallel._FuncWrapper` runs `warnings.catch_warnings()` +
     `warnings.resetwarnings()` on Python 3.13's single global filter list, so concurrent threads wipe our filter
     (and the empty captured list triggers the warning). Fails only in a Jupyter kernel; plain Python stayed quiet.
   - **Fix (tested, not applied):** in the setup cell, after the existing lines, hook the printer, which the resets
     do not touch:
     ```python
     _show = warnings.showwarning
     def _quiet(message, category, filename, lineno, file=None, line=None):
         if "sklearn.utils.parallel.delayed" in str(message):   # harmless sklearn notice; hide only this one
             return
         _show(message, category, filename, lineno, file, line)
     warnings.showwarning = _quiet
     ```
     Jupyter-kernel test (2 folds of the importance step, scratch notebook): current filter 267 outputs /
     123,427 lines; with the hook 0; run time 79 s vs 76 s.
   - **Still to confirm:** the ~24 warnings from the CV / final-model cells (process workers) — one full rerun of
     `ML_raw_RandomForest_OOB` (~11 min) after applying the fix.
   - **Until then:** strip the warning outputs after any rerun of these notebooks.

10. **"33 of 34" / "27 of 28 passed" in `ML_PCA_all_ElasticNet` / `ML_PCA_all_GPC` — explained, no action needed (2026-12-06).**
   - These are the independent checks run with each notebook on 2026-12-05 (split and folds, reloaded fold fits,
     metrics recomputed from saved predictions, saved models reproduce predictions, etc.). Every result check passed.
   - The one failure in each is a "protected files unchanged" check against an *older* baseline: the 2026-12-03
     elastic-net baseline flagged three random forest notebooks whose pointer text was edited after it; the
     2026-12-04 GPC baseline flagged `bridge/latent_features.py`, where `PCATransformer` was added after it. Both
     edits were intended and made before the PCA runs; against the baseline taken just before each PCA run, every
     protected file was unchanged.
   - Not a results problem. Today's audit also confirmed both notebooks' values against their CSVs, and their saved
     models reproduce the test predictions. (Earlier I wrongly attributed these lines to `PCA_all` / `PCA_vif`.)

## Snapshots

| Stamp | Phase | Action | Notebook | Reason | Manifest | Backup | Outcome |
|---|---|---|---|---|---|---|---|
| 2026-12-06_1641 | before | audit | - | baseline before the results audit (step 2) | `2026-12-06_1641_before_audit.tsv` | - | baseline |
| 2026-12-06_1647 | before | rerun | ML_FA_M4_ElasticNet.ipynb | spot rerun 1: reproducibility of the shared ML code path | `2026-12-06_1647_before_rerun_ML_FA_M4_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1647_before_rerun_ML_FA_M4_ElasticNet` (37 files) | **reproduced**: 71 s, no errors; 1110/1111 files identical; `cv_FA_M4_elasticnet_seeds.csv` differs only in `seconds` (run time) |
| 2026-12-06_1648 | after | rerun | ML_FA_M4_ElasticNet.ipynb | after spot rerun 1 | `2026-12-06_1648_after_rerun_ML_FA_M4_ElasticNet.tsv` | - | see row above |
| 2026-12-06_1649 | before | rerun | ML_FA_M4_RandomForest.ipynb | spot rerun 2: random forest, final CFA refit through R, shared split files | `2026-12-06_1649_before_rerun_ML_FA_M4_RandomForest.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1649_before_rerun_ML_FA_M4_RandomForest` (72 files) | **reproduced**: 509 s, no errors, cells now in order (incl. `test-cm95`); 1109/1111 identical incl. all models and `params_FA_M4_seeds.json`; `cv_..._seeds.csv` differs only in seconds, `cv_..._seeds_predictions.csv` by 5.6e-16 (float noise). The fresh kernel wrote 820 copies of a harmless sklearn warning (`sklearn.utils.parallel.delayed`) into `imp-run` (notebook 158 MB); those stderr outputs were removed (now 1.7 MB); unstripped copy kept in the backup folder as `ML_FA_M4_RandomForest_after_rerun_unstripped.ipynb` |
| 2026-12-06_1658 | after | rerun | ML_FA_M4_RandomForest.ipynb | after spot rerun 2 | `2026-12-06_1658_after_rerun_ML_FA_M4_RandomForest.tsv` | - | see row above |
| 2026-12-06_1659 | before | archive | - | step 3: archive M3 random forest notebooks and their outputs | `2026-12-06_1659_before_archive.tsv` | - (moves keep the files) | 1,111 → 969 files; the 142 missing are all M3 files. Moved: `ML_{FA,FMM}_M3_RandomForest.ipynb` → `old versions/`; their `_seeds` CSVs, `params_{FA,FMM}_M3_seeds.json`, `latent/` and `rf_models/` folders → `old versions/results/`; seed-2026 `cv_/test_{FA,FMM}_M3_randomforest.csv` → `seed2026/results/`. Checks after: map 0 orphans, 0 unmatched; audit unchanged; 42 saved models still reproduce; grep finds no remaining reader (the map's M3 readers for PCA RF / Calibration / NonInferiority were glob false positives) |
| 2026-12-06_1700 | after | archive | - | step 3: after archive | `2026-12-06_1700_after_archive.tsv` | - | see row above |
| 2026-12-06_1730 | before | rerun | ML_raw_RandomForest_OOB.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1730_before_rerun_ML_raw_RandomForest_OOB.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1730_before_rerun_ML_raw_RandomForest_OOB` (41 files) | **reproduced**: 653 s, no errors, cells in order; see the after row |
| 2026-12-06_1742 | before | rerun | ML_FA_M4_RandomForest.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1742_before_rerun_ML_FA_M4_RandomForest.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1742_before_rerun_ML_FA_M4_RandomForest` (72 files) | **reproduced**: 474 s, no errors, cells in order; see the after row |
| 2026-12-06_1751 | before | rerun | ML_FMM_M4_RandomForest.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1751_before_rerun_ML_FMM_M4_RandomForest.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1751_before_rerun_ML_FMM_M4_RandomForest` (72 files) | **reproduced**: 543 s, no errors, cells in order; see the after row |
| 2026-12-06_1801 | before | rerun | ML_raw_ElasticNet.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1801_before_rerun_ML_raw_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1801_before_rerun_ML_raw_ElasticNet` (7 files) | **reproduced**: 72 s, no errors, cells in order; see the after row |
| 2026-12-06_1804 | before | rerun | ML_FA_M4_ElasticNet.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1804_before_rerun_ML_FA_M4_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1804_before_rerun_ML_FA_M4_ElasticNet` (37 files) | **reproduced**: 54 s, no errors, cells in order; see the after row |
| 2026-12-06_1806 | before | rerun | ML_FMM_M4_ElasticNet.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1806_before_rerun_ML_FMM_M4_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1806_before_rerun_ML_FMM_M4_ElasticNet` (37 files) | **reproduced**: 55 s, no errors, cells in order; see the after row |
| 2026-12-06_1808 | before | rerun | ML_PCA_all_ElasticNet.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1808_before_rerun_ML_PCA_all_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1808_before_rerun_ML_PCA_all_ElasticNet` (37 files) | **reproduced**: 52 s, no errors, cells in order; see the after row |
| 2026-12-06_1810 | before | rerun | ML_PCA_vif_ElasticNet.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1810_before_rerun_ML_PCA_vif_ElasticNet.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1810_before_rerun_ML_PCA_vif_ElasticNet` (37 files) | **reproduced**: 55 s, no errors, cells in order; see the after row |
| 2026-12-06_1812 | before | rerun | ML_raw_RandomForest_OOB_unique.ipynb | rerun after removing seed-2026 code / adding EN model saving (user OK 2026-12-06) | `2026-12-06_1812_before_rerun_ML_raw_RandomForest_OOB_unique.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_1812_before_rerun_ML_raw_RandomForest_OOB_unique` (39 files) | **reproduced**: 1580 s, no errors, cells in order; see the after row |
| 2026-12-06_1839 | after | rerun | - | after the 9 reruns (seed-2026 code removed, EN models saved) | `2026-12-06_1839_after_rerun.tsv` | - | vs `2026-12-06_1730_before_rerun_ML_raw_RandomForest_OOB.tsv`: 922 identical, 47 changed, 20 new, 0 missing. Changed CSVs differ only in `seconds` (run time) or by < 1e-9; `OOB_unique` CSVs gained the `mcc` / `sens95_mcc` columns (old files predate MCC; all shared values identical) and its fold/final `.joblib` files were rewritten (same predictions). New: 20 elastic-net final models. `tools/check_saved_models.py`: 62 of 62 final models reproduce their saved test predictions (XGBoost float noise ≤ 3e-8). Warning flood stripped afterwards (see waiting item 8) |
| 2026-12-06_2045 | before | archive | - | archive ML_raw_RandomForest_OOB_unique to old versions/ (user request) | `2026-12-06_2045_before_archive.tsv` | - | 977 → 939 files: `ML_raw_RandomForest_OOB_unique` + its 6 CSVs and 32 models → `old versions/` (user request); map rebuilt, 0 orphans; 60/60 saved models reproduce |
| 2026-12-06_2045 | after | archive | - | after archiving ML_raw_RandomForest_OOB_unique | `2026-12-06_2045_after_archive.tsv` | - | see row above |
| 2026-12-06_2114 | before | rerun | ML_raw_RandomForest_OOB.ipynb | rerun to test the two-line warning filter (user request) | `2026-12-06_2114_before_rerun_ML_raw_RandomForest_OOB.tsv` | `C:/Jan Bush Files/Thesis_results_backups/2026-12-06_2114_before_rerun_ML_raw_RandomForest_OOB` (41 files) | rc 0, 11 min; results identical (only `seconds`, float noise 2e-16); 60/60 saved models ok. **Filter failed:** 1,887 warning outputs (367 MB), stripped. Cause: sklearn's threaded workers call `warnings.resetwarnings()` on the global filter list (Python 3.13), wiping our filter. Fix proposed to user. |
| 2026-12-06_2125 | after | rerun | ML_raw_RandomForest_OOB.ipynb | after the warning-filter test rerun | `2026-12-06_2125_after_rerun_ML_raw_RandomForest_OOB.tsv` | - | (pending) |
| 2026-12-07_0153 | before | new | - | before new read-only notebook Train_AUC (training AUC from saved final models) | `2026-12-07_0153_before_new.tsv` | - | (pending) |
| 2026-12-07_0157 | after | new | - | after new read-only notebook Train_AUC | `2026-12-07_0157_after_new.tsv` | - | (pending) |
| 2026-12-07_0422 | before | rerun | - | RF warning fix + GPC default kernel in grid | `2026-12-07_0422_before_rerun.tsv` | manual copies in `C:/Jan Bush Files/Thesis_results_backups/work_2026-12-07/` | 943 files; 112 changed, 0 new, 0 missing (see row below) |
| 2026-12-07_0844 | after | rerun | - | after RF warning fix + GPC default kernel in grid + downstream reruns | `2026-12-07_0844_after_rerun.tsv` | - | 831 unchanged, 112 changed, all expected: 11 RF CSVs (`seconds`, predictions ±3e-16), 6 GPC CV CSVs + 8 GPC test/importance CSVs (new columns; values change only for tuned PCA all), 80 tuned GPC `.joblib` (15 folds + final × 5; untuned unchanged), exval 2, non-inferiority 4, `train_auc_seeds.csv` |
<!-- snapshots end -->
