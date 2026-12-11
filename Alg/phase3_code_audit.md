# Phase 3 — Notebook Code Audit — Project 63: Cotton Leaf Disease Classification

- **Date:** 8 Dec 2026 (runs 8 Dec 2026 01:34–01:43 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Notebook audited:** `~/workspace/kaggle-original/63-cotton-leaf-disease/63-cotton-leaf-disease-original.ipynb`
  (34 code cells, 0 markdown, 0 comments, 0 docstrings — verified programmatically with `tokenize`;
  code byte-identical to `github/63-cotton-leaf-disease-github.ipynb` and to
  `published/cotton-leaf-disease-classification.ipynb`: same 34 cells, same 30,488 source characters.
  The three files differ only in stored outputs: the original carries the local-run transcript, the
  github copy carries the published-run transcript (Kaggle paths, CV folds 0.9503/0.9125, leaky 0.9017),
  and the published file carries **no stored outputs at all** — the github transcript was rebuilt from
  the published run log, as REPORT §12 discloses.)
- **Method:** every code cell read in full (`/tmp/63_cells.txt` dump + direct source inspection);
  hard-coded-result scan (literals `0.9535`, `0.7407` — both found, see C-02/C-05); clean-kernel
  re-execution via **nbclient** (not the nbconvert CLI) with `~/workspace/venv_nb/bin/python`
  (nbclient 0.11.0, scikit-learn 1.9.1, NumPy 2.5.5) in isolated scratch dirs (`working/63/reexec/`,
  data symlinked, **no cached `features.csv`** — the run recomputes features from scratch, 24.5 s),
  so the project folder was never written to; independent brute-force re-verification of the
  near-duplicate audit in Phase 2 (`phase2_followup.py`).
- **Headline verdict: NEEDS CORRECTION — one Major defect with a sign-flipping consequence, plus one
  Major data-claim error inherited from Phase 2.** The notebook executes cleanly and reproduces its stored
  outputs exactly (§1), and the headline test score (0.9191) is a genuine computation. But (1) the
  leakage demonstration (cell 32) labels its added copies by nearest test leaf, and those labels agree
  with the images' own folder labels only 26.8% of the time — with correct labels the "no inflation"
  result (−1.16 local / −1.73 published) flips to **+1.16 points of inflation** (C-03, fixed in the
  corrected notebook); and (2) the split-plan cell prints a plan for the wrong (pre-cleaning) counts
  (C-01, fixed). The "~200 arbitrarily-labelled images" claim the notebook's own limitation section rests
  on is wrong — it is 25 (Phase 2, P2-1) — which is a report correction, not a code fix. All other issues
  are Minor or Info.

## 1. Clean-kernel re-execution of the ORIGINAL notebook

- **Command:** `~/workspace/venv_nb/bin/python run_reexec.py` — nbclient `NotebookClient`, kernel
  `python3` (venv_nb), `timeout=3600`, cwd `working/63/reexec/` (dataset symlinked; `features.csv` and
  `split_manifest.csv` withheld so everything recomputes). Log: `working/63/phase3_reexec.log`.
- **Started:** 8 Dec 2026 01:34:59 PKT. **Finished:** 01:37:33 PKT. **Runtime 154.1 s** (vs 11m 12s for the
  published Kaggle run, which hashed slower — 154.6 s vs 68.5 s local in cell 9 — and extracted features
  in 32.7 s; the local run extracts them in 24.5 s).
- **Exit code:** 0. **Errors:** 0. **Execution counts:** 1–34 sequential, all 34 cells. **Stderr warnings:** none.
- **Stdout:** programmatically compared cell-by-cell against the stored outputs — **identical in 33 of 34
  cells** after normalising runtimes and the scratch-dir path prefix. The single differing cell is cell 24:
  stored "loaded cached features: (1149, 227) / 0.1 s" vs re-executed "extracted features and cached:
  (1149, 227) / 24.5 s" — expected: the stored run loaded the project's cached `features.csv`, the
  scratch run recomputed it. The recomputed features are **bit-identical** to the project's `features.csv`
  (max abs difference 0.0 over 1,149 × 227 values), and the re-executed `split_manifest.csv` is identical
  to the stored one on all 1,149 rows (file, class, split).
- **Inline images:** 3 in the re-executed notebook, same as the stored original (cells 11, 15, 30 —
  sample images, histograms, confusion matrix). Unlike Project 61, this notebook uses `plt.show()` with
  the default inline backend, so a plain execution does emit the figures. (The published file has 0
  stored outputs; the github copy's 3 inline images are the published run's figures.)
- **Headline numbers reproduced (local run, sklearn 1.9.1):**

| Metric | Stored output | Re-executed | Published (Kaggle) run | Delta local vs published |
|---|---|---|---|---|
| RF test acc (n=173) | 0.9191 | 0.9191 | 0.9191 | 0 |
| Test macro-F1 | 0.9203 | 0.9203 | 0.9203 | 0 |
| Train acc | 1.0 | 1.0 | 1.0 | 0 |
| CV mean ± std (5-fold, train only) | 0.9303 ± 0.0257 | 0.9303 ± 0.0257 | 0.9328 ± 0.0254 | −0.0025 (folds 4–5: 0.9441/0.9062 vs 0.9503/0.9125) |
| CV folds | 0.9441, 0.9627, 0.8944, 0.9441, 0.9062 | identical | 0.9441, 0.9627, 0.8944, 0.9503, 0.9125 | folds 4–5 only |
| Val acc / macro-F1 | 0.9535 / 0.9524 | 0.9535 / 0.9524 | 0.9535 / 0.9524 | 0 |
| Learning-curve CV | 0.8445, 0.8644, 0.8930, 0.9067, 0.9229 | identical | 0.8433, 0.8619, 0.8930, 0.9080, 0.9229 | first two + last-but-one (3-fold CV, version effect) |
| Overfit gap (train − CV) | 0.0697 | 0.0697 | 0.0672 | follows CV |
| Class-weight check (val) | balanced 0.9535 / none 0.9477 | identical | same | 0 |
| Leaky test acc / inflation | 0.9075 / −1.16 | 0.9075 / −1.16 | 0.9017 / −1.73 | −0.0058 (RF version effect; see C-03) |
| Demo | 3 of 3 | 3 of 3 | 3 of 3 | 0 (same 3 samples) |
| Classification report | BB recall 0.7241, Alternaria recall 0.9231, Healthy 1.0000 | identical | identical | 0 |
| Per-class confusion counts (§7.3) | Alt→Vert 2, Fus→Vert 2, Vert→BB 1, BB→Alt 0 | identical | identical | 0 |

  The local-vs-published differences are confined to the CV folds, the learning-curve CV values, and the
  leaky-run accuracy — all already disclosed in REPORT §7 intro / §7.6 / §12 as the scikit-learn 1.6.1
  (published) vs 1.9.1 (local) effect on StratifiedKFold fold assignment and on RandomForest tree
  construction. Test accuracy, macro-F1, val, demo, and every per-class number agree exactly.
- **Original-file integrity:** md5s recorded BEFORE the run in `working/63/pre_run_md5.txt` (original,
  full, github and published notebooks, both `results_summary.csv`, README.md, REPORT.md, `features.csv`,
  `split_manifest.csv`) and verified AFTER both runs in `working/63/post_run_md5.txt`:
  **all 10 files OK, byte-identical**. The notebook writes no `results_summary.csv` (verified by code
  inspection — the string occurs nowhere in the 34 cells; the CSV was built by the 40-cell full notebook,
  which does write it — see §3). The notebook writes only `split_manifest.csv` and `features.csv`, both
  into the scratch dir in these runs.

## 2. Issue table (cell-by-cell)

Severity: **Major** = wrong numbers or a broken central claim; **Minor** = real defect with small or bounded
effect; **Info** = observation / limitation, no code change needed.

| # | Cell(s) | Original code (essence) | Problem | Correction | Test result |
|---|---|---|---|---|---|
| C-01 | 21 | Plan computed from `orig_df` counts (1,373): `n_train = round(n*0.70)` per class → prints planned train 961 / val 207 / test 205 | **Major (wrong printed numbers).** The plan is computed on the pre-cleaning counts, but the split (cell 22) is on the clean 1,149. The printed plan (961/207/205) contradicts the actual split (804/172/173) printed one cell later and the REPORT's split table. A reader following the notebook sees two different splits with no explanation. | **Fixed in corrected notebook:** cell 21 now derives clean counts first (orig counts minus the exact-duplicate removals from `dups`, keep-first rule) and plans on those. | Corrected run cell 21 prints train 804 / val 172 / test 173 (Alternaria 121/26/26, BB 136/29/30, Fusarium 221/47/48, Healthy 122/26/26, Verticillium 204/44/43) — totals exactly equal to the actual split; per-class val/test differ by ≤ 1 from the stratified random split in two classes (BB, Verticillium), as a rounding plan must. |
| C-02 | 26, 28 | `best_val = 0.9535` (cell 26); the regularised branch (cell 28) prints `"val", best_val` and calls `cross_val_score(fixed_model, X_train_s, y_train, …)` with string labels | **Minor — hard-coded result literal.** `best_val` is the validation accuracy written as a literal instead of computed (the full 40-cell notebook computes it from `res_df`). It is only used in the never-executed regularised branch (gap 0.0697 < 0.10), so it changes no number today — but a literal result sitting in the code is exactly the pattern this audit scans for, and the branch would print a stale value if the gap ever tripped. The `y_train` (strings) vs `y_train_e` (encoded) inconsistency in the same branch is harmless (sklearn accepts both) but sloppy. | **Fixed:** literal deleted from cell 26; the branch now prints `float(best_row["val_acc"])` (computed) and passes `y_train_e`. | Corrected run: cell 28 output unchanged (branch not taken); code contains no `0.9535` literal (verified by grep). |
| C-03 | 32 | `copy_y = y_test_e[nearest]` — each added augmented image is labelled with the class of its nearest *test* leaf (aHash, Hamming ≤ 5) | **MAJOR — the leakage demonstration's labels are mostly wrong, and the headline "no inflation" conclusion flips when fixed.** Phase 2 (§5.4) measured: the nearest-test-leaf label agrees with the augmented image's own folder-implied class in only **297/1,110 (26.8%)** cases. The nearest neighbour by 8×8 aHash carries ~chance class information (23.9% overall agreement), and geometric augmentation scrambles the hash (rot90 median 14 bits), so the "nearest test leaf" is usually not the image's source. The leaky run therefore trains on ~813 mislabelled images — the accuracy drop it reports (0.9191 → 0.9075 local / 0.9017 published) measures mislabelling, not leakage. | **Fixed in corrected notebook:** copies are labelled by their own augmented folder class (`AUG_CLASS_MAP`: `aug_*` folder → the 5 real classes, from `aug_df`). | Corrected run cell 32: clean 0.9191 vs leaky **0.9306**, inflation **+1.16 points** (was −1.16). The sign flips: with correctly-labelled copies, adding the augmented images *raises* the test score. See §4 for the reading — the corrected demo still cannot separate "leakage" from "more training data" (most of the 1,110 are not verified copies of test leaves), so the honest statement is now "the demo as designed cannot measure leakage", not "no inflation". |
| C-04 | 17, 23 | `from skimage import filters` inside cell 17; cell 23 (`extract_features`) calls `filters.sobel` | **Minor — hidden cross-cell dependency.** Cell 23 depends on an import executed in an EDA cell six cells earlier. Running cells out of order (or deleting the EDA cell) breaks feature extraction with a `NameError`. The import belongs with the other imports. | **Fixed:** `from skimage import filters` moved to cell 0; removed from cell 17. | Corrected run: 0 errors; cell 23 unchanged in behaviour (features bit-identical to the original run). |
| C-05 | 31 | `print("Alternaria recall published KAN paper reference: 0.7407")` — bare literal | **Minor — hard-coded external value printed beside computed values.** 0.7407 is a cited literature value (hybrid CNN-KAN Alternaria recall), correctly disclosed in REPORT, but as a bare literal in the print it is indistinguishable from a computed result and would silently go stale. | **Fixed:** named constant `ALT_RECALL_PUBLISHED_KAN = 0.7407` at the top of cell 31, used in the print. | Corrected run cell 31 output byte-identical to the original run. |
| C-06 | 25, 27 | `scaler` fitted on the full training set before CV (`cross_val_score(model, X_train_s, …)` in cell 27; `learning_curve` on `X_train_s` in cell 28) | **Minor — scaler fitted on the full training set before CV.** CV folds are scaled with statistics that include the held-out fold (mild optimistic bias in the CV estimate). Effect is negligible (227 features, 804 samples; fold statistics barely move) and test metrics are unaffected (test is scaled with the train-fit scaler, which is correct). A fully correct design uses `Pipeline(StandardScaler(), …)` inside `cross_val_score` / `learning_curve`. | **Not changed** in the corrected notebook (same reasoning as Project 61 C-05: fixing it would rewire cells 25–28 and shift the published CV by ~noise, for no material gain). Recorded here for Phase 6/10. | Noted; CV–test agreement (0.9303 vs 0.9191) is consistent with a negligible effect. |
| C-07 | 10, 12–19 | Thumbnails built in cell 10 from all 1,373 originals; EDA tables (RGB/HSV/LAB/LBP/edge/fractions/brightness) computed on that set | **Minor — EDA describes the pre-cleaning set.** The 224 duplicate copies are counted twice in every EDA table, while the model trains on the clean 1,149. Effect measured in Phase 2 §7: clean-set RGB means differ by up to 2.3 points (BB R 165.85 → 168.18). REPORT §6.3 repeats the duplicated-set values. | **Not changed** (fixing it would reorder EDA after dedup and change REPORT §6.3 values — a Phase 12 decision, not a minimal code fix). Documented. | Phase 2 recomputation: RGB means on clean 1,149 vs all 1,373. |
| C-08 | 18 | Green/yellow/brown fractions use overlapping hue ranges (green h∈[0.10,0.42], yellow h∈[0.06,0.14), brown h∈[0.04,0.13)) | **Info — the three "fractions" double-count pixels** (a pixel can be green and yellow, or yellow and brown, at once); they are separate indicators, not a partition, but the notebook never says so. Same definitions are used in the feature extractor (cell 23), consistently. | Not changed. | Definitions identical in cells 18 and 23. |
| C-09 | 28 | `learning_curve(…, cv=3, …)` while all other CV is 5-fold; REPORT never states the learning curve uses 3-fold CV | **Info — undisclosed inconsistency.** The learning-curve CV values (0.8445…0.9229) are 3-fold, not 5-fold; the local-vs-published deltas in those values (first two: 0.8445/0.8644 vs 0.8433/0.8619) come from the sklearn version's fold assignment. The overfit verdict (gap 0.0697 < 0.10) uses the 5-fold CV mean, so the verdict is unaffected. | Not changed. | REPORT §7.4 table matches the stored 3-fold values exactly. |
| C-10 | 1, 3 | Augmented classes are folder names (`aug_Alternaria_Leaf`, …), never mapped to the 5 real classes | **Info — the mapping exists only implicitly.** Cells 1–3 count the augmented folders under their raw names; nothing in the original notebook maps them to the real classes (the corrected cell 32 adds the map). No numeric effect in the original notebook (augmented labels are never used except via nearest-test-leaf in cell 32 — see C-03). | Fixed only where needed (cell 32, C-03). | — |
| C-11 | 21, 22 | Cell 22 prints "removed augmented images from training (leakage): 4963" | **Info — wording, not a number.** The augmented images were never in the training frame; "removed" overstates an exclusion. No numeric effect. | Not changed. | — |
| C-12 | 24 | Feature cache keyed on md5 of sorted clean *paths* (`inventory_key`) | **Info — cache guard is sound and conservative.** A moved dataset invalidates the cache (safe direction: recompute). Verified: the scratch runs (different paths) recomputed features, and the recomputed matrix is bit-identical to the project's cached one. The guard validates length + key, unlike Project 61's weaker guards. | Not changed. | Re-exec features max abs diff 0.0 vs project `features.csv`. |
| C-13 | 2, 3 | Stored outputs show a "class" header line in `value_counts().to_string()` that the github (published) transcript lacks | **Info — pandas version formatting, not a code difference.** The code is byte-identical across the three notebook files; the header difference comes from the pandas version (local 3.1.1 vs Kaggle's). | Not changed. | Diff of orig vs github text outputs: only paths, runtimes, CV folds, leaky value, and this header. |
| C-14 | 26–30 | `best_key` literal; `results` holds only the one RF row; `best_row = results.iloc[0]` | **Info — model selection is asserted, not computed, in this notebook.** Only RandomForest is trained here; the 7-model comparison lives in the 40-cell full notebook, where RF wins on validation (0.9535). Within this notebook the "selected model" is a literal name. Not a numeric hard-code, and the choice is consistent with the full-notebook comparison. | Not changed. | Full notebook cell 33: RF best by val acc 0.9535; res_df rows match `results_summary.csv` (see §3). |

**Issue counts:** Major 2 (C-01, C-03 — C-03 is the substantive one, with a sign-flipping consequence);
Minor 5 (C-02, C-04, C-05, C-06, C-07); Info 7
(C-08, C-09, C-10, C-11, C-12, C-13, C-14). Two hard-coded result literals found (C-02, C-05), both fixed.
No manually inserted outputs found (all outputs are genuine execution transcripts; the github copy's
published transcript was rebuilt from the run log per REPORT §12, and its numbers were verified against the
published run's stated values in the 6 Dec verification).

## 3. What the re-execution did and did not verify / staged-CSV provenance

- **Verified:** all 34 cells run to completion from a clean kernel with 0 errors and no warnings; every
  printed number reproduces the stored transcript exactly (except the expected cell-24 cache line); the RF
  headline (test 0.9191, macro-F1 0.9203, CV 0.9303 local / 0.9328 published) is a genuine computation,
  not a literal; the 3 figure PNGs regenerate from the same code; the feature matrix recomputes
  bit-identically; the split manifest reproduces exactly.
- **Staged `results_summary.csv` provenance (verified exactly as disclosed):** the 34-cell notebook writes
  no `results_summary.csv` (the string occurs nowhere in its code). The 40-cell full notebook
  (`63-cotton-leaf-disease-full.ipynb`, cells 27–32) trains all 7 models and writes the CSV; its stored
  cell-33 table matches the staged `results_summary.csv` row-for-row on the six non-RF rows (train/CV/val/
  seconds, test blank) and on the RF row's local values (CV 0.9303 ± 0.0257, folds 0.9441/0.9627/0.8944/
  0.9441/0.9062, 18.2 s, test 0.9191/0.9203). The staged CSV differs from the full notebook's table only
  in the RF row, where the CV was updated to the published values (0.9328 ± 0.0254, folds 0.9503/0.9125)
  — exactly as REPORT §7 intro / §12 and the upload plan disclose. The CSV is therefore a disclosed
  construction, not a fabrication; the per-model fit seconds are local-run values (the published log does
  not print them). **Not re-verified here:** the other six models' scores were not re-executed (they are
  not in the audited notebook; Phase 5/6 scope). One note: the full notebook's HGB fit took 1,265.7 s
  (21 min) — the full-model run is expensive, which is presumably why the final notebook keeps only RF.
- **Not verified by the re-execution alone:** the near-duplicate audit arithmetic was verified
  independently in Phase 2 (exact reproduction + brute-force popcount), not by the re-execution, which
  runs the same code. The label-noise claim ("~200") was *disproved* in Phase 2 (it is 25) — the
  notebook's code never computes a cross-class count, so no cell is "wrong"; the error lives in the prose
  (README/REPORT), not the code.

## 4. Corrected notebook

- **File:** `~/workspace/master-research-audit/working/63/63-corrected.ipynb` (34 code cells, 0 markdown,
  0 comments, 0 docstrings — verified programmatically with `tokenize` + `ast`; outputs/execution counts
  are the executed transcript). Clean pre-execution source preserved as `reexec_corr/63-corrected-run.ipynb`.
  Builder: `working/63/build_corrected.py`.
- **Fixes applied (exactly 7 cells changed, nothing else):**
  1. **Cell 0 (C-04):** `from skimage import filters` added to the top-level imports.
  2. **Cell 17 (C-04):** the local `from skimage import filters` line removed.
  3. **Cell 21 (C-01):** plan computed on clean counts (orig counts minus exact-duplicate removals).
  4. **Cell 26 (C-02):** hard-coded `best_val = 0.9535` deleted.
  5. **Cell 28 (C-02/C-09):** regularised branch prints computed `float(best_row["val_acc"])` and passes
     `y_train_e` (was literal `best_val` and `y_train`).
  6. **Cell 31 (C-05):** `ALT_RECALL_PUBLISHED_KAN = 0.7407` named constant; print uses it.
  7. **Cell 32 (C-03):** copies labelled by their own augmented folder class via `AUG_CLASS_MAP`
     (nearest-test-leaf labelling deleted, with its `bitwise_xor`/`nearest` lines).
- **What was deliberately NOT changed:** the Hamming ≤ 5 threshold and the aHash method itself (C-03's
  residual weakness — the ≤ 5 selection still sweeps in non-copies — is a method limitation for Phase 12,
  not a code fix); the pre-CV scaler fit (C-06); the EDA-on-1373 (C-07); the overlapping fraction
  definitions (C-08); the 3-fold learning curve (C-09); the asserted model selection (C-14).
- **Corrected re-execution:** `~/workspace/venv_nb/bin/python run_corrected.py` (nbclient, same scratch
  setup as §1, fresh `reexec_corr/` dir, no cached features). Log: `working/63/phase3_reexec_corrected.log`.
  Started 8 Dec 2026 01:39 PKT, finished ~01:42 PKT. **Runtime 212.3 s. 0 errors, 34 cells,
  execution counts 1–34 sequential, no stderr warnings.**
- **Corrected-run results (diff vs the original re-execution):** only 5 cells differ, and 3 of those
  (cells 0, 1, 8) differ solely by the scratch-dir path prefix (`reexec` vs `reexec_corr`). The two
  substantive diffs:
  - **Cell 21:** plan now train 804 / val 172 / test 173 (was 961/207/205).
  - **Cell 32:** clean 0.9191 vs leaky **0.9306**, inflation **+1.16 points** (was 0.9075 / −1.16).
  - Every other headline number is unchanged: test 0.9191, macro-F1 0.9203, CV 0.9303 ± 0.0257,
    val 0.9535, demo 3/3, per-class report identical.
- **Reading the corrected leakage number (important):** the +1.16 does **not** prove 1.16 points of
  leakage. Adding 1,110 correctly-labelled in-distribution images to training would raise accuracy even
  if none of them were copies of test leaves — and Phase 2 showed most of the 1,110 are *not* verified
  copies (the hash cannot attribute them; nearest-class agreement is at chance). The corrected demo
  therefore shows that the original "no inflation" conclusion was an artefact of ~73% mislabelled copies,
  and that the demo as designed cannot separate leakage from a larger-training-set benefit. A leakage
  measurement needs true source attribution (e.g. the augmentation pipeline's own records, or a
  rotation-robust similarity test) — recorded as a Phase 12 item. The published −1.73 figure inherits the
  same labelling defect and should not be quoted as evidence of "no inflation" either.
- **Post-run original-file md5 verification:** all 10 files in `pre_run_md5.txt` OK after every run
  (original, re-executed, corrected). See `working/63/post_run_md5.txt`.

## 5. Open items for later phases

1. Correct the "~200 arbitrarily-labelled images" claim to 25 in README/REPORT (Phase 2, P2-1) — the
   corrected notebook does not touch prose; Phase 12/22 must.
2. Correct or retract the published "−1.73 points, no inflation" claim in light of C-03 (the corrected
   demo gives +1.16, and neither number isolates leakage) — Phase 12/22.
3. Decide the leakage-measurement redesign: rotation/flip-robust similarity (pHash, multi-orientation
   aHash, or embedding gate) + true source attribution; re-run the inflation check on verified copies only
   (Phase 12).
4. Decide whether the orig–orig near-duplicate pairs spanning splits (Phase 2, P2-3: 4,595 at ≤ 5,
   9 at identical hash) require a grouped split or a stricter similarity definition (Phase 6/12).
5. Re-execute the full 40-cell notebook (7 models) if Phase 5/6 needs the non-RF rows re-verified
   (note: HGB alone took 1,265.7 s in the stored run — budget ~25+ min).

---
*Phase 3 code audit complete. Original notebook and all original files verified byte-identical after every run (see §1/§4).*
