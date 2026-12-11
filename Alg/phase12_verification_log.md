# Phase 12 Verification Log — Project 63 (Cotton Leaf Disease Classification)

Date: 8 Dec 2026. Worker session 576ae138. Final notebook:
`working/63/final/63-final.ipynb`. Final report:
`working/63/final/REPORT-corrected.md`. Final CSV:
`working/63/final/results_summary.csv`.

## 1. Execution evidence

The final notebook was built from `working/63/63-corrected.ipynb` by
`working/63/final/build_final.py` (34 base cells + 14 new cells = 48) and
executed end to end by `working/63/final/run_final.py` (nbclient,
timeout 3600 s/cell, kernel `python3` from `~/workspace/venv_nb`,
scratch dir `working/63/final/run/` with the dataset folder symlinked
read-only; `features.csv` / `split_manifest.csv` deliberately withheld so
cell 24 recomputes features from scratch).

Run history (four attempts; the delivered notebook is the run-4 output):

- Run 1 (started 03:50 UTC): FAILED at cell 43 (N8c inner CV) with
  `ValueError: Invalid classes inferred from unique values of y` — the
  XGBClassifier received string labels; `cross_validate` was passed
  `ydev` (strings) instead of integer-encoded labels. Seed-42 inner-CV
  values for LogReg/SVM/RF/ET printed before the failure were kept as a
  determinism check and reproduced exactly in runs 3 and 4.
- Run 2: killed by a service restart of the agent runtime before
  completing; no output saved.
- Run 3: COMPLETED, exit 0. Wall time 1,445.0 s. 0 error outputs, exec
  counts 1–48 sequential, 6 inline image/png outputs, 0 stderr outputs.
  All numbers reproduced the audit record (see §2). Visual check of its
  figures found two title defects (see §5), so the notebook was fixed and
  re-run rather than patched by hand.
- Run 4 (final): COMPLETED, exit 0. Wall time 2,699.3 s (slower than run 3:
  the machine was under load from another worker for the first ~30 min).
  0 error outputs, exec counts 1–48 sequential, 6 inline image/png
  outputs, 0 stderr outputs. `execution_final.log` records all of this.
  Diff of run-3 vs run-4 printed outputs is byte-identical except timing
  lines (hash/load/feature-extraction seconds) and the three intended print
  fixes listed in §5 — full determinism across two independent end-to-end
  runs.

No inline-image injection was needed: headless execution stored 6 inline
image/png outputs (one per figure cell), so the Projects 61/68 Agg fallback
was not used.

Recomputed-from-scratch checks in run 4: `run/features.csv` is bit-identical
to the project `features.csv` (max abs diff 0.0, 1,149×228); the run
`split_manifest.csv` matches the project manifest on file/class/split.

## 2. Headline reproduction (vs `phase5_6_refits.csv`, deltas 0.0000)

All seven models test-evaluated in the final notebook (cell 34, N1):

| Model | Test acc | Test macro-F1 | CV mean (5-fold) | Val acc |
|---|---|---|---|---|
| LogisticRegression | 0.8555 | 0.8548 | 0.8308 | 0.8605 |
| SVM RBF | 0.8902 | 0.8895 | 0.8880 | 0.9128 |
| RandomForest | 0.9191 | 0.9203 | 0.9303 ± 0.0257 (pop.) | 0.9535 |
| ExtraTrees | 0.9191 | 0.9200 | 0.9266 | 0.9419 |
| XGBoost | 0.9133 | 0.9105 | 0.9116 | 0.9419 |
| HistGradientBoosting | 0.9133 | 0.9107 | 0.9216 (audit-computed, reused) | 0.9477 |
| kNN | 0.8324 | 0.8160 | 0.8159 | 0.8547 |

Every test accuracy, macro-F1, CV mean, val accuracy and CV fold list
matches `phase5_6_refits.csv` exactly (delta 0.0000). RF test Wilson 95% CI
[0.8688, 0.9512], macro-F1 bootstrap 95% CI [0.8776, 0.9563] — as audited.
Confusion counts exact: BB→Vert 6, BB↔Vert pair 7 cross-errors, BB recall
0.7241 (n=29), Healthy Leaf 26/26. McNemar RF vs ET/XGB/HGB exact p = 1.00;
vs SVM 0.3018; vs LogReg 0.0266; vs kNN 0.0107; Bonferroni α = 0.0083, no
pairwise difference significant. Demo cell (exec 48): 3/3 correct, predicted
and true label with verdict for each sample. HGB CV mean 0.9216 is
audit-computed and reused from Phase 5+6 (labelled as such in the notebook);
HGB was not re-run from scratch (2,788 s in Phase 5+6).

## 3. MUST-FIX 13/13 — all DONE

- M1 (25, not ~200; ceiling rewritten as +0 to +1.7-pt upward-only
  uncertainty): DONE. Report §0/§2/§5.2/§6.1/§8/§10 use 25 everywhere;
  §7.1 table and §8 state the strip 0.9353 (159/170) / 0.9372 macro-F1.
  Verified by grep: "~200" occurs only in §0 as "not about 200" (the
  correction record).
- M2 (narrow "first leakage-free" to "first duplicate-audited,
  originals-only benchmark with a quantified near-duplicate audit and a
  measured augmentation effect", incl. title): DONE. Title is the prescribed
  replacement verbatim; abstract uses "first classical, duplicate-audited
  benchmark"; §3 gap 1 uses the prescribed replacement verbatim. Remaining
  "leakage-free" mentions (3) are the narrowing record (§0), the prescribed
  gap wording (§3), and the retired-claim note (§12) — none is an
  unqualified claim by this work.
- M3 (retire −1.73/+1.16 as leakage measurements; use the pHash sensitivity,
  unflagged 0.9167): DONE. Report §2/§4/§5.6/§7.6 rewritten per the
  prescribed wordings; notebook cell 32 relabelled ("THE DEMO AS DESIGNED
  CANNOT MEASURE LEAKAGE, NOT A RESULT"); §7.7 adds the paired design.
- M4 (tied-leading group + test-evaluate all 7 models; drop the test-gate
  framing): DONE. Notebook cell 34 evaluates all seven; report §5.4/§7.1
  use the prescribed wording; four models clear 90% on test (RF/ET 0.9191,
  XGB/HGB 0.9133).
- M5 (corrected BB↔Vert pair, 7 cross-errors; BB→Vert 6): DONE. Report
  §7.2 confusion-count table + §7.3 narrative + §10 item 3 (pair
  classifier) all use the corrected pair; notebook cell 34 prints the same
  counts.
- M6 (diagnostic wording fixed): DONE. Report §4 item 5 is the prescribed
  "Lightweight research model … not a diagnostic tool".
- M7 (ref. 4 resolved or deleted): DONE, resolved-by-deletion. No live
  browser is available to this worker, so the Kaggle Code-tab check could
  not be run; the claim is DELETED from the reference list (§11 states the
  reason: no such notebook was found, only this project itself; the 0.98
  figures are papers on other datasets).
- M8 (all 28 overreaching sentences O-1–O-28 rewritten): DONE. Report uses
  the §4.3 prescribed replacements (spot-checked: O-3 abstract, O-8 gap 4,
  O-12 §4 item 4, O-16 §5.2, O-23 §8, O-26 §9, ceiling sentences per M1).
- M9 (licence + DOIs): DONE. Apache 2.0 + dataset DOI
  10.34740/KAGGLE/DSV/14384560 + Ripon DOI 10.1016/j.dib.2025.112142 + KAN
  DOI 10.18280/rces.120401 + MV-HPTNetV2 DOI 10.1007/s44163-026-02738-3 in
  report §6/§11 and notebook summary cell (exec 47).
- M10 (macro-F1 leads, CIs added, val-optimism disclosed, CV ± defined as
  population std): DONE. Headlines are macro-F1-led with Wilson/bootstrap
  CIs in notebook cells 34/47 and report §7.1/§7.2; CV ± is stated as
  population std (ddof=0) with the sample std beside it (RF 0.0287 local);
  val-selection optimism (+0.67 pts mean, p95 +3.49, audit-computed) is
  disclosed in report §8 and notebook cell 47.
- M11 (staged-CSV provenance labelled in-file): DONE. Report §12 states
  the published notebook writes no CSV and the staged CSV was constructed;
  the final `results_summary.csv` (190 lines) carries a provenance column
  on every row naming the run it comes from.
- M12 (fig01/demo wording fixed): DONE. fig01 title states "first file per
  class in sorted order (64x64 thumbnails, n=1373 pre-cleaning images)";
  fig02 title states pooled-thumbnail wording; demo §9 states "best- and
  third-best-recalled classes" (Verticillium 0.9773 second, Fusarium
  0.9375 third).
- M13 (correct the audit log's own 0.9017 repetition): DONE (8 Dec 2026,
  before the runs). `audit_logs/audit_log_63.md` corrected at 3 places:
  Phase 6 section, Phase 8 P78-63-C1 row, Phase 5+6 change-history entry —
  now: hostile floor 0.9191, correct strip 0.9353/0.9372. Remaining 0.9017
  mentions in the log are the correction record itself (D63-6 erratum, M13
  description, "never quote" prohibition). Note: 0.9017 also legitimately
  appears in the corrected report as the *published leaky-run test
  accuracy* (§5.6/§7.6), explicitly labelled "not a floor" — that is a
  different number from the wrong floor and is not a violation of the
  never-quote-as-a-floor rule.

## 4. SHOULD-FIX disposition

- S1 (grouped split, nested group-aware CV + locked holdout × 3 seeds, all
  seven models, inner-CV macro-F1 selection, Pipeline scaler): DONE.
  pHash ≤ 4 transitive closure: 1,110 groups, 36 groups > 1 image, largest
  4, 75 images (6.53%) in multi-image groups, 42 pairs, 1 cross-label pair,
  7 train–test pairs in the seed-42 split. aHash ≤ 5 collapses (22,692
  pairs; largest group 1,059) — sensitivity rule only, never grouping.
  Group-aware 80/20 (dev 919 / holdout 230), seeds 42/43/44, max
  class-share drift 0.0016. ExtraTrees selected on all 3 seeds (inner-CV
  macro-F1 0.9195 / 0.9294 / 0.9317). Locked-holdout macro-F1 means:
  LogReg 0.8572, SVM 0.9007, RF 0.9322, ET 0.9354, XGB 0.9348, HGB 0.9372,
  kNN 0.8357; the same four models clear the 0.90 macro-F1 gate on 3/3
  seeds. HGB inner CV at seed 42 only (0.9121) on cost. The grouped
  holdout scores slightly *higher* than the seed-42 test headline (more
  training data), so it does not lower the headline.
- S2 (deep comparator): NOT DONE. `torch` is not installed on this machine
  (checked in notebook cell 40: `ModuleNotFoundError: No module named
  'torch'`); no EfficientNetB0 or small-CNN run exists on the clean split;
  no install was attempted. The classical-vs-deep gap stays undecomposed.
- S3 (paired-design leakage demo that can isolate leakage): DONE WITH
  QUALIFICATIONS. Critical finding: **0 augmented images are within pHash
  ≤ 4 of any test leaf** (min pHash distance 6), so the paired design as
  specified (verified copies via pHash ≤ 4) has an empty arm A and cannot
  run as specified. It was run under the project's own aHash ≤ 5 copy rule
  instead: arm A (n=1,110) test 0.9306, arm B (n=942) test 0.9306,
  difference 0.0 points. Qualification: the arms are NOT the same size —
  arm B is short of augmented non-copies in two classes (Healthy Leaf 142
  of 263, Verticillium Wilt 157 of 204) — so the 0.0-point difference is a
  conservative reading (no near-duplicate benefit measured even with arm
  A's 168-image size advantage). A same-size comparison (arm A subsampled
  to 942) is a Phase 22 residual. Run 3's notebook print wrongly claimed
  "same training size"; this was caught in verification, fixed in the
  source, and corrected in run 4.
- S4 (luminance ablation): DONE. Dropping f225–f226: CV 0.9303, test
  0.9075 (vs full 0.9303 / 0.9191). Brightness terciles: dark 0.9545 (n=66,
  best), normal 0.8889 (n=54), bright 0.9057 (n=53); no-luminance model
  matches on dark/normal, drops only on bright (0.8679). No lighting
  penalty; the luminance mechanism itself is untested beyond this arm.
- S5 (ablation + calibration folded in): DONE. Ablations recomputed in
  notebook cell 38 (colour-only CV 0.9390 > full 0.9303; no-HOG test
  0.9306 / CV 0.9365; texture-only 0.7572; no feature dropped — see §7.7).
  Calibration recomputed in cell 37 (XGB best: log-loss 0.2634, ECE-5
  0.0328; RF ECE-5 0.1309, second-worst; ET worst 0.1574; SVM no
  probabilities; RF 5-bin reliability + fig06). Note: the recomputed ECE-5
  values differ slightly from the audit-computed ECE-10 values (RF 0.1309
  vs 0.1382, ET 0.1574 vs 0.1642) because the bin count differs; the
  ranking is unchanged. Run 3's notebook print quoted the ECE-10 number
  beside the ECE-5 table without labelling the bin count; fixed in run 4
  (both numbers now stated with their bin counts).
- S6 (repeated seeds): DONE for the six cheap models (seeds 0/1/2/42/123).
  RF mean 0.9376 ± 0.0138 (range 0.9191–0.9538); ET 0.9283 ± 0.0156; XGB
  0.9272 ± 0.0127; SVM 0.8983 ± 0.0218; LogReg 0.8624 ± 0.0194; kNN 0.8358
  ± 0.0226. ET wins seed 1 outright; the RF/ET/XGB ranking shuffles across
  seeds. HGB has no repeated-seed measurement (excluded on cost).
- S7 (figures 300 dpi, titles, n, figure numbers/captions, model-comparison
  + learning-curve figures): DONE, with one fix cycle. All 6 figures saved
  at 300 dpi (PNG headers 299.9994) with titles, n and figure numbers.
  Run-3 visual check found fig04 and fig06 titles truncated at the right
  edge (and fig06's "n=97" label clipped at the plot edge); titles were
  wrapped to two lines, the fig06 annotation offset and ylim raised to
  1.05, and the figures re-rendered in run 4 — verified visually correct
  (see §5). fig01/fig02/fig03/fig05 were correct in run 3 and unchanged.
- S8 (agronomist review / expert relabelling): NOT DONE. No agronomist is
  available; the 25 cross-class duplicate groups and the 8 Bacterial
  Blight test errors stay unreviewed. Stated as a limitation, not claimed
  away.
- S9 (full references + small disclosures): PARTIAL. References now carry
  authors/years/venues/DOIs; EDA ratios stated on the clean set; pre-CV
  scaler caveat, learning-curve 3-fold disclosure, loader order and the
  augmented 256×256 dimensions are in the report. NOT DONE: the direct
  reads of the Ripon descriptor and the MV-HPTNetV2 paper (Phase 4 open
  items 2–3) — no live browser is available to this worker; ref. 2 is
  labelled "press-summary-verified; the paper itself was not read".
- S10 (visual inspection of near-duplicate pairs spanning splits): NOT
  DONE. The 7 pHash-≤4 train–test pairs and the aHash spanning pairs were
  not visually inspected, so the pHash-vs-aHash adjudication by inspection
  remains open. Phase 22 residual.

## 5. Figures visually checked

All 6 figures in `working/63/final/figures/` were read and checked:

- fig01_sample_images.png (4500×900, 300 dpi): title fits; one sample
  image per class, first file per class in sorted order, 64×64 thumbnails.
- fig02_mean_histograms.png (4500×1200, 300 dpi): title fits; pooled
  64×64-thumbnail colour histograms per class, Red/Green/Blue panels.
- fig03_confusion_matrix.png (2100×1800, 300 dpi): title + n=173; counts
  exact vs §7.2 (BB→Vert 6 visible as the largest off-diagonal).
- fig04_model_comparison.png (300 dpi): two-line title now fully visible;
  all seven models with Wilson 95% CIs, macro-F1 diamonds, 90% gate line,
  legend readable. (Run 3 single-line title was truncated — fixed in
  run 4.)
- fig05_learning_curve.png (300 dpi): title fits; train 1.0 flat, CV
  0.8445 → 0.9229 rising.
- fig06_reliability_rf.png (300 dpi): two-line title now fully visible;
  all 4 bins with n labels inside the axes (n=97 no longer clipped);
  under-confidence in the middle bins visible. (Run 3 single-line title
  truncated and n=97 clipped — fixed in run 4.)

Figure-file naming note: the reliability diagram is saved as
`fig06_reliability_rf.png` (not `fig06_reliability_diagram.png`); the
report cites it by that name.

## 6. Format counts (executed notebook, re-verified after run 4)

48 cells, all code; 0 markdown cells; 0 comment lines (tokenize);
0 docstrings (ast); execution counts 1–48 sequential; 0 error outputs;
6 inline image/png outputs; 0 stderr outputs; nbformat validation OK.
Last cell is the final prediction cell (3 test samples, predicted + true
label + verdict each). Model names are unambiguous and labelled in every
cell; the tied-leading group (RF + ET + XGB + HGB all clear 90% on test)
is kept — no "only RF" framing anywhere.

## 7. Originals unchanged

`working/63/post_run_md5_phase12.txt` written 8 Dec 2026; diff against
`working/63/pre_run_md5.txt` is EMPTY (10/10 files identical: both
original notebooks, github notebook, published notebook, both
`results_summary.csv` files, github README/REPORT, `features.csv`,
`split_manifest.csv`). The project folder was only read (via the run-dir
symlink); the notebook writes only into `working/63/final/run/`.

## 8. Report and CSV

- `working/63/final/REPORT-corrected.md` (43,829 bytes after §7.7):
  full corrected report, 0 unfilled placeholders (grep for
  TODO/XXX/TBD/placeholder: none), §7.7 added with the real S1/S3/ablation/
  calibration/seed numbers from run 4, §7.1 table verified against the run
  (RF folds annotated published vs local; local learning-curve values added
  to §7.4; §8 CV paragraph split into published/local folds; §12 runtime
  updated to run 4). Remaining 0.9017 mentions are the published leaky-run
  test accuracy with an explicit "not a floor" note (§5.6/§7.6).
- `working/63/final/results_summary.csv` (190 lines): final run's scores
  with a provenance column on every row (run 4 recomputed / audit-computed
  reused / audit-computed Phase 5+6, as labelled).

## 9. Defects found in run 3 and fixed before the final run

1. fig04 title truncated at the right edge (single-line title too long).
2. fig06 title truncated; "n=97" annotation clipped at the plot edge.
3. N4 calibration print quoted the audit-computed ECE-10 (0.1382) beside
   the recomputed ECE-5 table without labelling the bin count.
4. N9 paired-demo prints claimed "same training size" when the arms were
   1,110 vs 942.
5. N10 summary print listed the published CV folds after the local CV
   mean, misattributing the fold list.

All five were fixed in `build_final.py`, the notebook rebuilt, and run 4
executed end to end. Run 4's outputs reproduce run 3's numbers exactly
apart from the five fixes and timing lines.

## 10. Residuals for Phase 22

1. S2 deep comparator NOT DONE (torch absent; no install attempted).
2. S8 agronomist review NOT DONE (no expert available).
3. S9 direct paper reads NOT DONE (Ripon descriptor, MV-HPTNetV2 paper —
   needs a live browser; ref. 2 is labelled press-summary-verified).
4. S10 visual inspection of near-duplicate pairs NOT DONE (adjudication of
   pHash-vs-aHash by inspection still open).
5. S3 same-size paired comparison NOT DONE: arm A (1,110) vs arm B (942);
   re-run with arm A subsampled to 942 for a clean same-size A−B.
6. HGB has no repeated-seed measurement and its inner CV exists at seed 42
   only (cost: one HGB fit plus CV took 2,788 s in Phase 5+6).
7. The grouped holdout scores slightly higher than the seed-42 test
   headline; the reason (more training data, 919 vs 804) is stated, but a
   grouped split at the original 804/172/173 sizes was not run.
8. The pHash-≤4 verified-copy arm of S3 is empty (0 copies); if a strict
   verified-copy paired design is required, it needs a looser verified-copy
   rule or a different augmentation source, not pHash ≤ 4.
