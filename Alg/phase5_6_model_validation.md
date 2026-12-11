# Phases 5+6 — Model Selection & Validation — Project 63: Cotton Leaf Disease Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 5+6 worker (parent coordinator 0eb536b7)
- **Scope:** model selection (Phase 5) and training/validation verification (Phase 6), on the
  Phase 2/3/4 record. Originals never modified; no original file was written to.
- **Method:** (a) stored-output audit of the 40-cell full notebook
  `63-cotton-leaf-disease-full.ipynb` (7-model comparison, selection by validation accuracy,
  cell 33) and of `63-reexecuted.ipynb` / `63-corrected.ipynb`; (b) independent refit of **all
  seven model rows** from the project `features.csv` (1,149 × 227) with
  `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1 — the same
  environment as the Phase 3 local run), using the notebook's own protocol (StandardScaler fit
  on train; **all** models, including trees and kNN, on the scaled matrix; StratifiedKFold(5,
  shuffle, seed 42) on train only; split 804/172/173, seed 42, from `split_manifest.csv`);
  (c) aHash/dHash/pHash near-duplicate audit implemented directly (PIL +
  `scipy.fftpack.dct`, no imagehash package) over the 1,149 clean originals; (d) Wilson score
  CIs (z = 1.96), bootstrap macro-F1 CIs (2,000 resamples, seed 42, percentile method), McNemar
  tests (continuity-corrected χ² + exact binomial two-sided); (e) audit-computed feature-group
  ablations (RandomForest, same protocol — this phase's own measurement, not project output);
  (f) audit-computed calibration (log-loss / Brier / ECE) from predicted probabilities where
  available. No notebook was re-executed; no download. Analysis script:
  `~/workspace/master-research-audit/working/63/phase5_6_analysis.py`, results
  `phase5_6_results.json`, refit table `phase5_6_refits.csv`, log
  `phase5_6_analysis.log` (+ `phase5_6_analysis_stdout.log`); hash audit
  `phase5_6_hash_audit.py` + `phase5_6_hash_results.json` + `phase5_6_hashes.npz`;
  leakage/floor fix-up `phase5_6_fix_leakage.py`.
- **Headline verdict: the seven model rows are real, exactly reproducible measurements —
  every number in the staged table reproduces to 0.0000 including every CV fold, and the
  selection that crowned RandomForest was made on the validation set, not the test set — but
  the RF win over ExtraTrees / XGBoost / HistGradientBoosting is 0–1 test images and not
  statistically significant, ExtraTrees ties RF on test (0.9191), the split is not
  leakage-free under the project's own aHash ≤ 5 rule (4,595 train–test pairs), and the
  measured leakage impact on the strict pHash definition is ~0 (unflagged test 0.9167 vs full
  0.9191). The honest headline stays RF test 0.9191 (Wilson 95% CI 0.869–0.951) with
  macro-F1 0.9203 — now with all seven models test-evaluated for the first time.**

## 0. Read-this-first: what is full-data and what is audit-computed

Every number in §§1–6 below is a **full-data** measurement (clean set 1,149; test n=173)
unless it is explicitly labelled audit-computed. Unlike Project 62, there is no subset/full-data
split in this project: the full dataset is on disk, the features are the project's
`features.csv`, and the refit below reproduces the project's own local run exactly.
The two audit-computed layers are: (i) **test evaluations of the six non-RF models** — the
project never test-evaluated them (only RF has a project test score); their test accuracies,
macro-F1s, per-class tables, McNemar comparisons and calibration are this phase's
measurements, labelled as such until Phase 12 folds them into the final notebook; and
(ii) the **ablations and calibration**, which exist nowhere in the project. The corrected
notebook's features are **bit-identical** to the original notebook's (max abs diff 0.0 between
`reexec/features.csv` and `reexec_corr/features.csv`, and 0.0 vs the project `features.csv`),
because the corrected notebook changed no feature code — so the §1 refit is simultaneously
the original-features refit and the corrected-features refit, and no second refit table is
needed. (Phase 3's corrected notebook changed cells 0, 17, 21, 26, 28, 31, 32 only.)

**Two method notes from this phase's own execution, recorded so Phase 10/12 do not repeat
them.** (1) Row order matters: the first refit attempt built train/val/test by boolean mask
over clean-set order and reproduced nothing (RF test 0.9133, CV 0.9266); the notebook builds
them from `train_test_split`'s shuffled row order, and StratifiedKFold fold assignment plus
RandomForest/XGBoost bootstrap draws both depend on that order. The successful refit uses
the replay's exact row order (verified: replay test order == manifest test order, RF correct
159 in manifest order). That first attempt was discarded, not reported as a result. (2) A
service restart killed the first analysis run mid-HGB (CPU 24:11, no HGB line logged); the
rerun completed in 3,285.1 s total, HGB alone 2,788.3 s (vs 1,265.7 s in the stored run —
shared-CPU throttling on this machine; budget ~25+ min was overrun, as the task anticipated).
(3) The rerun's own leakage/floor sections were initially wrong: the seed-stability loop
reassigned `idx_te` (seed 123's split) and the later sections used the shadowed variable, so
they measured the seed-123 test set. Caught by cross-checking flagged counts against the
hash JSON; recomputed correctly from the saved seed-42 predictions in
`phase5_6_fix_leakage.py`; the buggy values are kept in `phase5_6_results.json` under
`leakage_superseded_buggy` / `floor_superseded_buggy`, the script variable is renamed, and
§2/§5.6 below use only the corrected numbers. No other section is affected (nothing else
after the seed loop uses `idx_te`).

## 1. All tried models — reproduced and tabulated

Every row below was reproduced **exactly** (all deltas 0.0000 to 4 decimals, including every
CV fold) by the independent refit. The seven rows are therefore no longer merely "local-run
values" in the unverified sense — they are local-run values now independently reproduced
bit-for-bit. They remain local-environment measurements (scikit-learn 1.9.1): the published
Kaggle run (1.6.1) printed scores only for the kept model (RF), so the other six rows cannot
be presented as published-run results — but they are the project's own full-notebook rows,
reproduced exactly.

### 1.1 Full 7-model table — refit (train 804 / val 172 / test 173)

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Test acc | Test macro-F1 | Test weighted-F1 | Correct (n=173) |
|---|---|---|---|---|---|---|---|---|
| **RandomForest (300 trees, balanced_subsample) — kept** | 1.0000 | **0.9303 ± 0.0257** | 0.9441, 0.9627, 0.8944, 0.9441, 0.9062 | **0.9535** | **0.9191** | **0.9203** | 0.9204 | 159 |
| ExtraTrees (300 trees, balanced) | 1.0000 | 0.9266 ± 0.0221 | 0.9379, 0.9503, 0.8944, 0.9441, 0.9062 | 0.9419 | **0.9191** | 0.9200 | 0.9200 | 159 |
| HistGradientBoosting (200 iters, lr 0.05, balanced) | 1.0000 | 0.9216 ± 0.0242 | 0.9255, 0.9627, 0.8944, 0.9255, 0.9000 | 0.9477 | 0.9133 | 0.9107 | 0.9127 | 158 |
| XGBoost (200 trees, depth 6, lr 0.05, subsample 0.8) | 1.0000 | 0.9116 ± 0.0349 | 0.9130, 0.9689, 0.8758, 0.9255, 0.8750 | 0.9419 | 0.9133 | 0.9105 | 0.9119 | 158 |
| SVM RBF (C=10, balanced) | 1.0000 | 0.8880 ± 0.0251 | 0.9068, 0.9255, 0.8696, 0.8820, 0.8562 | 0.9128 | 0.8902 | 0.8895 | 0.8894 | 154 |
| LogisticRegression (multinomial, C=1.0, balanced) | 1.0000 | 0.8308 ± 0.0316 | 0.8820, 0.8447, 0.8261, 0.8137, 0.7875 | 0.8605 | 0.8555 | 0.8548 | 0.8546 | 148 |
| kNN (k=5) | 0.9154 | 0.8159 ± 0.0237 | 0.8447, 0.8012, 0.7950, 0.8447, 0.7937 | 0.8547 | 0.8324 | 0.8160 | 0.8249 | 144 |

Notes:
- Deltas vs the staged `results_summary.csv` (local values): **0.0000 on every cell** —
  train, CV mean, CV std, every CV fold, val, for all seven rows; RF test / macro-F1 also
  0.0000. The staged CSV, the full notebook's stored table, and this refit agree.
- Deltas vs the **published** RF row (Kaggle, sklearn 1.6.1): CV mean −0.0025 (0.9303 vs
  0.9328); folds 1–3 identical, folds 4–5 −0.0062 / −0.0063 (0.9441/0.9062 vs 0.9503/0.9125).
  Test, macro-F1, val and every per-class number agree exactly. The published-vs-local gap
  is the known fold-assignment version effect, already disclosed in REPORT §7.
- **All three rankings crown RandomForest** (val RF 0.9535 > HGB 0.9477 > XGB = ET 0.9419;
  CV RF 0.9303 > ET 0.9266 > HGB 0.9216; test RF = ET 0.9191 > XGB = HGB 0.9133). Selection
  by val, by CV, or by test would pick the same model — but the test margin over ET/XGB/HGB
  is 0–1 images (§5.2), so the crown is a point-estimate ranking, not an established
  superiority.
- **Four models clear 90% on test** (RF, ET, XGB, HGB — audit-computed except RF). REPORT
  §5.4/§7.1's "the only model with a verified 90%+ held-out test accuracy" was true of the
  *project's* evaluations (only RF had been test-evaluated) and does not survive this audit's
  test evaluation of the other models. The final notebook's keep-only-RF rule rested on an
  unmeasured premise (see C63-1).
- Train–test gaps: LogReg 0.1445, SVM 0.1098, RF 0.0809, ET 0.0809, XGB 0.0867, HGB 0.0867,
  kNN 0.0831. Six of seven models memorise train perfectly (1.0000) — the project's 0.10-gap
  overfit rule (train − CV) is what matters, not train − test: gaps are 0.0697 (RF), 0.0734
  (ET), 0.0784 (HGB), 0.0884 (XGB), 0.1120 (SVM), 0.1692 (LogReg) — all inside the 0.10
  tolerance except LogReg and SVM, which the project's rule never applied to (it checks only
  the best model).
- Test–CV gaps: RF −0.0112, ET −0.0075, HGB −0.0083 (test *below* CV), XGB +0.0016, SVM
  +0.0022, LogReg +0.0247, kNN +0.0165. The kept model's test score sits *below* its CV —
  there is no test-above-CV optimism signature for the winner (§5.5).
- CV fold spread is real but modest: RF folds span 0.8944–0.9627 (6.8 points); LogReg's
  span is widest (0.7875–0.8820, 9.5 points) while XGBoost has the largest CV std
  (0.0349 pop. / 0.0391 sample) with folds spanning 0.8750–0.9689. The test score
  (0.9191) sits inside the RF fold range, as an honest CV should show.
- The staged CSV's mixed provenance is visible in this table: its RF row carries the
  *published* CV (0.9328 ± 0.0254, folds 0.9503/0.9125) while the other six rows carry
  *local* CV values, and only the RF row has test columns filled — exactly as REPORT §7
  intro / §12 disclose. The CSV is a disclosed construction, not a fabrication (Phase 3 §3).

### 1.2 Baselines

| Baseline | Test (n=173) |
|---|---|
| Majority class (Fusarium Wilt, 48/173) | **0.2775** |
| Chance (1/5) | 0.2000 |

RF beats the majority baseline by 64.16 points (as REPORT §7 states). Every model beats it
by 55–64 points; even kNN clears it by 55.5 points.

### 1.3 Corrected notebook — same table

The corrected notebook (`63-corrected.ipynb`) changes no feature code and no model code
except the cell-32 labelling fix and the cell-28 literal removal, so its feature matrix is
bit-identical (max abs diff 0.0) and its 7-model table is this table, with one exception:
its leakage demonstration (cell 32) gives leaky 0.9306 / inflation **+1.16 points** instead
of 0.9075 / −1.16 (Phase 3, C-03). All other headline numbers are unchanged in the
corrected run. The +1.16 does **not** isolate leakage (see §2.3).

## 2. Leakage analysis — the full data is on disk, so this audit runs it

### 2.1 Exact duplicates: verified absent from the clean set

MD5 recomputation over the 1,149 clean originals (Phase 2, reproduced here in the hash
audit's reconstruction): 1,149 unique hashes, 0 duplicate groups — as expected, dedup
already removed them. The exact-duplicate audit is closed.

### 2.2 Near-duplicates (pHash / dHash / aHash) on the 1,149 clean originals

First perceptual-hash audit ever run on this project over the originals themselves
(Phase 4 open item 5; Phase 2 P2-3 said it was never done). Hashes computed from the image
files on disk; pairs counted across splits only; 659,826 clean–clean pairs.

| Hash | Threshold | Cross-split pairs | Train–test pairs | Test images with a train partner | Same-label / cross-label (train–test) |
|---|---|---|---|---|---|
| pHash | ≤ 0 | 4 | 1 | 1 | 1 / 0 |
| pHash | ≤ 2 | 7 | 3 | 3 | 3 / 0 |
| pHash | ≤ 4 | 13 | **7** | **5** | 7 / 0 |
| pHash | ≤ 5 | 16 | 8 | 6 | 8 / 0 |
| pHash | ≤ 8 | 43 | 20 | 17 | 15 / 5 |
| dHash | ≤ 0 | 6 | 3 | 3 | 3 / 0 |
| dHash | ≤ 2 | 15 | 9 | 5 | 7 / 2 |
| dHash | ≤ 4 | 94 | 54 | 23 | 31 / 23 |
| dHash | ≤ 5 | 229 | 125 | 37 | 68 / 57 |
| dHash | ≤ 8 | 2,244 | 1,028 | 113 | 456 / 572 |
| aHash | ≤ 0 | 26 | 9 | 9 | 7 / 2 |
| aHash | ≤ 2 | 824 | 323 | 74 | 142 / 181 |
| aHash | ≤ 4 | 5,521 | 2,340 | 142 | 872 / 1,468 |
| aHash | ≤ 5 | 10,823 | **4,595** | **161** | 1,673 / 2,922 |
| aHash | ≤ 8 | 42,104 | 18,879 | 172 | 6,160 / 12,719 |

Reading:
- **pHash is the discriminating hash here, and it finds almost no strict near-duplicate
  leakage: 7 train–test pairs at ≤ 4, covering 5 test images, ALL same-label.** At ≤ 8 it
  finds 20 pairs / 17 test images. There is no Hamming-0 train–test pair under pHash beyond
  a single same-label pair, and no cross-label pHash pair at ≤ 5 at all. The strict-copy
  leak is 5 test images out of 173 (2.9%).
- **dHash sits between the two:** 54 train–test pairs at ≤ 4 (23 test images), with
  cross-label pairs appearing from ≤ 2 — dHash is already matching generic similar-looking
  leaves, not copies, at these thresholds.
- **aHash at the project's own ≤ 5 threshold reproduces Phase 2 exactly (4,595 train–test
  pairs) — and flags 161 of 173 test images.** But 2,922 of its 4,595 train–test pairs are
  cross-label, and at ≤ 8 it flags 172/173 test images, which is absurd on its face. aHash
  is matching generic similar-looking leaves (same brightness/green mass), not near-copies.
  The two readings from Phase 2 §5.3 both stand: under the stated Hamming ≤ 5 rule the split
  leaks; the rule is so coarse on this data (all leaves, similar framing) that most flagged
  pairs are probably distinct leaves. What this phase adds is the pHash counter-evidence:
  under a hash that actually discriminates copies, the leak is 7 pairs, not 4,595.
- **The aHash-flagged subset scores LOWER, not higher** (§2.3) — the opposite of the
  leakage signature Project 61 measured (flagged 0.9583 vs unflagged 0.8330). The pHash-
  flagged subsets score perfectly but are n=5/17, i.e. too small to support any inflation
  claim in either direction.

### 2.3 Leakage sensitivity — RF on the near-duplicate-free test subset (as 61 did)

| Subset | Flagged test images | Flagged acc (correct) | Unflagged n | Unflagged acc (correct) | Full test acc |
|---|---|---|---|---|---|
| pHash ≤ 4 | 5 | 1.0000 (5/5) | 168 | **0.9167** (154/168) | 0.9191 |
| pHash ≤ 8 | 17 | 1.0000 (17/17) | 156 | **0.9103** (142/156) | 0.9191 |
| dHash ≤ 4 | 23 | 0.9565 (22/23) | 150 | **0.9133** (137/150) | 0.9191 |
| aHash ≤ 5 | 161 | 0.9130 (147/161) | 12 | 1.0000 (12/12) | 0.9191 |
| aHash ≤ 0 | 9 | 0.8889 (8/9) | 164 | 0.9207 (151/164) | 0.9191 |

Reading: removing the pHash-flagged test images moves the RF score by −0.24 points (≤ 4)
to −0.88 points (≤ 8) — i.e. the flagged images score *better* than the rest, so if
anything the strict-copy leak inflates the headline by **at most ~0.9 points, on n=5–17
flagged images**, and the unflagged accuracy (0.9103–0.9167) still clears 90%. The
leakage-free headline is 0.9167 (pHash ≤ 4) — statistically indistinguishable from 0.9191.
Under the aHash ≤ 5 rule the "unflagged" set is 12 images scoring 1.0000, which only
confirms that aHash ≤ 5 does not identify copies: the flagged 161 score *worse* (0.9130).
**The split is exact-duplicate-free and strict-copy-clean to within ~1 point, but it is
NOT leakage-free under the project's own aHash ≤ 5 definition (P2-3 stands, C63-2).** A
grouped split (Phase 4 open item 5) is still the missing experiment — this section measures
the leak's impact, it does not remove the leak.

### 2.4 The corrected leakage demonstration still cannot measure leakage (C-03 residual)

Phase 3 fixed the cell-32 labelling (folder-class labels): leaky 0.9306, inflation **+1.16
points** (was 0.9075 / −1.16 local, 0.9017 / −1.73 published). The sign flips — but the
+1.16 does not prove 1.16 points of leakage either: adding 1,110 correctly-labelled
in-distribution images to training would raise accuracy even if none were copies of test
leaves, and Phase 2 showed most of the 1,110 are *not* verified copies (nearest-class
agreement at chance, 23.9%). The demo as designed cannot separate leakage from a
larger-training-set benefit. **Neither −1.73 nor +1.16 may be quoted as a leakage
measurement** (C63-4). The honest statement is the one in §2.3: on verified strict
near-duplicates, the measured impact is ≤ ~0.9 points.

## 3. Per-class performance — audit-computed for all models (test n=173)

One test image is 2.1–3.8 points of per-class recall (support 26–48) — no strong per-class
claim is supportable beyond the ordering, which every model agrees on.

| Model | Alternaria F1 (R) | Bact. Blight F1 (R) | Fusarium F1 (R) | Healthy F1 (R) | Verticillium F1 (R) |
|---|---|---|---|---|---|
| RF | 0.9600 (0.9231) | **0.8077 (0.7241)** | 0.9474 (0.9375) | 1.0000 (1.0000) | 0.8866 (0.9773) |
| ET | 0.9804 (0.9615) | 0.7778 (0.7241) | 0.9574 (0.9375) | 1.0000 (1.0000) | 0.8842 (0.9545) |
| XGB | 0.9615 (0.9615) | 0.7500 (0.7241) | 0.9574 (0.9375) | 0.9804 (0.9615) | 0.9032 (0.9545) |
| HGB | 0.9615 (0.9615) | 0.7407 (0.6897) | 0.9574 (0.9375) | 1.0000 (1.0000) | 0.8936 (0.9545) |
| SVM | 0.9259 (0.9615) | 0.7273 (0.6897) | 0.9247 (0.8958) | 1.0000 (1.0000) | 0.8696 (0.9091) |
| LogReg | 0.9259 (0.9615) | 0.6182 (0.5862) | 0.8913 (0.8542) | 1.0000 (1.0000) | 0.8387 (0.8864) |
| kNN | 0.8000 (1.0000) | 0.5778 (0.4483) | 0.8632 (0.8542) | 0.9600 (0.9231) | 0.8791 (0.9091) |

Every model agrees on the structure: Healthy Leaf is trivially separable (F1 0.96–1.00),
Bacterial Blight is the hard class (recall 0.4483–0.7241; RF/ET/XGB all 0.7241 = 21/29),
Verticillium is high-recall / low-precision (RF precision 0.8113 — it absorbs Alternaria and
Fusarium errors). RF's Alternaria recall 0.9231 (24/26) vs the KAN paper's 0.7407 remains
indicative only (different test sets, Phase 4 banned claim 6). The three label-noise test
images (§5.6) are all Bacterial-Blight/Alternaria confusions of exactly this kind — see §5.6.

## 4. Is classical ML justified here? Ablations (audit-computed, RF, same protocol)

No ablation exists in the notebook or in REPORT.md (Phase 4 verdict D: Weak). The numbers
below are this phase's own measurement (RandomForest, same protocol: train-fit scaler,
5-fold CV seed 42, val + test). They are audit evidence, not project output, and must be
folded into the final notebook/report in Phase 12 if the paper claims anything about feature
value. Feature groups (227 total): colour moments 18 (RGB/HSV/LAB mean+std, f0–17); colour
histograms 48 (16-bin per channel, f18–65); leaf fractions 3 (green/yellow/brown, f66–68);
LBP texture 10 (f69–78); HOG shape 144 (f79–222); edge/sharpness/brightness/contrast 4
(f223–226). Colour = 69 features (moments + hist + fractions); texture = 156 (LBP + HOG +
edge/sharp).

| Feature set | n | CV mean ± std | Val | Test acc | Test macro-F1 | Δ test vs full |
|---|---|---|---|---|---|---|
| **Full (227)** | 227 | 0.9303 ± 0.0257 | 0.9535 | **0.9191** | **0.9203** | — |
| Colour-only (69) | 69 | **0.9390 ± 0.0218** | 0.9477 | 0.9133 | 0.9114 | −0.0058 |
| Texture-only (156) | 156 | 0.7463 ± 0.0170 | 0.8081 | 0.7572 | 0.7337 | −0.1619 |
| No LBP (drop 10) | 217 | 0.9278 ± 0.0226 | 0.9302 | 0.9191 | 0.9205 | 0.0000 |
| No HOG (drop 144) | 83 | 0.9365 ± 0.0289 | 0.9535 | **0.9306** | **0.9316** | **+0.0115** |
| No colour-hist (drop 48) | 179 | 0.9166 ± 0.0299 | 0.9302 | **0.9306** | **0.9328** | **+0.0115** |

("±" here is the population std computed from the printed 4-decimal folds, as in the
project's own convention.)

Reading (single seed-42 draw — every delta below is 0–2 test images, i.e. noise-scale, and
must be read as ordering evidence, not as established effects):
- **Colour carries the signal:** colour-only reaches 0.9133 test / 0.9114 macro-F1 — 99% of
  the full test accuracy — and its CV (0.9390) is *higher* than the full model's CV
  (0.9303). Texture-only is weak (0.7572 / 0.7337). The two groups are not complementary
  the way they were in Project 62: here colour alone nearly saturates the model.
- **HOG adds nothing on this split:** dropping all 144 HOG features *raises* test accuracy
  to 0.9306 (+2 images) and macro-F1 to 0.9316, and CV *also* rises (0.9303 → 0.9365).
  Test and CV agree in direction, which is more than noise usually gives — but it is still
  one seed, and no feature should be dropped on this evidence alone. A repeated-seed
  ablation (Phase 10/12) is the missing measurement (C63-9).
- **LBP adds nothing either:** dropping LBP leaves test accuracy unchanged (0.9191) and
  macro-F1 a hair higher (0.9205), while CV falls slightly (0.9303 → 0.9278). Test and CV
  disagree in direction — no conclusion either way.
- **Colour histograms may hurt on test — do not act on this yet:** dropping hist_0–47
  raises test accuracy to 0.9306 (+2 images) and macro-F1 to 0.9328, while CV *falls* to
  0.9166. Test and CV disagree in direction, exactly as in Project 62's no-colour-hist
  ablation (+2.25 test points, CV down). No feature should be dropped on this evidence.
- **Classical ML is justified as a baseline, not as a solution:** the full 227-feature RF
  beats every single-group model by 16 test points (texture-only), the feature groups behave
  sensibly (colour ≫ texture), and the pipeline is CPU-only and reproducible. But the
  ceiling is visible in the same table: the best handcrafted combination reaches 0.9191 on
  this split, Bacterial Blight recall stays at 0.7241, and the literature's closest classical
  analogue (Gabor → SVM at 92%, different dataset — Phase 4 source 19) sits at the same
  level. The honest framing is "classical baseline", exactly as Phase 4 verdict E states.
- Caveat: this ablation varies only RF. Whether the same ordering holds for the SVM or
  LogReg (whose scores move most across feature sets in other projects) was not tested. A
  per-model ablation is a Phase 10/12 item, not done here.

## 5. Statistical rigour

### 5.1 Confidence intervals

| Model | Test acc | Wilson 95% CI (accuracy) | Test macro-F1 | Bootstrap 95% CI (macro-F1, 2,000 resamples) |
|---|---|---|---|---|
| RandomForest — kept | 0.9191 (159/173) | **[0.8688, 0.9512]** | 0.9203 | **[0.8776, 0.9563]** |
| ExtraTrees | 0.9191 (159/173) | [0.8688, 0.9512] | 0.9200 | [0.8762, 0.9564] |
| XGBoost | 0.9133 (158/173) | [0.8619, 0.9468] | 0.9105 | [0.8669, 0.9497] |
| HistGradientBoosting | 0.9133 (158/173) | [0.8619, 0.9468] | 0.9107 | [0.8651, 0.9499] |
| SVM RBF | 0.8902 (154/173) | [0.8348, 0.9286] | 0.8895 | [0.8397, 0.9332] |
| LogisticRegression | 0.8555 (148/173) | [0.7954, 0.9002] | 0.8548 | [0.8007, 0.9039] |
| kNN | 0.8324 (144/173) | [0.7696, 0.8807] | 0.8160 | [0.7541, 0.8724] |

- The RF Wilson interval is 8.2 points wide; every pair of models' intervals overlaps
  heavily — RF's interval covers ET, XGB, HGB and SVM entirely, and reaches down to 0.8688.
  On n=173, the entire 7-model ranking above kNN lives inside sampling noise — the CIs say
  so directly. The 90% quality gate is cleared by the point estimate (0.9191) but the
  interval dips to 0.8688: "clears 90%" is a point-estimate statement, not a
  confidence statement.
- Bootstrap means are within 0.002 of the point estimates in every row (no resampling bias).
- The RF and ET macro-F1 CIs are nearly identical ([0.878, 0.956] vs [0.876, 0.956]): the
  two models are statistically indistinguishable on this test set.

### 5.2 McNemar — kept model vs each other model (test, n=173, paired)

| Comparison (RF vs …) | RF-only right | Other-only right | χ² (continuity-corrected) | p | Exact binomial p | Significant? |
|---|---|---|---|---|---|---|
| LogisticRegression | 16 | 5 | 4.76 | 0.0291 | 0.0266 | Nominal only |
| SVM RBF | 10 | 5 | 1.07 | 0.3017 | 0.3018 | No |
| ExtraTrees | 3 | 3 | 0.17 | 0.6831 | 1.0000 | **No** |
| XGBoost | 3 | 2 | 0.00 | 1.0000 | 1.0000 | **No** |
| HistGradientBoosting | 3 | 2 | 0.00 | 1.0000 | 1.0000 | **No** |
| kNN | 23 | 8 | 6.32 | 0.0119 | 0.0107 | Nominal only |

- **The RF win over the next-best models is NOT statistically significant** (vs ET/XGB/HGB
  p = 0.68–1.00 — the models disagree on only 5–6 of 173 test images). After Bonferroni
  correction for the 6 comparisons (α = 0.0083), **no** pairwise difference is significant;
  the nominal p = 0.029 vs LogReg and p = 0.012 vs kNN do not survive correction. "RF wins"
  is a point-estimate ranking, not an established superiority. The paper must not claim RF
  "beats" any other model (C63-1).
- The ET comparison (p = 1.00, 3–3 discordant) is the sharpest statement: ET ties RF on
  test accuracy (159 correct each) and the two models disagree on only 6 test images.

### 5.3 Seed stability — the ranking shuffles, the RF win survives as a tendency

No repeated-seed run exists anywhere in the project. This phase re-ran six models at five
split seeds (0, 1, 2, 42, 123; same 70/15/15 protocol, fit+test only; HGB excluded on cost
— one HGB fit+CV already took 2,788 s in this phase):

| Seed | LogReg | SVM | RF | ET | XGB | kNN |
|---|---|---|---|---|---|---|
| 0 | 0.8497 | 0.8728 | 0.9306 | 0.9133 | 0.9249 | 0.8497 |
| 1 | 0.8960 | 0.9306 | 0.9364 | **0.9538** | 0.9249 | 0.8671 |
| 2 | 0.8613 | 0.8902 | **0.9538** | 0.9249 | 0.9480 | 0.8150 |
| 42 (project seed) | 0.8555 | 0.8902 | **0.9191** | 0.9191 | 0.9133 | 0.8324 |
| 123 | 0.8497 | 0.9075 | **0.9480** | 0.9306 | 0.9249 | 0.8150 |
| **Mean ± SD** | 0.8624 ± 0.0194 | 0.8983 ± 0.0219 | **0.9376 ± 0.0138** | 0.9283 ± 0.0156 | 0.9272 ± 0.0127 | 0.8358 ± 0.0226 |
| **Range** | 0.8497–0.8960 | 0.8728–0.9306 | 0.9191–0.9538 | 0.9133–0.9538 | 0.9133–0.9480 | 0.8150–0.8671 |

- Test accuracy across five seeds: RF range 0.9191–0.9538 (3.5 points), SD 0.0138. That is
  far tighter than Project 62's subset (SD 0.0543, range 12.4 points) — the larger test set
  (n=173 vs n=89) and the stronger signal help — but the range still covers the whole
  RF–SVM gap (2.9 points) and the whole RF–LogReg gap is only 2.9× the SD.
- **The RF win survives a seed redraw as a tendency, not as a fixed ranking:** RF has the
  highest mean (0.9376) and is top or tied-top in 4 of 5 seeds, but ET wins seed 1 outright
  (0.9538 vs RF 0.9364) and XGB is within 1 point of RF in 3 of 5 seeds. Any claim that
  rests on the single seed-42 test ranking — including "RF is best" — is a claim about one
  draw; the multi-seed picture says "RF/ET/XGB are a tied leading group".
- Mechanical note: CV was not recomputed per seed (fit+test only), so no CV-comparability
  caveat of the Project 62 kind arises here; the seed table's test accuracies are mutually
  comparable (same protocol, only the split seed changes).

### 5.4 Overfit / underfit verdict

| Model | Train | CV | Test | Train–test gap | Train–CV gap | Verdict |
|---|---|---|---|---|---|---|
| LogisticRegression | 1.0000 | 0.8308 | 0.8555 | 0.1445 | 0.1692 | Memorises train; weakest CV — capacity/fit issue, not the kept model |
| SVM RBF | 1.0000 | 0.8880 | 0.8902 | 0.1098 | 0.1120 | Memorises train; train–CV gap above the 0.10 rule |
| RandomForest (kept) | 1.0000 | 0.9303 | 0.9191 | 0.0809 | 0.0697 | **NOT OVERFIT by the project's 0.10-gap rule** (gap 0.0697 < 0.10); train 1.0 is memorisation, honest generalisation estimate is the test score |
| ExtraTrees | 1.0000 | 0.9266 | 0.9191 | 0.0809 | 0.0734 | Same verdict as RF |
| XGBoost | 1.0000 | 0.9116 | 0.9133 | 0.0867 | 0.0884 | Same verdict as RF (gap inside tolerance) |
| HistGradientBoosting | 1.0000 | 0.9216 | 0.9133 | 0.0867 | 0.0784 | Same verdict as RF |
| kNN | 0.9154 | 0.8159 | 0.8324 | 0.0831 | 0.0995 | Weakest model; no memorisation (train 0.9154) |

- Learning curve (RF, stored, Phase 3 §1): train 1.0 → 1.0, CV 0.8445 → 0.9229 (3-fold).
  The CV curve is still rising at full training size — consistent with a data ceiling, not
  with a model that has stopped learning. The notebook's own underfit verdict (CV < 0.80)
  does not trigger for RF (CV 0.9303, well above 0.80).
- The project's overfit verdict stands for the kept model on all three rankings (val, CV,
  test): NOT OVERFIT by its own rule, with the honest caveat that train 1.0 is memorisation
  and the test score is the generalisation estimate.

### 5.5 Test-used-for-selection assessment — PASS, with a gate caveat

- Full notebook **cell 33**: `res_df.sort_values("val_acc")`, `best_key = res_df.iloc[0]`
  — the model is selected by **validation** accuracy, in code, explicitly ("best model by
  val accuracy: RandomForest … 0.9535"). The final 34-cell notebook asserts that winner
  (`best_key` literal + the Phase 3 C-02 literal, since fixed) but **inherits** a
  val-selected winner, not a test-selected one. The test set is touched once for the kept
  model (full notebook cell 36 / original cell 30) and once for the leakage demo.
- **The 90% test gate (REPORT §5.4/§7.1):** the final notebook keeps only models that
  "clear 90% on the held-out test" — so the test set *does* decide which models appear in
  the final notebook and the report. That gate is why the other four 90%+ validators were
  never test-evaluated in the project, and why their test scores were unknown until this
  audit. The gate did not change *which* model was kept (val already crowned RF, and §1
  shows test would crown RF too, tied with ET) — but it did suppress the comparison. The
  honest correction (Phase 12) is to test-evaluate all seven models in the final notebook
  (done here as audit measurement) and drop the test-gate framing.
- **Leakage demo uses test information by design** (cell 32/38 selects the 1,110 copies by
  Hamming distance to *test* leaves) — but the demo is labelled "NOT A RESULT", does not
  feed model selection, and its corrected reading is "cannot measure leakage" (§2.4).
- **Mitigating fact, measured here:** selection by CV would pick the same winner (CV
  ranking RF > ET > HGB > XGB matches the val ranking's top), and selection by test would
  pick RF tied with ET. The test-selection flaw of Project 62 does not exist here; the
  winner's test–CV gap is **−1.12 points** (test *below* CV), so there is no
  test-optimism to explain away.
- Note the asymmetry with the val split: unlike Project 62, this project *did* use its val
  split — for selection (val accuracies drive the ranking) and for the class-weight check
  (balanced 0.9535 vs none 0.9477). The val split was spent correctly.

### 5.6 Winner's curse — quantified, and small

- Test–CV gaps (§1.1): RF −0.0112, ET −0.0075, HGB −0.0083 — the top three models all score
  *below* their CV on test. A winner's-curse signature would be a positive test–CV gap for
  the selected model; it is absent.
- Bootstrap winner's-curse estimate (2,000 resamples of the test set, 7 models): expected
  max test accuracy over the seven models 0.9259 vs expected RF test accuracy 0.9183 —
  **expected optimism had selection been by test is +0.76 points**. But selection was by
  val, not test, so 0.76 points is an upper bound on a bias that mostly does not apply.
- In 54.75% of bootstrap resamples some *other* model beats RF on test — a coin flip. The
  RF win is not robust to resampling the test set; the leading group (RF/ET/XGB/HGB) is.

### 5.7 Worst-case floor for the 25 label-noise images (hostile assumption, as in 62)

Only **3** of the 25 alphabetically-first-labelled clean images (Phase 2 P2-1) fall in the
test set — `alternaria_(35).png`, `alternaria_(97).png`, `bacterial_(162).png` — and RF
gets **0 of the 3 right** against their folder labels. The detail is striking: in all three
cases RF predicted exactly the duplicate twin's class (Verticillium Wilt, Verticillium
Wilt, Fusarium Wilt — verified by MD5: the twins are `verticillium_(236).png`,
`verticillium_(134).png`, `fusarium_(83).png`).

| Floor | Value | Reading |
|---|---|---|
| Hostile floor (strip all noise-test images RF got right) | **0.9191** (159/173) | Unchanged — RF got none of the 3 right, so there is nothing spurious to strip |
| Stricter floor (strip all 3 noise-test images regardless) | **0.9017** (156/173) | Still clears 90% |
| Opposite reading (twin label is the true label in all 3) | 0.9364 (162/173) | RF would be right on all 3 — the headline could be 1.7 points *higher*, not lower |

The label noise in test therefore cannot deflate the headline below 0.9017 under any
hostile assumption, and the three images are evidence *for* RF's discrimination (it picks
the twin class) rather than against it — conditional on the twin label being true, which is
unverified. The honest statement: **label noise moves the headline by at most ±1.7 points,
and the observed direction is upward, not downward.** This is the opposite of the report's
own framing, which presents the (wrong) ~200-image noise as a ceiling on the score — the
real 25-image noise, with 3 in test, is a ±1.7-point uncertainty, and the ceiling argument
in REPORT §8 must be rewritten (Phase 12).

## 6. Calibration (audit-computed — no calibration exists in the project)

No calibration is reported anywhere in either notebook or in REPORT.md: no predicted
probabilities are saved, no log-loss, Brier score, ECE, or reliability diagram exists. The
numbers below are computed post-hoc from refit probabilities on the test set (n=173) and
are labelled audit-computed, not project output. SVM has no probabilities
(`probability=False`) — no calibration is computable for it without refitting with
`probability=True`.

| Model | Log-loss | Brier, multiclass | ECE-10 | Mean max-prob |
|---|---|---|---|---|
| XGBoost | **0.2634** | 0.1342 | **0.0328** | 0.9370 |
| HistGradientBoosting | 0.3029 | **0.1266** | 0.0688 | 0.9782 |
| RandomForest | 0.3400 | 0.1574 | 0.1382 | 0.7882 |
| ExtraTrees | 0.3631 | 0.1657 | 0.1642 | 0.7617 |
| LogisticRegression | 0.4352 | 0.1996 | 0.0721 | 0.9243 |
| kNN | 0.9433 | 0.2275 | 0.0312 | 0.8266 |
| SVM | — (no probabilities) | — | — | — |

- Reference points: chance log-loss ln 5 = 1.609; every probability model beats chance
  comfortably. XGBoost is the best-calibrated model (lowest log-loss and ECE) despite
  ranking 3rd–4th on accuracy — calibration and accuracy disagree about which model is
  "best", which is itself a reason the paper should report both.
- HGB has the lowest Brier score but the highest mean max-probability (0.9782) — it is
  overconfident: near-certain probabilities with ECE 0.0688. RF/ET are underconfident
  (mean max-prob 0.76–0.79) with the worst ECEs (0.1382 / 0.1642) — the kept model is the
  second-worst-calibrated of the six probability models. Neither direction is usable
  without a reliability diagram, which n=173 can barely support (10 bins × 173 images ≈
  17 per bin).
- kNN's ECE (0.0312) looks good but its log-loss (0.9433) is by far the worst — its
  probabilities come from 5 neighbours, so they are coarse (multiples of 0.2) and the ECE
  bins hide the miscalibration. Do not quote kNN's ECE without its log-loss.
- No full-data calibration beyond this test set is computable (no other predictions on
  disk). The final paper must not claim calibrated probabilities; nothing in the project
  supports it.

## 7. Issue list (Phases 5+6)

| # | Severity | Issue | Evidence |
|---|---|---|---|
| C63-1 | **Major** | **RF win over ET/XGB/HGB is not statistically significant, and ET ties RF on test.** McNemar vs ET/XGB/HGB: p = 0.68–1.00 (5–6 discordant images); after Bonferroni (α = 0.0083, 6 comparisons) no pairwise difference is significant at all. Four models clear 90% on test (audit-computed), so REPORT's "only RF clears 90% on test" justification for keeping only RF does not survive the audit's test evaluation. "Best model" is a point-estimate ranking. | §5.2; §1.1 |
| C63-2 | **Major** | **Split is not leakage-free under the project's own aHash ≤ 5 rule.** 4,595 train–test pairs span the split (Phase 2 P2-3 reproduced exactly here, plus 10,823 cross-split pairs overall). The strict-copy leak (pHash ≤ 4: 7 pairs, 5 test images) is tiny and its measured impact is ≤ ~0.9 points (§2.3), but "leakage-free" as an absolute remains unclaimable until a grouped split is run. | §2.2–2.3 |
| C63-3 | **Major** | **No deep-learning comparator on the clean split.** No EfficientNetB0 / ConvNeXt / small CNN run exists on the project's exact clean split. The classical-vs-deep gap on identical footing is unknown, and the "0.9191 vs 0.9535" gap cannot be decomposed into model gap vs protocol gap (Phase 4 open item 4; REPORT §10 item 4). | Phase 4 §7.4 |
| C63-4 | **Major** | **The corrected leakage demo (+1.16) still cannot measure leakage, and the published −1.73 must not be quoted as "no inflation".** The corrected demo confounds leakage with more-training-data (most of the 1,110 are not verified copies). The only leakage measurement in this audit is §2.3 (≤ ~0.9 points on strict near-duplicates). | §2.4; Phase 3 C-03 |
| C63-5 | **Minor** | CV "±" is the population std (NumPy ddof=0): RF ±0.0257 vs sample std 0.0287; XGBoost ±0.0349 vs 0.0391. Understates fold spread by ~11–12% relative. Per-fold scores were never printed by the project (measured here, §1). | §1.1 |
| C63-6 | **Minor** | Pre-CV scaler fit (C-06) — quantified negligible in this phase: in-fold-scaler CV vs pre-scaled CV: LogReg 0.8308 vs 0.8308 (delta 0.0000), SVM 0.8880 vs 0.8880 (0.0000), kNN 0.8147 vs 0.8159 (−0.0012). Real but immaterial; trees are invariant to the monotone scaling anyway. | §1 refits; C-06 follow-up |
| C63-7 | **Minor** | No calibration in the project (no log-loss/Brier/ECE/reliability diagram; SVM has no probabilities at all). Audit-computed calibration (§6) now exists but is not project output; the kept model (RF, ECE 0.1382) is second-worst-calibrated. Needs folding into the final notebook/report in Phase 12. | §6 |
| C63-8 | **Minor** | Per-class reports exist only for the kept model in the project; the other six models have no per-class table in the full notebook. The comparison is accuracy/macro-F1 only in project output (per-class for all seven measured here, §3). | §3 |
| C63-9 | **Minor** | HOG (and LBP) add nothing on this split — no-HOG test 0.9306 / CV 0.9365 both beat the full model; colour-only CV 0.9390 beats full CV. Single-seed evidence only (1–2 images); a repeated-seed ablation must precede any feature drop (Phase 10/12). | §4 |
| C63-10 | **Minor** | No repeated-seed stability in the project (single seed 42 for split, CV, and all models). Audit ran 5 seeds for six models (§5.3): RF test SD 0.0138, range 3.5 points; ranking among RF/ET/XGB shuffles across seeds. HGB has no repeated-seed measurement (cost). | §5.3 |
| C63-11 | **Info** | Phase 4's §5 contribution sentence and §3 wording still say "~200 clean images carry an alphabetically-first label" — superseded by Phase 2 P2-1 (25, not ~200). The wording must be corrected before Phase 22; the corrected sentence is in §9. | Phase 2 P2-1; §9 |
| C63-12 | **Info** | Demo (3/3) is a 3-sample anecdote, not evidence; correctly not headlined. Its first three test images are Fusarium/Healthy — the two best-recalled classes (REPORT §7 discloses this). | Stored outputs |
| C63-13 | **Info** | The 3 label-noise test images are all RF "errors" where RF predicted the duplicate twin's class — so the headline could be 0.9017–0.9364 depending on the true labels (§5.7). The noise is a ±1.7-point uncertainty, not a ceiling. | §5.7 |
| C63-14 | **Info** | Staged `results_summary.csv` mixes provenances in one table: the RF row carries published CV (0.9328) while the other six rows carry local CV, and only the RF row has test columns filled. Disclosed in REPORT §7/§12; the final paper must cite the published run's stored outputs, not the staged CSV (Phase 4 banned claim 16). | §1.1 |

**Counts: Critical 0, Major 4 (C63-1–C63-4), Minor 6 (C63-5–C63-10), Info 4 (C63-11–C63-14).**

## 8. Eight-check tally (same checks as Projects 61/62, computed honestly for 63)

| # | Check | Verdict | Evidence |
|---|---|---|---|
| 1 | Test never used for tuning | **PASS, with a gate caveat** | Selection is by **validation** accuracy (full notebook cell 33, `sort_values("val_acc")`); CV and test rankings would pick the same winner (tied with ET on test). Caveat: the 90% test gate (REPORT §5.4/§7.1) decides which models appear in the final notebook — that is why the other models' test scores were unknown until this audit. The leakage demo selects its 1,110 copies using test hashes, but it is labelled "NOT A RESULT" and feeds no selection. No test-selected model, no test-tuned hyperparameter. |
| 2 | Feature selection uses no test info | **PASS** | No feature selection was performed: all 227 features are used, for all models. This phase's ablation (§4) was computed *after* the fact and does not feed back into any reported model. Nothing to leak. |
| 3 | Scaling / imputation fit on train only | **PASS, with a minor caveat** | Scaler `StandardScaler().fit(X_train)` — train only, verified by code read and by exact refit. Imputation: none needed (0 NaN in `features.csv`, verified Phase 2 and in this pass). Caveat (minor, C63-6): CV runs on the pre-scaled training matrix, so scaler statistics include the validation folds. Quantified in this phase by re-running CV with the scaler inside each fold: deltas 0.0000 (LogReg, SVM) and −0.0012 (kNN), negligible. Trees use the scaled matrix too but are invariant to monotone scaling. |
| 4 | CV correctly implemented | **PASS, with a reporting note** | 5-fold StratifiedKFold (shuffle, seed 42) on train only; folds reproduce exactly in the independent refit (RF [0.9441, 0.9627, 0.8944, 0.9441, 0.9062]). Two notes: (a) the reported "±" is the **population** std — sample std is larger (RF 0.0287 vs 0.0257; C63-5); (b) per-fold scores were never printed by the project (measured here, §1). The learning curve uses 3-fold CV, undisclosed in REPORT (Phase 3 C-09). Test sits *below* CV for the top three models — no optimism signature. |
| 5 | Validation independent where required | **PARTIAL** | The val split was used correctly for selection, and the test set was untouched until the kept model's final evaluation — that part is clean, and it is the opposite of Project 62's failure. But there is no independent test validation of the *comparison* as a whole: six of seven models had no test evaluation in the project at all (measured here as audit-computed, §1). The val split is the only independent validation the comparison has. |
| 6 | Duplicates cannot leak between splits | **PARTIAL — exact-duplicate-free, strict-copy-clean, but not leakage-free under the project's own rule** | Exact MD5: 0 groups in the clean 1,149 (verified). Strict near-duplicates (pHash ≤ 4): 7 train–test pairs, 5 test images, all same-label; measured impact ≤ ~0.9 points (unflagged test 0.9167 vs full 0.9191). But under the project's own aHash ≤ 5 definition, **4,595 train–test pairs** span the split (Phase 2 P2-3, reproduced exactly here), so "leakage-free" must not be claimed. The aHash rule is too coarse to identify copies (161/173 test images flagged, flagged subset scores *worse*), and the pHash evidence says the true strict-copy leak is small — both facts must be stated together. |
| 7 | Results come from actual predictions | **PASS** | Independent refits from `features.csv` reproduce every reported number exactly: all seven rows (deltas 0.0000 on train/CV/folds/val, §1.1), the RF test score and macro-F1 (0.9191/0.9203), and the per-class report. Nothing is a typed-in number in the *results*. No provenance break of the Project 61 P56-2 kind: CSV, full notebook, and refit agree. |
| 8 | Reported performance reproducible | **PASS, qualified for the published run** | Local run: bit-exact on refit (see check 7), all seven rows, both feature tables (identical). Published run (RF test 0.9191 / CV 0.9328 ± 0.0254): test, macro-F1, val and per-class numbers reproduce exactly; CV differs only by the known sklearn 1.6.1-vs-1.9.1 fold effect (mean −0.0025, folds 4–5 −0.0062/−0.0063). Qualifications: (a) the six non-RF rows are local-run values, now independently reproduced (§1.1); (b) their test scores are this phase's audit-computed measurements, not project output (§1.1); (c) the staged CSV mixes published and local CV values in one table (C63-14). |

**Check tally: 5 PASS (1, 2, 3, 4, 7 — with minor caveats on 1, 3 and 4), 1 qualified PASS (8), 2 PARTIAL (5, 6), 0 FAIL.**

## 9. Which headline numbers the final paper may use

**May use (with the stated qualifications):**
- RandomForest: test accuracy **0.9191** (n=173; Wilson 95% CI 0.869–0.951), macro-F1
  **0.9203** (bootstrap 95% CI 0.878–0.956), CV **0.9328 ± 0.0254** (published; local
  0.9303 ± 0.0257, per-fold 0.9441, 0.9627, 0.8944, 0.9503, 0.9125) — **labelled as the
  published Kaggle run's stored outputs**, with the majority baseline 0.2775, the NOT OVERFIT
  verdict (train–CV gap 0.0697 < 0.10), the Bacterial Blight recall 0.7241, and the demo 3/3
  stated alongside. This is the project's headline, now independently reproduced locally.
- All seven model rows (§1.1) as a comparison table — now independently reproduced; the
  six non-RF test scores are audit-computed and must stay labelled as such until Phase 12
  folds them into the final notebook. The honest ranking statement is "RandomForest has the
  highest point estimate on validation, CV and (tied with ExtraTrees) test; no pairwise
  difference among RF/ET/XGB/HGB is significant".
- The leakage-free headline **0.9167** (RF on the pHash-≤4 near-duplicate-free test subset,
  n=168) as a sensitivity check alongside 0.9191 — never as a replacement headline.
- The ablation ordering (§4) and the calibration numbers (§6) as audit evidence, clearly
  attributed as such until folded into the final notebook in Phase 12.
- The seed-stability summary (RF test mean 0.9376 ± 0.0138 over 5 seeds, range
  0.9191–0.9538) alongside the seed-42 headline, never instead of it.
- Licence: Apache 2.0 (Phase 2 §6, verified) may be stated with attribution.
- **Corrected contribution sentence** (supersedes Phase 4 §5, which says "~200" — see
  C63-11): "On the 1,373-image, five-class Cotton Leaf Diseases dataset, after removing 224
  exact-duplicate files (222 groups, 25 of them cross-class) and training a 227-feature
  handcrafted colour–texture–shape RandomForest (300 trees, balanced_subsample) on the
  remaining 1,149 originals only — the augmented set excluded after an aHash audit found
  2,151 of 4,963 augmented images (43.34%) to be near-duplicates of an original — the model
  reaches 0.9191 test accuracy (n=173) and 0.9203 macro-F1, with 5-fold cross-validation of
  0.9328 ± 0.0254; a perceptual-hash audit finds 7 strict (pHash ≤ 4) near-duplicate pairs
  spanning train and test, and scoring on the near-duplicate-free test subset gives 0.9167;
  25 of the 1,149 clean images carry an alphabetically-first label that may not be the true
  label, and the 3 such images in the test set are all cases where the model predicted the
  duplicate twin's class, so the label-noise uncertainty on the headline is ±1.7 points."

**Must NOT use:**
- Any ranking of the seven models as an established result — "RandomForest has the highest
  point estimate" is the strongest supportable wording (C63-1, §5.2, §5.3).
- "Only RandomForest clears 90% on test" — ExtraTrees ties RF at 0.9191 and XGBoost /
  HistGradientBoosting clear 90% on test in this audit's measurement (C63-1).
- "Leakage-free" / "duplicate-free" as an absolute (4,595 aHash-≤5 train–test pairs span
  the split — C63-2, Phase 4 banned-claim #8).
- The published "−1.73 points, no inflation" claim, or the corrected "+1.16 points", as a
  leakage measurement — neither number isolates leakage (C63-4, Phase 4 banned-claim #9).
- The "~200 arbitrarily-labelled images" figure anywhere — it is 25 (Phase 2 P2-1, C63-11).
- "The 0.9191 is directly comparable to 95.35%" or any ranking vs 93.71%/95.35% without a
  common test set (Phase 4 banned claims 5, 7).
- The no-HOG / no-colour-hist ablations (+1.15 test points each) as a basis for dropping
  features — single-seed evidence, and the colour-hist ablation's CV disagrees in direction
  (C63-9).
- Calibrated probabilities — no calibration exists in the project (C63-7); RF is the
  second-worst-calibrated probability model in §6.
- Any accuracy ≥ 90% presented as beating deep learning, "state-of-the-art", or diagnostic /
  field-ready wording (Phase 4 banned claims 5, 10, 11 stand).

## 10. Open items for later phases

1. Test-evaluate all seven models inside the final notebook (fold the §1.1 test columns in)
   and drop the 90% test-gate framing (Phase 12; fixes C63-1 / check 1 caveat / check 5).
2. Grouped split: group near-duplicates (pHash ≤ 4 as the grouping rule, aHash ≤ 5 as the
   sensitivity rule) and re-split group-aware; re-measure RandomForest on the grouped split
   (Phase 12; fixes C63-2; Phase 4 open item 5). Visual inspection of a sample of the 7
   pHash ≤ 4 train–test pairs and of the aHash ≤ 0 identical-hash pairs (Phase 2 open item 2).
3. Deep comparator (EfficientNetB0 / small CNN) on the exact clean split, so the
   classical-vs-deep gap can be decomposed into model gap vs protocol gap (Phase 12; fixes
   C63-3; Phase 4 open item 4 — the single most important missing experiment).
4. Redesign the leakage measurement: rotation/flip-robust similarity + true source
   attribution; re-run the inflation check on verified copies only (Phase 12; fixes C63-4;
   Phase 3 open item 3). Retire both the −1.73 and +1.16 figures as leakage measurements.
5. Repeated-seed runs (3–5 seeds) for all seven models including HGB, and a repeated-seed
   ablation for HOG/LBP/colour-hist, before any feature is dropped (Phase 10/12; fixes
   C63-9, C63-10).
6. Fold the §4 ablation and §6 calibration (with a reliability diagram) into the final
   notebook/report (Phase 12; fixes C63-7, C63-8).
7. Report CV "±" as the sample std (or state ddof=0 explicitly) and print per-fold scores
   in the final notebook (Phase 12; fixes C63-5).
8. Resolve the 25 cross-class duplicate groups by expert review (or quarantine them) and
   re-measure — the 3 in-test images currently decide ±1.7 points of the headline (Phase 12;
   Phase 2 open item 4; §5.7).
9. Correct the "~200" label-noise claim everywhere it survives (README, REPORT §2/§5.2/
   §6.1/§8/§10, Phase 4 §3/§5) to 25 images / 25 groups, and rewrite the §8 label-noise
   ceiling argument as a ±1.7-point uncertainty (Phase 12/22; fixes C63-11, C63-13).
10. Correct or retract the published "−1.73 points, no inflation" claim in REPORT §7.6 and
    the abstract (Phase 12/22; fixes C63-4).

---
*Phases 5+6 complete. All refit numbers above are computed from the project `features.csv`
with the Phase 3 environment; stored notebook outputs and the staged CSV were used as the
comparison target, never as the source of a claimed number. No original file was modified.
One audit error was found and fixed in this phase (leakage/floor sections initially used a
seed-123 test set through a shadowed variable; corrected from the saved seed-42 predictions
— see §0). Total compute: refit + statistics 3,285.1 s (HGB alone 2,788.3 s), hash audit
30.0 s; one service restart killed the first analysis run mid-HGB and it was relaunched.*
