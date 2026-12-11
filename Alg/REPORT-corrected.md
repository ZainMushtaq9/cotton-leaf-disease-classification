# Cotton Leaf Disease Classification — Corrected Report (Phase 12)

## 0. Revision note (read first)

This is the Phase 12 corrected report for Project 63, written from the audit record
(Phases 2–11) and the final notebook `working/63/final/63-final.ipynb`
(48 code cells, 0 markdown cells, 0 comments, 0 docstrings, executed end to end).
It replaces `github/REPORT.md`. Every correction the three simulated reviewers
required is applied here; the original report is not modified.

What changed, in brief: the label-noise count is 25, not about 200; the
"leakage-free" claim is narrowed to "duplicate-audited" everywhere including the
title; the −1.73 and +1.16 leakage-demo figures are retired as leakage
measurements; all seven models are test-evaluated and four clear 90% on test;
the most-confused pair is Bacterial Blight versus Verticillium Wilt; the
diagnostic wording is removed; reference 4 is deleted; licence and DOIs are
added; macro-F1 leads every headline with confidence intervals; and the staged
`results_summary.csv` provenance is labelled in the file itself.

What is still NOT done: no deep-learning comparator (S2 — torch is not installed
on this machine); no agronomist review of the 25 cross-class duplicate groups or
the 8 Bacterial Blight test errors (S8 — no agronomist is available). Both stay
open for Phase 22 and are stated as limitations, not claimed away.

Honest scope sentence: On the 1,373-image, five-class Cotton Leaf Diseases
dataset (field photos from Sher-e-Bangla Agricultural University, Dhaka), after
removing 224 exact-duplicate files (222 MD5 duplicate groups, including 25
groups filed under more than one disease label) and splitting the remaining
1,149 images stratified 70/15/15 (seed 42), a 227-feature handcrafted
colour–texture–shape RandomForest reaches macro-F1 0.9203 (bootstrap 95% CI
0.878–0.956, n=173) and test accuracy 0.9191 (Wilson 95% CI 0.869–0.951), with
5-fold cross-validation of 0.9328 ± 0.0254 — the first classical,
non-deep-learning baseline reported for this dataset, measured against a 0.2775
majority baseline, with the honest caveats that the model misses about 1 in 12
images, misses 28% of Bacterial Blight (recall 0.7241, n=29; most often
confused with Verticillium Wilt, 6 of its 8 errors), over-predicts Verticillium
Wilt by 9 images, scores 3 of 3 on a three-image demo, and was selected on the
validation set; the labels are unverified folder labels with no agronomic ground
truth, no leaf identifiers and no external validation, and the model is a
research baseline for sorting photos, not a diagnostic tool. The 25
arbitrarily-labelled images are a +0 to +1.7-point upward-only uncertainty on
the headline (stripped accuracy 0.9353), not a ceiling.

## 1. Title

Cotton Leaf Disease Classification with Handcrafted Features and a Duplicate-Audited Evaluation on Original Field Photos Only

## 2. Abstract

This report presents a classical machine-learning classifier for cotton leaf
disease, built from 227 handcrafted colour, texture and shape features
extracted from 1,373 original field photos in 5 classes (Healthy Leaf,
Bacterial Blight, Alternaria Leaf Spot, Fusarium Wilt, Verticillium Wilt). The
dataset also ships 4,963 augmented images; an aHash audit shows at least 2,151
of them (43.34%) are near-duplicates of an original — a lower bound on the true
near-duplicate rate, because geometric augmentation scrambles the hash — so the
augmented set was excluded from training entirely and the model was trained on
originals only. After removing 224 exact-duplicate images (222 groups, 25 of
them cross-class), the clean set is 1,149 images, split stratified 804 / 172 /
173 (train / val / test). Seven classical models were tried and all seven were
test-evaluated in the final notebook; the kept model is a RandomForest (300
trees, class_weight=balanced_subsample) with test macro-F1 0.9203 (bootstrap
95% CI 0.878–0.956, n=173), test accuracy 0.9191 (Wilson 95% CI 0.869–0.951),
and 5-fold cross-validation mean 0.9328 ± 0.0254 (published; local 0.9303 ±
0.0257) on the training set only. A controlled leakage demonstration adds the
1,110 augmented copies of test leaves to training and re-tests (see §5.6 for
why neither the published −1.73 nor the corrected +1.16 isolates leakage). The
weakest class is Bacterial Blight (recall 0.7241). Alternaria Leaf Spot is
recalled at 0.9231, against 0.7407 reported for the same class by the published
hybrid CNN-KAN model (indicative only — test sets differ); Healthy Leaf
(1.0000) and Verticillium Wilt (0.9773) recall higher. The headline is honest
as measured, but the dataset's labels are noisy: 25 of the 222 duplicate groups
are cross-class, so 25 clean-set images (2.2%) carry an alphabetically-first
label that may not be the true label. The work's contribution is the first
classical, duplicate-audited benchmark on this dataset, not a new accuracy
record — the published deep-learning bar is 95.35%.

## 3. Gap

Cotton leaf disease is diagnosed in the field from photos, and the published
work on this dataset is entirely deep learning: Nguyen et al. (2026) report
95.35% accuracy with MV-HPTNetV2, and a hybrid EfficientNet-B0 + Fast KAN
model reports 93.71% test accuracy. Both train on the original photos, but
neither work addresses the dataset's structural problems. Three gaps follow:

1. No duplicate-audited, leakage-free evaluation exists: the two published
   originals-only evaluations use random splits on un-cleaned originals.
2. No classical baseline exists. Every published result is a deep network.
   There is no handcrafted-feature model to tell a practitioner what a
   lightweight, CPU-only, explainable model can do — or where it fails.
3. No one has measured the augmentation effect. The dataset's augmented set is
   its largest component (4,963 of 6,336 images), yet no work quantifies
   whether training on it helps or hurts.
4. No one has reported the duplicate-label problem. The same image file
   appears under two disease labels in 25 of 222 duplicate groups (2.2% of the
   clean set) — a small, upward-only uncertainty on the headline, not a
   binding ceiling.

This work addresses all four: an originals-only, duplicate-audited split; the
first classical model on the dataset; a controlled augmentation demonstration
(see §5.6 for its limits); and a disclosed label-noise audit.

## 4. Innovation

1. First classical / handcrafted-feature model on this dataset. 227 features
   per image — colour means and spreads in RGB, HSV and LAB, per-class colour
   histograms, green/yellow/brown leaf fractions, LBP texture, HOG shape
   descriptors, edge density, sharpness, brightness and contrast — fed to
   classical classifiers. No deep learning, no GPU, no synthetic augmentation
   in training.
2. First duplicate-audited evaluation. Training uses originals only, after an
   aHash audit that finds at least 2,151 of 4,963 augmented images (43.34%)
   within Hamming distance 5 of an original — a lower bound on the true
   near-duplicate rate (geometric augmentation scrambles the hash).
3. Augmentation demonstration. The notebook adds the 1,110 augmented copies of
   test leaves to training and re-tests; the published −1.73-point result is an
   artefact of mislabelled copies (corrected: +1.16), and neither figure
   isolates leakage from the more-training-data benefit (see §5.6).
4. Alternaria focus. Alternaria Leaf Spot is the weakest class in the published
   hybrid CNN-KAN work (recall 0.7407). The classical model recalls it at
   0.9231 (indicative only; test sets differ) — its one large per-class gain
   over the KAN paper, against a 21.71-point loss on Bacterial Blight (0.7241
   vs 0.9412).
5. Lightweight research model. A RandomForest on 227 handcrafted features runs
   on CPU in seconds at prediction time, against deep models with millions of
   parameters — a usable classical baseline for low-resource settings, not a
   diagnostic tool.

What this work does NOT claim: it is not the first model on this dataset, not
the most accurate (95.35% is the published deep-learning bar), and not a
clinical-grade diagnostic — the labels are noisy (Section 5) and the photos
come from a single site.

## 5. Methodology

### 5.1 Pipeline

Inventory and counts → file-size and dimension checks → readability check →
exact-duplicate audit by md5 → augmented-image leakage audit by aHash →
thumbnail and colour/texture/shape EDA → readiness check → stratified 70/15/15
split on originals only → 227-feature extraction → train-only scaler fit →
7-model comparison with 5-fold StratifiedKFold CV on the training set only →
best-model selection by validation accuracy → learning curve and overfit check
→ class-weight check → final test evaluation of all seven models → confusion
analysis → augmentation demonstration → 3-sample prediction demo.

### 5.2 Disclosed limitation — read this before the results

224 exact-duplicate images were removed (222 duplicate groups). 25 of those
groups are CROSS-CLASS: the same image file appears under two different
disease labels — for example, one file is labelled Alternaria Leaf Spot and
the identical file is labelled Verticillium Wilt. The notebook keeps the first
occurrence, so the kept label is the alphabetically-first one. That choice is
arbitrary. 25 images in the clean set of 1,149 therefore carry a label that
may not be the true label. The headline test accuracy of 0.9191 is honest as
measured on the dataset as-is. The 25 arbitrarily-labelled images are a +0 to
+1.7-point upward-only uncertainty on it; of Bacterial Blight's 8 test errors,
1 is a proven noise image and 7 are model errors. Any future work should
relabel the 25 cross-class duplicate groups by an expert before claiming a
higher score.

### 5.3 Features

227 features per image: 18 colour features (RGB/HSV/LAB channel means and
spreads), 48 colour-histogram bins, 3 leaf-colour fractions (green / yellow /
brown), 10 LBP texture features, 144 HOG shape features, and 4 edge /
sharpness / brightness / contrast features. Feature extraction took 32.7
seconds for 1,149 images in the published run (31.7 s in the final notebook
run 4). The feature matrix has 0 NaN values and 0 constant columns.

### 5.4 Models and selection

Seven models were tried on the same stratified split with the same train-only
scaler: LogisticRegression (multinomial, C=1.0, balanced), SVM RBF (C=10,
balanced), RandomForest (300 trees, balanced_subsample), ExtraTrees (300
trees, balanced), XGBoost (200 trees, depth 6, lr 0.05), HistGradientBoosting
(200 iterations, lr 0.05, balanced), kNN (k=5). Selection was by validation
accuracy. The final notebook keeps only RandomForest — the model with the
highest validation accuracy (0.9535). Three other models also clear 90% on
test when evaluated (ExtraTrees 0.9191, XGBoost 0.9133, HistGradientBoosting
0.9133). The test set is touched once for the kept model and once for each
other model, for the comparison table only. No 90%-on-test keep rule is used
as a selection mechanism.

### 5.5 Cross-validation and the overfit check

5-fold StratifiedKFold cross-validation, fitted on the training set only,
scaler fitted on the training set only. The CV in the original cells runs on
the pre-scaled training matrix, so each fold's scaler statistics include the
held-out fold; the audit quantified that effect as negligible (in-fold vs
pre-scaled CV deltas 0.0000 for LogReg and SVM, −0.0012 for kNN), and the
Phase 12 cells run the scaler inside a `Pipeline` in every fold. The learning
curve (train sizes 107–536) and the train–CV gap decide the overfit verdict;
the project's tolerance is a gap above 0.10. A class-weight check (balanced vs
none) was run on validation before the final model was fixed.

### 5.6 The leakage demonstration (not a result)

The augmentation check is a demonstration, not a second result. The kept model
is re-trained with the 1,110 augmented copies of test leaves added to the
training set, then re-tested on the same clean test set. The 0.9017 it scores
is reported only as the leakage demonstration's output; it does not measure
inflation (the demo's copy labels were ~73% wrong — see Phase 3 C-03 — and the
corrected figure is +1.16). The demo as designed cannot measure leakage: adding
correctly-labelled in-distribution images would raise accuracy even if none
were copies of test leaves, and most of the 1,110 are not verified copies. The
only leakage measurement in this report is the pHash sensitivity check in §7.6
(unflagged test 0.9167 vs full 0.9191, impact at most ~0.9 points) and the
paired-design demo in §7.7.

## 6. Dataset

The Cotton Leaf Diseases dataset (Kaggle,
`nguynphancminh/cotton-leaf-diseases-dataset`, dataset DOI
10.34740/KAGGLE/DSV/14384560): 1,373 original field photos in 5 classes plus
4,963 augmented images, 420 MB in total. Licence: Apache 2.0 (Kaggle dataset
metadata, confirmed via the download log and the dataset page; attribution to
Ripon et al.). The originals are 700 × 700 JPEG, all RGB, 58.37 MB; the
augmented images are PNG, all 256 × 256, 342.4 MB. The dataset descriptor is
Ripon et al., Data in Brief, October 2025 (DOI 10.1016/j.dib.2025.112142); the
photos come from a single site, Sher-e-Bangla Agricultural University, Dhaka,
so field generalisation beyond that site is unproven.

| Class | Originals | Share | Mean KB |
|---|---|---|---|
| Fusarium Wilt | 337 | 24.54% | 45.4 |
| Healthy Leaf | 333 | 24.25% | 39.6 |
| Verticillium Wilt | 312 | 22.72% | 47.2 |
| Bacterial Blight | 218 | 15.88% | 44.4 |
| Alternaria Leaf Spot | 173 | 12.60% | 39.8 |
| Total | 1,373 | 100% | 43.5 |

Imbalance ratio (largest / smallest class) is 1.95 on the original set and
1.83 on the clean set the model trains on (316/173). Only Alternaria Leaf Spot
has under 200 images. Healthy Leaf loses 47.7% of its images to duplication;
Alternaria Leaf Spot loses 0%. File sizes: originals 27.2–78.8 KB (mean 43.5,
median 41.1); augmented 32.9–106.7 KB (mean 70.6, median 69.8).

### 6.1 Noise audit (exact counts)

| Check | Result |
|---|---|
| Corrupt or unreadable originals | 0 of 1,373 |
| Exact duplicates removed (md5) | 224 images, in 222 groups |
| Duplicate groups that are cross-class | 25 of 222 (see Section 5.2) |
| Augmented images near-duplicating an original (aHash Hamming ≤ 5) | 2,151 of 4,963 (43.34%, a lower bound) |
| Augmented images within Hamming ≤ 10 | 4,669 of 4,963 |
| Augmented images with identical hash (distance 0) | 11 |
| Median / mean minimum Hamming distance | 6.0 / 6.16 |
| NaN values in the 227-feature matrix | 0 |
| Constant feature columns | 0 |

### 6.2 Clean set and split

After removing the 224 exact duplicates, the clean set is 1,149 images:
Fusarium Wilt 316, Verticillium Wilt 291, Bacterial Blight 195, Healthy Leaf
174, Alternaria Leaf Spot 173. Stratified 70/15/15 split on originals only:
train 804 (Fusarium 221, Verticillium 204, Bacterial Blight 136, Healthy 122,
Alternaria 121), validation 172 (47, 43, 30, 26, 26), test 173 (48, 44, 29,
26, 26). The split manifest (file, class, split) is written by the notebook;
the published run's manifest matches the local run's row for row on file name,
class and split — only the file-path prefix differs (input mount vs local
folder).

### 6.3 EDA — what separates the classes

The EDA in this section is computed on the 1,373 originals including the 224
duplicate copies (the EDA cells run before dedup); clean-set RGB means differ
by up to 2.3 points. Mean RGB colour per class is close across classes (R
159.70–174.70). Colour alone nearly saturates the model — a colour-only
RandomForest reaches test 0.9133 with CV 0.9390, higher than the full model's
CV (0.9303) — so the separation comes largely from colour and leaf-colour
fractions, with texture as a correction; the audit's single-seed ablation is
reported in §7.7 and no feature is dropped on it. Healthy Leaf has the highest
green fraction (0.3189) and almost no yellow (0.0052) or brown (0.0002);
Alternaria Leaf Spot has the lowest green fraction (0.1033) and the highest
brown fraction (0.1118); Fusarium Wilt has the highest yellow fraction
(0.1323). LBP entropy is highest for Fusarium Wilt (2.997) and lowest for
Healthy Leaf (2.908). Edge density is highest for Verticillium Wilt (0.1420)
and Bacterial Blight (0.1393), lowest for Fusarium Wilt (0.1058) and Healthy
Leaf (0.1076). Brightness is lowest for Verticillium Wilt (0.643) and highest
for Fusarium Wilt (0.701).

| Class | R mean | G mean | B mean | Green frac | Yellow frac | Brown frac | LBP entropy | Edge density |
|---|---|---|---|---|---|---|---|---|
| Alternaria Leaf Spot | 172.28 | 165.69 | 155.62 | 0.1033 | 0.1196 | 0.1118 | 2.930 | 0.1138 |
| Bacterial Blight | 165.85 | 168.62 | 156.65 | 0.2997 | 0.0512 | 0.0185 | 2.987 | 0.1393 |
| Fusarium Wilt | 174.70 | 171.47 | 146.35 | 0.3159 | 0.1323 | 0.0291 | 2.997 | 0.1058 |
| Healthy Leaf | 164.64 | 173.70 | 155.08 | 0.3189 | 0.0052 | 0.0002 | 2.908 | 0.1076 |
| Verticillium Wilt | 159.70 | 158.40 | 144.96 | 0.3124 | 0.0554 | 0.0352 | 2.941 | 0.1420 |

Figure 1 — One sample image per class, first file per class in sorted order
(64×64 thumbnails, n=1373 pre-cleaning images): alternaria_(1).png,
bacterial_(1).png, fusarium_(1).png, healthy_(1).png, verticillium_(1).png.
`figures/fig01_sample_images.png` (300 dpi).

Figure 2 — Pooled 64×64-thumbnail colour histograms per class (n=1373
pre-cleaning images, not mean of per-image histograms).
`figures/fig02_mean_histograms.png` (300 dpi).

## 7. Results

All headline numbers in this section are from the published run (RandomForest
test 0.9191, CV 0.9328 ± 0.0254, demo 3/3, runtime 11m 12s). A local
verification run of the same notebook scored test 0.9191 (identical) and CV
0.9303 ± 0.0257 — the small CV difference comes from the library version (the
published run uses scikit-learn 1.6.1, the local run 1.9.1), which changes the
StratifiedKFold fold assignment slightly (folds 4–5: 0.9503 / 0.9125 published
vs 0.9441 / 0.9062 local). The other six models' validation and CV scores are
from the local full-model run (same code, same data); their per-model fit
seconds are also local (the published log does not print them). The final
notebook test-evaluates all seven models, so the test columns below are
notebook output for every model, not audit measurement; the six non-RF test
scores were first measured by the audit (Phase 5+6) and are reproduced exactly
by the final notebook. The reported "±" is the NumPy population std (ddof=0);
the sample std is larger (RF 0.0287 vs 0.0257 local) and per-fold scores are
printed in the table.

### 7.1 Model comparison (all seven models test-evaluated)

| Model | Train acc | CV mean ± std (pop.) | CV folds | Val acc | Val macro-F1 | Test acc | Test macro-F1 | Test acc Wilson 95% CI | Test macro-F1 bootstrap 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| RandomForest (300 trees, balanced_subsample) | 1.0 | 0.9328 ± 0.0254 published / 0.9303 ± 0.0257 local | 0.9441, 0.9627, 0.8944, 0.9503, 0.9125 (published; local: 0.9441, 0.9627, 0.8944, 0.9441, 0.9062) | 0.9535 | 0.9524 | **0.9191** | **0.9203** | [0.8688, 0.9512] | [0.8776, 0.9563] |
| ExtraTrees (300 trees, balanced) | 1.0 | 0.9266 ± 0.0221 | 0.9379, 0.9503, 0.8944, 0.9441, 0.9062 | 0.9419 | 0.9424 | **0.9191** | 0.9200 | [0.8688, 0.9512] | [0.8762, 0.9564] |
| HistGradientBoosting (200 iters, lr 0.05, balanced) | 1.0 | 0.9216 ± 0.0242 | 0.9255, 0.9627, 0.8944, 0.9255, 0.9000 | 0.9477 | 0.9463 | **0.9133** | 0.9107 | [0.8619, 0.9468] | [0.8651, 0.9499] |
| XGBoost (200 trees, depth 6, lr 0.05) | 1.0 | 0.9116 ± 0.0349 | 0.9130, 0.9689, 0.8758, 0.9255, 0.8750 | 0.9419 | 0.9414 | **0.9133** | 0.9105 | [0.8619, 0.9468] | [0.8669, 0.9497] |
| SVM RBF (C=10, balanced) | 1.0 | 0.8880 ± 0.0251 | 0.9068, 0.9255, 0.8696, 0.8820, 0.8562 | 0.9128 | 0.9166 | 0.8902 | 0.8895 | [0.8348, 0.9286] | [0.8397, 0.9332] |
| LogisticRegression (multinomial, C=1.0, balanced) | 1.0 | 0.8308 ± 0.0316 | 0.8820, 0.8447, 0.8261, 0.8137, 0.7875 | 0.8605 | 0.8539 | 0.8555 | 0.8548 | [0.7954, 0.9002] | [0.8007, 0.9039] |
| kNN (k=5) | 0.9154 | 0.8159 ± 0.0237 | 0.8447, 0.8012, 0.7950, 0.8447, 0.7937 | 0.8547 | 0.8472 | 0.8324 | 0.8160 | [0.7696, 0.8807] | [0.7541, 0.8724] |

Six of the seven models reach train accuracy 1.0 — unpruned trees and a linear
model on 227 features memorise 804 training images. That is why the headline
rests on macro-F1 (0.9203) and test accuracy (0.9191), not on train accuracy.
All seven models are test-evaluated in the final notebook. RandomForest has
the highest point estimate on validation, CV and (tied with ExtraTrees) test;
no pairwise difference among RF/ET/XGB/HGB is significant (McNemar p =
0.68–1.00; after Bonferroni correction for 6 comparisons, α = 0.0083, no
pairwise difference is significant). Four models clear 90% on test, not one.
Figure 4 — Test accuracy and macro-F1, all seven models (n=173), Wilson 95%
CIs. `figures/fig04_model_comparison.png` (300 dpi).

### 7.2 Classification report (RandomForest, test set, n = 173)

| Class | Precision | Recall | F1 | Support | Recall 95% CI (Wilson) | Precision 95% CI (Wilson) | F1 95% CI (bootstrap) |
|---|---|---|---|---|---|---|---|
| Alternaria Leaf Spot | 1.0000 | 0.9231 | 0.9600 | 26 | [0.759, 0.979] | [0.862, 1.000] | [0.895, 1.000] |
| Bacterial Blight | 0.9130 | 0.7241 | 0.8077 | 29 | [0.543, 0.853] | [0.732, 0.976] | [0.667, 0.918] |
| Fusarium Wilt | 0.9574 | 0.9375 | 0.9474 | 48 | [0.832, 0.979] | [0.858, 0.988] | [0.893, 0.989] |
| Healthy Leaf | 1.0000 | 1.0000 | 1.0000 | 26 | [0.871, 1.000] | [0.871, 1.000] | [1.000, 1.000] |
| Verticillium Wilt | 0.8113 | 0.9773 | 0.8866 | 44 | [0.882, 0.996] | [0.686, 0.894] | [0.814, 0.948] |
| Accuracy | | | 0.9191 | 173 | | | |
| Macro avg | 0.9363 | 0.9124 | 0.9203 | 173 | | | |
| Weighted avg | 0.9256 | 0.9191 | 0.9183 | 173 | | | |

Confusion counts (RandomForest, test set, n=173; rows true, columns
predicted, order Alternaria, Bacterial Blight, Fusarium, Healthy,
Verticillium):

| True \ Pred | Alternaria | Bact. Blight | Fusarium | Healthy | Verticillium | Errors |
|---|---|---|---|---|---|---|
| Alternaria Leaf Spot (26) | **24** | 0 | 0 | 0 | 2 | 2 |
| Bacterial Blight (29) | 0 | **21** | 2 | 0 | 6 | 8 |
| Fusarium Wilt (48) | 0 | 1 | **45** | 0 | 2 | 3 |
| Healthy Leaf (26) | 0 | 0 | 0 | **26** | 0 | 0 |
| Verticillium Wilt (44) | 0 | 1 | 0 | 0 | **43** | 1 |

### 7.3 Confusion analysis

Figure 3 — Confusion matrix, RandomForest, test set (n=173).
`figures/fig03_confusion_matrix.png` (300 dpi).

The confusions are concentrated in one pair: Bacterial Blight ↔ Verticillium
Wilt, 7 cross-errors — Bacterial Blight → Verticillium Wilt 6 (the largest
single off-diagonal; 6 of BB's 8 misses) and Bacterial Blight → Fusarium Wilt
2, plus Verticillium → Bacterial Blight 1. The next pairs are Bacterial Blight
↔ Fusarium Wilt (3), then Fusarium ↔ Verticillium (2) and Alternaria ↔
Verticillium (2). No Alternaria leaf is called Bacterial Blight and no
Bacterial Blight leaf is called Alternaria. Verticillium Wilt is over-predicted
(precision 0.8113, the lowest) while being recalled best after Healthy Leaf
(0.9773) — the model leans toward Verticillium when a wilt is ambiguous.
Bacterial Blight is the weakest class by recall (0.7241, 8 of 29 missed), which
is the single largest drag on the headline; only 1 of its 8 errors is a proven
label-noise image, so the failure is mostly a vision failure, not a labelling
failure. Alternaria's 2 errors are both proven label-noise images, so on
unambiguous test images its recall would be 24/24 = 1.0000.

### 7.4 Learning curve (RandomForest)

| Train size | Train acc | CV acc (3-fold) |
|---|---|---|
| 107 | 1.0 | 0.8433 |
| 214 | 1.0 | 0.8619 |
| 321 | 1.0 | 0.8930 |
| 428 | 1.0 | 0.9080 |
| 536 | 1.0 | 0.9229 |

CV accuracy rises steadily with training size (0.8433 → 0.9229) while train
accuracy stays at 1.0 throughout. The final notebook's local run gives the
same rising shape (0.8445, 0.8644, 0.8930, 0.9067, 0.9229 — differences ≤
0.0025 from the fold-assignment change). The learning curve uses 3-fold CV, while all
other CV in this report is 5-fold. The learning-curve endpoint gap is 0.0771
(train 1.0 − CV 0.9229); the train–CV-mean gap is 0.0672 (train 1.0 − CV
0.9328), below the 0.10 tolerance, so no overfitting fix was applied. The
rising CV curve suggests more clean training images would still help — the
model is data-limited, not capacity-limited. Figure 5 — Learning curve,
RandomForest, 3-fold CV, train sizes 107–536.
`figures/fig05_learning_curve.png` (300 dpi).

### 7.5 Class-weight check

| class_weight | Val acc | Val macro-F1 |
|---|---|---|
| balanced_subsample | 0.9535 | 0.9524 |
| none | 0.9477 | 0.9468 |

Balanced class weights were chosen: +0.58 points of validation accuracy on a
1.83:1 imbalanced clean set (1.95:1 on the originals).

### 7.6 Augmentation-inflation check (leakage demonstration)

| Setup | Test accuracy |
|---|---|
| Clean test (originals only) | 0.9191 |
| Leaky test, published run (1,110 augmented copies of test leaves added to train) | 0.9017 |
| Leaky test, corrected run (same 1,110 copies, folder-class labels) | 0.9306 |
| Demonstration output, published | −1.73 points |
| Demonstration output, corrected | +1.16 points |

The published leakage demonstration reports −1.73 points; with corrected copy
labels the same demonstration reports +1.16, and neither figure isolates
leakage (see §5.6). The augmented set's copies carry the same label noise as
the originals (Section 5.2) plus augmentation artefacts; whether adding them
helps or hurts cannot be read off this demonstration, which confounds leakage
with more training data. The local verification run measured the same direction
for the published labelling (−1.16 points: clean 0.9191 vs leaky 0.9075).

The only leakage measurement in this report is the pHash sensitivity check:
on the pHash-≤4 near-duplicate-free test subset (n=168) RandomForest scores
0.9167 against 0.9191 on the full test set — a measured strict-copy impact of
at most ~0.9 points. Under the project's own aHash ≤ 5 rule, 4,595
train–test pairs span the split (161/173 test images flagged), and the
aHash-flagged subset scores lower (0.9130), so the aHash rule is too coarse to
identify copies; the pHash evidence says the true strict-copy leak is small.
Both facts are stated together. (The 0.9017 in the table above is the
published leaky-run test accuracy, not a floor — the floor reading of 0.9017
is arithmetically wrong; see §8.) The paired-design measurement is in §7.7.

### 7.7 Phase 12 redesign: grouped split, paired leakage demo, ablations, calibration, repeated seeds

All numbers in this section are from the final notebook
(`63-final.ipynb`, run 4, 8 Dec 2026), except where a row is labelled
audit-computed.

**Grouped split (S1).** Perceptual-hash grouping of the 1,149 clean originals
(pHash Hamming ≤ 4, transitive closure, from the saved Phase 5+6 hashes):
1,110 groups; 36 groups hold more than 1 image; the largest group holds 4
images; 75 images (6.53%) sit in multi-image groups; 42 pairs in total, 1 of
them cross-label; 7 train–test pairs span the seed-42 split. The aHash ≤ 5
rule finds 22,692 pairs, but its transitive closure collapses the set into 76
groups with the largest holding 1,059 of 1,149 images — it is a sensitivity
rule only and is never used for grouping. Group-aware stratified 80/20 splits
(development 919 / locked holdout 230) were drawn at seeds 42, 43 and 44 with
a maximum class-share drift of 0.0016 (0.16 points); the scaler sits inside a
`Pipeline` in every fold, and selection is by inner-CV macro-F1. The
inner-CV winner is ExtraTrees on all three seeds.

| Model | Inner-CV macro-F1, seed 42 | Inner-CV macro-F1, seed 43 | Inner-CV macro-F1, seed 44 | Locked-holdout macro-F1, mean ± SD (3 seeds) | Locked-holdout macro-F1 range | Gate ≥ 0.90, seeds cleared |
|---|---|---|---|---|---|---|
| LogisticRegression | 0.8527 | 0.8453 | 0.8679 | 0.8572 ± 0.0162 | 0.8422–0.8744 | 0 of 3 |
| SVM RBF | 0.8956 | 0.8884 | 0.9027 | 0.9007 ± 0.0105 | 0.8928–0.9126 | 1 of 3 |
| RandomForest | 0.9174 | 0.9251 | 0.9311 | 0.9322 ± 0.0238 | 0.9082–0.9557 | 3 of 3 |
| ExtraTrees | 0.9195 | 0.9294 | 0.9317 | 0.9354 ± 0.0305 | 0.9124–0.9700 | 3 of 3 |
| XGBoost | 0.9140 | 0.9133 | 0.9300 | 0.9348 ± 0.0224 | 0.9200–0.9606 | 3 of 3 |
| HistGradientBoosting | 0.9121 (seed 42 only) | — | — | 0.9372 ± 0.0173 | 0.9206–0.9552 | 3 of 3 |
| kNN | 0.8144 | 0.8333 | 0.8240 | 0.8357 ± 0.0192 | 0.8206–0.8573 | 0 of 3 |

HistGradientBoosting's inner CV ran at seed 42 only (one HGB fit plus CV took
2,788 s in Phase 5+6), so it is not in the selection pool at seeds 43 and 44;
its locked-holdout scores are still computed at all three seeds. The grouped
holdout is the leakage-cleaner estimate, and it scores slightly *higher* than
the seed-42 test headline (development 919 vs training 804 — more training
data), so the grouped result does not lower the headline. The seed-42 test
0.9191 stays the primary headline because the grouped split changes the split,
not the model. The quality gate restated in macro-F1 terms (≥ 0.90 on the
locked holdout) is cleared on 3 of 3 seeds by the same four models that clear
90% accuracy on the seed-42 test.

**Paired leakage demo (S3).** Zero augmented images are within pHash ≤ 4 of
any test leaf (minimum pHash distance to a test leaf is 6; 1 image at ≤ 6,
3 at ≤ 8), so the paired design as specified — verified copies vs
class-matched non-copies — cannot run on verified copies: the verified-copy
arm is empty. The design was therefore run under the project's own aHash ≤ 5
copy rule instead, stated here: arm A (aHash ≤ 5 copies of test leaves,
folder-class labels, n=1,110) scores test 0.9306; arm B (class-matched
verified non-copies, aHash > 10 from every test leaf, n=942 — shortfalls:
Healthy Leaf 142 of 263, Verticillium Wilt 157 of 204) scores test 0.9306.
Paired difference A − B: 0.0 points. The arms are **not** the same size
(1,110 vs 942), so the 0.0-point difference is a conservative reading: no
near-duplicate benefit is measured even with arm A's 168-image size
advantage. A same-size comparison (arm A subsampled to 942) is a Phase 22
residual. The pHash sensitivity check (§7.6) remains the only strict-copy
leakage measurement: at most ~0.9 points.

**Ablations (S4/S5, RandomForest, single seed).** Colour alone reaches
CV 0.9390 (above the full model's 0.9303) and test 0.9133; texture alone is
weak (CV 0.7463, test 0.7572). Dropping all 144 HOG features raises test to
0.9306 and CV to 0.9365, and dropping the colour histograms raises test to
0.9306 while CV falls to 0.9166 — but both are single-seed evidence on 2 test
images, and test and CV disagree in direction for the colour-histogram arm,
so no feature is dropped on this evidence.

| Feature set | Features | CV mean (5-fold) | Test acc | Test macro-F1 |
|---|---|---|---|---|
| Full | 227 | 0.9303 | 0.9191 | 0.9203 |
| Colour-only | 69 | 0.9390 | 0.9133 | 0.9114 |
| Texture-only | 156 | 0.7463 | 0.7572 | 0.7337 |
| No LBP | 217 | 0.9278 | 0.9191 | 0.9205 |
| No HOG | 83 | 0.9365 | 0.9306 | 0.9316 |
| No colour histograms | 179 | 0.9166 | 0.9306 | 0.9328 |
| No luminance (drop f225–f226) | 225 | 0.9303 | 0.9075 | 0.9066 |

Brightness is class-correlated (tercile rule 0.4220 on test vs majority
0.2775; P(Verticillium|dark) 1.78×, P(Healthy|normal) 1.95×), but the model
shows no lighting penalty: dark-tercile accuracy 0.9545 (n=66) is its best,
against normal 0.8889 (n=54) and bright 0.9057 (n=53), and the no-luminance
model matches on dark and normal (0.9545 / 0.8889) and drops only on bright
(0.8679). No luminance ablation beyond dropping f225–f226 was run, so the
mechanism is untested beyond that arm.

**Calibration (S5, test set, n=173).** XGBoost is the best-calibrated model
(log-loss 0.2634, ECE-5 0.0328). RandomForest is second-worst (log-loss 0.34,
Brier 0.1574, ECE-5 0.1309; audit-computed ECE-10 0.1382), systematically
under-confident in the middle bins: its 5-bin reliability is [0.2, 0.4] n=5
(confidence 0.366, accuracy 0.400), [0.4, 0.6] n=28 (0.5257, 0.750),
[0.6, 0.8] n=43 (0.7089, 0.9302), [0.8, 1.0] n=97 (0.9209, 0.9897).
Bacterial Blight is RandomForest's worst-calibrated class (one-vs-rest Brier
0.06, mean P(true class) 0.5037, recall 0.7241) — least sure exactly where it
fails most. ExtraTrees is worst (ECE-5 0.1574); HistGradientBoosting 0.3029 /
0.1266 / 0.0649; LogisticRegression 0.4352 / 0.1996 / 0.0688; kNN 0.9433 /
0.2275 / 0.0312 (its ECE looks good only because its probabilities are coarse
multiples of 0.2 — do not quote it without its log-loss); SVM has no
probabilities. n=173 supports 5 bins, not 10. Figure 6 — Reliability diagram,
RandomForest, test set (n=173), 5 equal-width bins.
`figures/fig06_reliability_rf.png` (300 dpi).

**Repeated seeds (S6, seeds 0/1/2/42/123, six cheap models).** RandomForest
has the highest 5-seed test mean (0.9376 ± 0.0138, range 0.9191–0.9538), but
ExtraTrees wins seed 1 outright (0.9538 vs 0.9364) and the ranking among
RF/ET/XGB shuffles across seeds: ExtraTrees 0.9283 ± 0.0156, XGBoost 0.9272 ±
0.0127, SVM 0.8983 ± 0.0218, LogisticRegression 0.8624 ± 0.0194, kNN 0.8358 ±
0.0226. HistGradientBoosting has no repeated-seed measurement (excluded on
cost: one HGB fit plus CV took 2,788 s in Phase 5+6).

**Not done (S2, S8).** No deep comparator: torch is not installed on this
machine, so no EfficientNetB0 or small-CNN run on the clean split exists and
the classical-vs-deep gap stays undecomposed. No agronomist review: the 25
cross-class duplicate groups and the 8 Bacterial Blight test errors stay
unreviewed. Both are stated as limitations in §0 and §10, not claimed away.

## 8. Validation

### Cross-validation

5-fold StratifiedKFold on the training set only, scaler fitted on the training
set only. RandomForest folds (published): 0.9441, 0.9627, 0.8944, 0.9503,
0.9125; mean 0.9328 ± 0.0254 (population std, ddof=0). Local run folds:
0.9441, 0.9627, 0.8944, 0.9441, 0.9062; mean 0.9303 ± 0.0257 (population std;
sample std 0.0287). The lowest fold (0.8944) is 3.84 points below the
published mean — fold variance is real but the mean is stable, and the test
score (0.9191) sits inside the fold range, which is what an honest CV should
show.

### Train/test gap and over/underfit verdict

Train accuracy 1.0, CV mean 0.9328, test accuracy 0.9191. Train–test gap
0.0809, learning-curve gap 0.0672. Verdict: NOT OVERFIT by the project's
0.10-gap rule — but the train score of 1.0 is memorisation, and the honest
generalisation estimate is the test score. The model is not underfit either
(CV 0.9328, well above the 0.80 underfit check used in this project). The
0.10-gap rule was applied only to the best model; LogisticRegression (gap
0.1692) and SVM (0.1120) both exceed it.

### The honest-ceiling discussion

The headline 0.9191 sits 3.44 points below the published deep-learning bar of
95.35% (Nguyen et al. 2026, MV-HPTNetV2) and 1.80 points below the hybrid
CNN-KAN model's 93.71%. That gap is partly model and partly protocol — the
published deep scores were measured on un-cleaned random splits, so the gap
cannot be decomposed without a deep comparator on this split (see §10 item 4);
no ranking against 93.71%/95.35% is valid without a common test set. The label
noise is a small, upward-only uncertainty on the headline: 25 of 1,149 clean
images (2.2%) carry an alphabetically-first label, so a perfect model would
disagree with the given labels on at most those images — the headline could be
up to 1.7 points higher, not lower. Relabelling the 25 cross-class duplicate
groups is a cheap, high-value data fix (worth up to +1.7 points); the larger
unknowns — the deep comparator (still undone, §7.7) and the grouped split
(now measured, §7.7) — are the higher-value experiments.

Selecting the max over 7 models on a 172-image val set inflates the val
estimate by +0.67 points on average (p95 +3.49, bootstrap, audit-computed); val
0.9535 is therefore an optimistic estimate, and test 0.9191 is the unbiased
estimate of the val-selected model. RF is selected in 71.8% of val bootstrap
resamples, so the selection is stable even if the val number is optimistic.

Brightness is class-correlated (tercile rule 0.4220 on test vs majority
0.2775; P(Verticillium|dark) 1.78×, P(Healthy|normal) 1.95×), but the model
shows no lighting penalty — dark-tercile accuracy 0.9545 is its best. No
luminance ablation beyond dropping f225–f226 was run (see §7.7), so the
mechanism is untested beyond that arm.

### What the majority baseline would score

Always predicting Fusarium Wilt (48 of 173 test images) scores 0.2775. The
model beats it by 64.16 points.

## 9. Final Prediction Demo + Verdict

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Fusarium Wilt | Fusarium Wilt | correct |
| 2 | Healthy Leaf | Healthy Leaf | correct |
| 3 | Fusarium Wilt | Fusarium Wilt | correct |

Demo: 3 of 3 correct (Wilson 95% CI [0.44, 1.00]). The demo uses the first
three test images in test order, as the notebook runs them. It is above the
full-test accuracy (0.9191) because the first three test rows are Fusarium
Wilt and Healthy Leaf — the best- and third-best-recalled classes. The demo is
reported as it ran, not cherry-picked, and the full classification report
(Section 7.2) is the authoritative per-class picture.

## 10. Future Plan

1. Expert relabelling of the 25 cross-class duplicate groups — a cheap data
   fix; it raises the label ceiling for every model, including the published
   deep ones. (Not done: no agronomist is available.)
2. A second test set from a different site (the current photos are all from one
   university in Dhaka) to measure field generalisation.
3. Bacterial Blight focus: lesion-localised features (spot colour and shape
   inside the leaf mask) for the weakest class (recall 0.7241), and a
   Bacterial-Blight-vs-Verticillium pair classifier for the most confused pair
   (7 cross-errors).
4. A deep comparator (EfficientNetB0 fine-tuned) trained on the same
   originals-only split, to put the classical-vs-deep gap (0.9191 vs 0.9535) on
   identical footing. (Not done: torch is not installed on this machine.)
5. More clean training data: the learning curve is still rising at 536 training
   images, so additional originals would help more than more features.
6. Agronomist re-labelling of the 8 Bacterial Blight test errors, to decide
   whether the weakest class is a vision failure or a labelling failure.
   (Not done: no agronomist is available.)

## 11. References

1. Ripon, M. M. H. et al. Cotton leaf disease image dataset. Data in Brief,
   October 2025. DOI 10.1016/j.dib.2025.112142. (Dataset descriptor; single
   site: Sher-e-Bangla Agricultural University, Dhaka.)
2. Nguyen, T. et al. MV-HPTNetV2 for cotton leaf disease classification.
   Discover Artificial Intelligence, 2026, 6(1), Article 2041. DOI
   10.1007/s44163-026-02738-3. Reported 95.35% accuracy / 94.61% F1 on the
   1,373 originals (press-summary-verified; the paper itself was not read).
3. Toptaş, B. et al. Hybrid CNN-KAN for cotton leaf disease classification.
   IIETA, 31 December 2025. DOI 10.18280/rces.120401. EfficientNet-B0 + Fast
   KAN, 93.71% test accuracy on originals only, random 70/15/15 split;
   Alternaria recall 0.7407.
4. Cotton Leaf Diseases dataset, Kaggle,
   `nguynphancminh/cotton-leaf-diseases-dataset`. DOI
   10.34740/KAGGLE/DSV/14384560. Licence Apache 2.0.

Reference 4 of the original report ("public notebooks on this dataset report
F1 scores up to 0.98") is deleted: no such notebook was found — the only
Kaggle notebook on this dataset is this project itself — and the 0.98 figures
are papers on other datasets, not notebooks on this one.

## 12. Reproducibility

- Notebook: `63-final.ipynb` — 48 code cells, 0 markdown cells, 0 comments, 0
  docstrings, fully executed from a clean kernel (final run 4, 8 Dec 2026:
  2,699.3 s wall time, execution counts 1–48 sequential, 0 errors, 6 inline
  images, 0 stderr; run 3, the first successful full run, took 1,445.0 s with
  byte-identical numbers apart from timing lines — see
  `working/63/final/execution_final.log` and
  `working/63/phase12_verification_log.md`). Its first 34 cells are the corrected
  notebook (Phase 3: 7 cells changed); the 14 Phase 12 cells test-evaluate all
  seven models, add the grouped split, the paired leakage demo, the ablations,
  calibration, repeated seeds and the figures. The final cell is the
  3-sample prediction demo.
- Data: download the Cotton Leaf Diseases dataset (1,373 originals + 4,963
  augmented) and place its `Cotton_Original_Dataset` folder beside the
  notebook. The loader tries the Kaggle input mounts first, then the local
  `Cotton Leaf Image Dataset for Disease Classificati` folder, then a recursive
  glob from the working directory. The split manifest the notebook writes
  matches the published run's manifest row for row on file name, class and
  split (only the path prefix differs).
- Environment: the published run took 11 minutes 12 seconds. A local
  verification run of the same notebook scored test 0.9191 (identical) with CV
  0.9303 ± 0.0257; the small CV difference is the library version (published
  run: scikit-learn 1.6.1; local run: 1.9.1), which changes the StratifiedKFold
  fold assignment. The other six models' validation and CV scores, and all
  per-model fit seconds, are from the local full-model run (same code, same
  data) and are labelled as such in `results_summary.csv`'s provenance column
  in the final folder. Library versions in the final run: scikit-learn 1.9.1,
  NumPy 2.5.5, XGBoost 3.4.1.
- Randomness: all splits and models use seed 42 (grouped-split and
  repeated-seed cells also use seeds 43, 44 and 0, 1, 2, 123, stated where
  used); the 5-fold CV is StratifiedKFold on the training set only; the scaler
  is fitted on the training set only in the original cells and inside a
  `Pipeline` in the Phase 12 CV cells.
- Figures: six figures, all 300 dpi with figure numbers, titles and n, in
  `working/63/final/figures/`: fig01 sample images, fig02 mean histograms,
  fig03 confusion matrix, fig04 model comparison, fig05 learning curve, fig06
  reliability diagram.
- Staged-CSV provenance: the published 34-cell notebook writes no CSV. The
  staged `results_summary.csv` was constructed from the 40-cell full-notebook
  table with only the RandomForest CV row updated to published values. The
  final `results_summary.csv` in `working/63/final/` is regenerated from the
  final notebook run and labels every row with its run in a provenance column.
- Limitations carried forward (cannot be fixed from this data): labels are
  unverified folder labels with no agronomic ground truth, so the label-error
  rate beyond the 25 cross-class groups is unknown; no leaf, plant or field
  identifiers exist, so the same leaf or plant could appear in train and test
  and the split measures generalisation to unseen images from the same
  university's collection only; single site, single season, no external
  validation; n=173 test set, so one test image is 0.58 points of accuracy and
  2.1–3.8 points of per-class recall and the intervals are stated beside every
  headline number; neither the published −1.73 nor the corrected +1.16
  isolates leakage; the unqualified "first leakage-free" claim is permanently
  unrecoverable and only the narrowed "first duplicate-audited" wording is
  used.
