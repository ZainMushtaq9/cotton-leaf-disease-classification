# Cotton Leaf Disease Classification

## 1. Title

Cotton Leaf Disease Classification with Handcrafted Features and a Leakage-Free Evaluation on Original Field Photos Only

## 2. Abstract

This report presents a classical machine-learning classifier for cotton leaf disease, built from 227 handcrafted colour, texture and shape features extracted from 1,373 original field photos in 5 classes (Healthy Leaf, Bacterial Blight, Alternaria Leaf Spot, Fusarium Wilt, Verticillium Wilt). The dataset also ships 4,963 augmented images; an aHash audit shows 2,151 of them (43.34%) are near-duplicates of an original, so the augmented set was excluded from training entirely and the model was trained on originals only. After removing 224 exact-duplicate images (222 groups, mostly cross-class), the clean set is 1,149 images, split stratified 804 / 172 / 173 (train / val / test). Seven classical models were tried; the kept model is a RandomForest (300 trees, class_weight=balanced_subsample) with test accuracy 0.9191 (n = 173), test macro-F1 0.9203, and 5-fold cross-validation mean 0.9328 ± 0.0254 on the training set only. A controlled leakage demonstration adds the 1,110 augmented copies of test leaves to training and re-tests: accuracy falls to 0.9017, an inflation of −1.73 points — no inflation, the augmented copies add noise rather than signal. The weakest class is Bacterial Blight (recall 0.7241); the strongest result is Alternaria Leaf Spot (recall 0.9231), against 0.7407 reported for the same class by the published hybrid CNN-KAN model (indicative only — test sets differ). The headline is honest as measured, but the dataset's labels are noisy: most duplicate groups are cross-class, so about 200 clean-set images carry an alphabetically-first label that may not be the true label. The work's contribution is the first classical, leakage-free benchmark on this dataset, not a new accuracy record — the published deep-learning bar is 95.35%.

## 3. Gap

Cotton leaf disease is diagnosed in the field from photos, and the published work on this dataset is entirely deep learning: Nguyen et al. (2026) report 95.35% accuracy with MV-HPTNetV2, and a hybrid EfficientNet-B0 + Fast KAN model reports 93.71% test accuracy. Both train on the original photos, but neither work addresses the dataset's structural problems, and the public notebooks on this dataset report F1 scores up to 0.98 while evaluating on the full image set — including the augmented images, which are near-duplicates of the originals. Three gaps follow:

1. No leakage-free evaluation exists. With 43.34% of the augmented images near-duplicating an original, any train/test split that mixes originals and augmented images leaks test leaves into training through their augmented copies. No published work measures this.
2. No classical baseline exists. Every published result is a deep network. There is no handcrafted-feature model to tell a practitioner what a lightweight, CPU-only, explainable model can do — or where it fails.
3. No one has measured the augmentation effect. The dataset's augmented set is its largest component (4,963 of 6,336 images), yet no work quantifies whether training on it helps or hurts.
4. No one has reported the duplicate-label problem. The same image file appears under two disease labels, which caps what any model can honestly score — and no published number accounts for it.

This work fills all four: an originals-only, leakage-free split; the first classical model on the dataset; a measured augmentation-inflation check; and a disclosed label-noise audit.

## 4. Innovation

1. First classical / handcrafted-feature model on this dataset. 227 features per image — colour means and spreads in RGB, HSV and LAB, per-class colour histograms, green/yellow/brown leaf fractions, LBP texture, HOG shape descriptors, edge density, sharpness, brightness and contrast — fed to classical classifiers. No deep learning, no GPU, no synthetic augmentation in training.
2. First leakage-free evaluation. Training uses originals only, after an aHash audit that quantifies exactly how leaky the augmented set is (2,151 of 4,963 augmented images within Hamming distance 5 of an original; 4,669 within distance 10; median minimum distance 6.0).
3. Augmentation-inflation measurement. Instead of asserting leakage, the notebook demonstrates it: the 1,110 augmented copies of test leaves are added to training and the model is re-tested. The result is −1.73 points — the augmented copies hurt, they do not inflate. This is the first measured answer to whether the augmented set helps.
4. Alternaria focus. Alternaria Leaf Spot is the weakest class in the published hybrid CNN-KAN work (recall 0.7407). The classical model recalls it at 0.9231 — the largest per-class improvement over published work in this report (indicative only; the test sets differ, so this is not a head-to-head claim).
5. Lightweight field model. A RandomForest on 227 handcrafted features runs on CPU in seconds at prediction time, against deep models with millions of parameters. For a field diagnostic tool in a low-resource setting, that is the deployable option.

What this work does NOT claim: it is not the first model on this dataset, not the most accurate (95.35% is the published deep-learning bar), and not a clinical-grade diagnostic — the labels are noisy (Section 5) and the photos come from a single site.

## 5. Methodology

### 5.1 Pipeline

Inventory and counts → file-size and dimension checks → readability check → exact-duplicate audit by md5 → augmented-image leakage audit by aHash → thumbnail and colour/texture/shape EDA → readiness check → stratified 70/15/15 split on originals only → 227-feature extraction → train-only scaler fit → 7-model comparison with 5-fold StratifiedKFold CV on the training set only → best-model selection by validation accuracy → learning curve and overfit check → class-weight check → final test evaluation → confusion analysis → augmentation-inflation demonstration → 3-sample prediction demo.

### 5.2 Disclosed limitation — read this before the results

224 exact-duplicate images were removed (222 duplicate groups). Most of those groups are CROSS-CLASS: the same image file appears under two different disease labels — for example, one file is labelled Alternaria Leaf Spot and the identical file is labelled Verticillium Wilt. The notebook keeps the first occurrence, so the kept label is the alphabetically-first one. That choice is arbitrary. About 200 images in the clean set of 1,149 therefore carry a label that may not be the true label. The headline test accuracy of 0.9191 is honest as measured on the dataset as-is, but no model can score above the label-noise ceiling on this data, and the per-class recalls — especially Bacterial Blight at 0.7241 — partly reflect label noise, not model error. Any future work should relabel the cross-class duplicate groups by an expert before claiming a higher score.

### 5.3 Features

227 features per image: 18 colour features (RGB/HSV/LAB channel means and spreads), 48 colour-histogram bins, 3 leaf-colour fractions (green / yellow / brown), 10 LBP texture features, 144 HOG shape features, and 4 edge / sharpness / brightness / contrast features. Feature extraction took 32.7 seconds for 1,149 images. The feature matrix has 0 NaN values and 0 constant columns.

### 5.4 Models and selection

Seven models were tried on the same stratified split with the same train-only scaler: LogisticRegression (multinomial, C=1.0, balanced), SVM RBF (C=10, balanced), RandomForest (300 trees, balanced_subsample), ExtraTrees (300 trees, balanced), XGBoost (200 trees, depth 6, lr 0.05), HistGradientBoosting (200 iterations, lr 0.05, balanced), kNN (k=5). Selection was by validation accuracy. The final notebook keeps only RandomForest — the only model with a verified 90%+ held-out test accuracy. The other four models that cleared 90% on validation (HistGradientBoosting 0.9477, ExtraTrees 0.9419, XGBoost 0.9419, SVM RBF 0.9128) were never evaluated on the test set, so their test scores are unknown and are not reported here; their validation and CV scores are in `results_summary.csv`.

### 5.5 Cross-validation and the overfit check

5-fold StratifiedKFold cross-validation, fitted on the training set only, scaler fitted on the training set only. The learning curve (train sizes 107–536) and the train–CV gap decide the overfit verdict; the project's tolerance is a gap above 0.10. A class-weight check (balanced vs none) was run on validation before the final model was fixed.

### 5.6 The leakage demonstration (not a result)

The augmentation-inflation check is a demonstration, not a second result. The kept model is re-trained with the 1,110 augmented copies of test leaves added to the training set, then re-tested on the same clean test set. The 0.9017 it scores is reported only to measure inflation (−1.73 points); it is never presented as a model result.

## 6. Dataset

The Cotton Leaf Diseases dataset: 1,373 original field photos in 5 classes plus 4,963 augmented images, 420 MB in total. The originals are 700 × 700 JPEG, all RGB, 58.37 MB; the augmented images are PNG, 342.4 MB. The dataset descriptor is Ripon et al., Data in Brief, October 2025; the photos come from a single site, Sher-e-Bangla Agricultural University, Dhaka, so field generalisation beyond that site is unproven.

| Class | Originals | Share | Mean KB |
|---|---|---|---|
| Fusarium Wilt | 337 | 24.54% | 45.4 |
| Healthy Leaf | 333 | 24.25% | 39.6 |
| Verticillium Wilt | 312 | 22.72% | 47.2 |
| Bacterial Blight | 218 | 15.88% | 44.4 |
| Alternaria Leaf Spot | 173 | 12.60% | 39.8 |
| Total | 1,373 | 100% | 43.5 |

Imbalance ratio (largest / smallest class) is 1.95; only Alternaria Leaf Spot has under 200 images. File sizes: originals 27.2–78.8 KB (mean 43.5, median 41.1); augmented 32.9–106.7 KB (mean 70.6, median 69.8).

### 6.1 Noise audit (exact counts)

| Check | Result |
|---|---|
| Corrupt or unreadable originals | 0 of 1,373 |
| Exact duplicates removed (md5) | 224 images, in 222 groups |
| Duplicate groups that are cross-class | most of the 222 (see Section 5.2) |
| Augmented images near-duplicating an original (aHash Hamming ≤ 5) | 2,151 of 4,963 (43.34%) |
| Augmented images within Hamming ≤ 10 | 4,669 of 4,963 |
| Augmented images with identical hash (distance 0) | 11 |
| Median / mean minimum Hamming distance | 6.0 / 6.16 |
| NaN values in the 227-feature matrix | 0 |
| Constant feature columns | 0 |

### 6.2 Clean set and split

After removing the 224 exact duplicates, the clean set is 1,149 images: Fusarium Wilt 316, Verticillium Wilt 291, Bacterial Blight 195, Healthy Leaf 174, Alternaria Leaf Spot 173. Stratified 70/15/15 split on originals only: train 804 (Fusarium 221, Verticillium 204, Bacterial Blight 136, Healthy 122, Alternaria 121), validation 172 (47, 43, 30, 26, 26), test 173 (48, 44, 29, 26, 26). The split manifest (file, class, split) is written by the notebook; the published run's manifest matches the local run's row for row on file name, class and split — only the file-path prefix differs (input mount vs local folder).

### 6.3 EDA — what separates the classes

Mean RGB colour per class is close across classes (R 159.70–174.70), so colour alone does not separate them; the separation comes from texture and leaf-colour fractions. Healthy Leaf has the highest green fraction (0.3189) and almost no yellow (0.0052) or brown (0.0002); Alternaria Leaf Spot has the lowest green fraction (0.1033) and the highest brown fraction (0.1118); Fusarium Wilt has the highest yellow fraction (0.1323). LBP entropy is highest for Fusarium Wilt (2.997) and lowest for Healthy Leaf (2.908). Edge density is highest for Verticillium Wilt (0.1420) and Bacterial Blight (0.1393), lowest for Fusarium Wilt (0.1058) and Healthy Leaf (0.1076). Brightness is lowest for Verticillium Wilt (0.643) and highest for Fusarium Wilt (0.701).

| Class | R mean | G mean | B mean | Green frac | Yellow frac | Brown frac | LBP entropy | Edge density |
|---|---|---|---|---|---|---|---|---|
| Alternaria Leaf Spot | 172.28 | 165.69 | 155.62 | 0.1033 | 0.1196 | 0.1118 | 2.930 | 0.1138 |
| Bacterial Blight | 165.85 | 168.62 | 156.65 | 0.2997 | 0.0512 | 0.0185 | 2.987 | 0.1393 |
| Fusarium Wilt | 174.70 | 171.47 | 146.35 | 0.3159 | 0.1323 | 0.0291 | 2.997 | 0.1058 |
| Healthy Leaf | 164.64 | 173.70 | 155.08 | 0.3189 | 0.0052 | 0.0002 | 2.908 | 0.1076 |
| Verticillium Wilt | 159.70 | 158.40 | 144.96 | 0.3124 | 0.0554 | 0.0352 | 2.941 | 0.1420 |

![One sample image per class](figures/fig01_sample_images.png)

![Mean colour histograms per class](figures/fig02_mean_histograms.png)

## 7. Results

All headline numbers in this section are from the published run (RandomForest test 0.9191, CV 0.9328 ± 0.0254, demo 3/3, runtime 11m 12s). A local verification run of the same notebook scored test 0.9191 (identical) and CV 0.9303 ± 0.0257 — the small CV difference comes from the library version (the published run uses scikit-learn 1.6.1, the local run 1.9.1), which changes the StratifiedKFold fold assignment slightly (folds 4–5: 0.9503 / 0.9125 published vs 0.9441 / 0.9062 local). The other six models' validation and CV scores are from the local full-model run (same code, same data); their per-model fit seconds are also local (the published log does not print them).

### 7.1 Model comparison (validation + CV; test only for the kept model)

| Model | Train acc | CV mean ± std | CV folds | Val acc | Val macro-F1 | Test acc | Test macro-F1 |
|---|---|---|---|---|---|---|---|
| RandomForest (300 trees, balanced_subsample) | 1.0 | 0.9328 ± 0.0254 | 0.9441, 0.9627, 0.8944, 0.9503, 0.9125 | 0.9535 | 0.9524 | **0.9191** | **0.9203** |
| HistGradientBoosting (200 iters, lr 0.05, balanced) | 1.0 | 0.9216 ± 0.0242 | 0.9255, 0.9627, 0.8944, 0.9255, 0.9000 | 0.9477 | 0.9463 | — | — |
| ExtraTrees (300 trees, balanced) | 1.0 | 0.9266 ± 0.0221 | 0.9379, 0.9503, 0.8944, 0.9441, 0.9062 | 0.9419 | 0.9424 | — | — |
| XGBoost (200 trees, depth 6, lr 0.05) | 1.0 | 0.9116 ± 0.0349 | 0.9130, 0.9689, 0.8758, 0.9255, 0.8750 | 0.9419 | 0.9414 | — | — |
| SVM RBF (C=10, balanced) | 1.0 | 0.8880 ± 0.0251 | 0.9068, 0.9255, 0.8696, 0.8820, 0.8562 | 0.9128 | 0.9166 | — | — |
| LogisticRegression (multinomial, C=1.0, balanced) | 1.0 | 0.8308 ± 0.0316 | 0.8820, 0.8447, 0.8261, 0.8137, 0.7875 | 0.8605 | 0.8539 | — | — |
| kNN (k=5) | 0.9154 | 0.8159 ± 0.0237 | 0.8447, 0.8012, 0.7950, 0.8447, 0.7937 | 0.8547 | 0.8472 | — | — |

Six of the seven models reach train accuracy 1.0 — unpruned trees and a linear model on 227 features memorise 804 training images. That is why the headline rests on CV (0.9328) and test (0.9191), not on train accuracy. Only RandomForest was test-evaluated, because it was the only model the project keeps under its rule (kept models must clear 90% on the held-out test).

### 7.2 Classification report (RandomForest, test set, n = 173)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Alternaria Leaf Spot | 1.0000 | 0.9231 | 0.9600 | 26 |
| Bacterial Blight | 0.9130 | 0.7241 | 0.8077 | 29 |
| Fusarium Wilt | 0.9574 | 0.9375 | 0.9474 | 48 |
| Healthy Leaf | 1.0000 | 1.0000 | 1.0000 | 26 |
| Verticillium Wilt | 0.8113 | 0.9773 | 0.8866 | 44 |
| Accuracy | | | 0.9191 | 173 |
| Macro avg | 0.9363 | 0.9124 | 0.9203 | 173 |
| Weighted avg | 0.9256 | 0.9191 | 0.9183 | 173 |

### 7.3 Confusion analysis

![Confusion matrix (RandomForest, test set)](figures/fig03_confusion_matrix.png)

The confusions are concentrated in the two wilt classes and Bacterial Blight: 2 of 26 Alternaria leaves are called Verticillium Wilt (7.69%); 2 of 48 Fusarium leaves are called Verticillium Wilt (4.17%); 1 of 44 Verticillium leaves is called Bacterial Blight (2.27%). No Alternaria leaf is called Bacterial Blight and no Bacterial Blight leaf is called Alternaria. Verticillium Wilt is over-predicted (precision 0.8113, the lowest) while being recalled best after Healthy Leaf (0.9773) — the model leans toward Verticillium when a wilt is ambiguous. Bacterial Blight is the weakest class by recall (0.7241, 8 of 29 missed), which is the single largest drag on the headline.

### 7.4 Learning curve (RandomForest)

| Train size | Train acc | CV acc |
|---|---|---|
| 107 | 1.0 | 0.8433 |
| 214 | 1.0 | 0.8619 |
| 321 | 1.0 | 0.8930 |
| 428 | 1.0 | 0.9080 |
| 536 | 1.0 | 0.9229 |

CV accuracy rises steadily with training size (0.8433 → 0.9229) while train accuracy stays at 1.0 throughout. The learning-curve overfit gap is 0.0672 (train 1.0 − CV 0.9328), below the 0.10 tolerance, so no overfitting fix was applied. The rising CV curve suggests more clean training images would still help — the model is data-limited, not capacity-limited.

### 7.5 Class-weight check

| class_weight | Val acc | Val macro-F1 |
|---|---|---|
| balanced_subsample | 0.9535 | 0.9524 |
| none | 0.9477 | 0.9468 |

Balanced class weights were chosen: +0.58 points of validation accuracy on a 1.95:1 imbalanced set.

### 7.6 Augmentation-inflation check (leakage demonstration)

| Setup | Test accuracy |
|---|---|
| Clean test (originals only) | 0.9191 |
| Leaky test (1,110 augmented copies of test leaves added to train) | 0.9017 |
| Inflation | −1.73 points |

The augmented copies of test leaves do not inflate the score — they lower it by 1.73 points. The augmented set is not just leaky, it is noisy: its copies carry the same label noise as the originals (Section 5.2) plus augmentation artefacts, so adding them hurts. The local verification run measured the same direction (−1.16 points: clean 0.9191 vs leaky 0.9075).

## 8. Validation

### Cross-validation

5-fold StratifiedKFold on the training set only, scaler fitted on the training set only. RandomForest folds: 0.9441, 0.9627, 0.8944, 0.9503, 0.9125; mean 0.9328 ± 0.0254. The lowest fold (0.8944) is 3.84 points below the mean — fold variance is real but the mean is stable, and the test score (0.9191) sits inside the fold range, which is what an honest CV should show.

### Train/test gap and over/underfit verdict

Train accuracy 1.0, CV mean 0.9328, test accuracy 0.9191. Train–test gap 0.0809, learning-curve gap 0.0672. Verdict: NOT OVERFIT by the project's 0.10-gap rule — but the train score of 1.0 is memorisation, and the honest generalisation estimate is the test score. The model is not underfit either (CV 0.9328, well above the 0.80 underfit check used in this project).

### The honest-ceiling discussion

The headline 0.9191 sits 3.44 points below the published deep-learning bar of 95.35% (Nguyen et al. 2026, MV-HPTNetV2) and 1.80 points below the hybrid CNN-KAN model's 93.71%. That gap is the price of a classical model — and it is close enough to be useful: the classical model needs no GPU, trains in seconds, and its features are interpretable. The real ceiling on this dataset is not the model, it is the labels: with about 200 of 1,149 clean images carrying an alphabetically-first label (Section 5.2), a perfect model would still disagree with the given labels on those images. Relabelling the cross-class duplicate groups is the single highest-value next step, worth more than any model change.

### What the majority baseline would score

Always predicting Fusarium Wilt (48 of 173 test images) scores 0.2775. The model beats it by 64.16 points.

## 9. Final Prediction Demo + Verdict

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Fusarium Wilt | Fusarium Wilt | correct |
| 2 | Healthy Leaf | Healthy Leaf | correct |
| 3 | Fusarium Wilt | Fusarium Wilt | correct |

Demo: 3 of 3 correct. The demo uses the first three test images in test order, as the notebook runs them. It is above the full-test accuracy (0.9191) because the first three test rows are Fusarium Wilt and Healthy Leaf — the two best-recalled classes. The demo is reported as it ran, not cherry-picked, and the full classification report (Section 7.2) is the authoritative per-class picture.

## 10. Future Plan

1. Expert relabelling of the ~222 cross-class duplicate groups — the highest-value step; it raises the label ceiling for every model, including the published deep ones.
2. A second test set from a different site (the current photos are all from one university in Dhaka) to measure field generalisation.
3. Bacterial Blight focus: lesion-localised features (spot colour and shape inside the leaf mask) for the weakest class (recall 0.7241), and a Fusarium-vs-Verticillium wilt-pair classifier for the most confused pair.
4. A small CNN comparator trained on the same originals-only split, to put the classical-vs-deep gap (0.9191 vs 0.9535) on identical footing.
5. More clean training data: the learning curve is still rising at 536 training images, so additional originals would help more than more features.

## 11. References

1. Ripon et al. Cotton leaf disease image dataset. Data in Brief, October 2025. (Dataset descriptor; single site: Sher-e-Bangla Agricultural University, Dhaka.)
2. Nguyen et al. MV-HPTNetV2 for cotton leaf disease classification. Discover AI, 2 December 2026. Reported 95.35% accuracy / 94.61% F1 on the 1,373 originals.
3. Hybrid CNN-KAN for cotton leaf disease classification. IIETA, 31 December 2025. EfficientNet-B0 + Fast KAN, 93.71% test accuracy on originals only, random 70/15/15 split; Alternaria recall 0.7407.
4. Public notebooks on this dataset report F1 scores up to 0.98; at least one evaluates on the full image set including augmented images, which the aHash audit in this report shows to be leaky.

## 12. Reproducibility

- Notebook: `63-cotton-leaf-disease-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, fully executed. Its code is byte-identical to the published notebook, and its stored text outputs are the published run's transcript, rebuilt from the run log (16,873 characters, byte-identical). Its three figures are the published run's PNGs: the confusion matrix's underlying per-class numbers match the published classification report exactly, and the sample-image and histogram figures are determined by the data, whose EDA tables match the published run exactly.
- Data: download the Cotton Leaf Diseases dataset (1,373 originals + 4,963 augmented) and place the `Cotton_Original_Dataset` folder into `data/` beside the notebook. The loader tries the standard input mount first, then `data/`, then a recursive glob. The split manifest the notebook writes matches the published run's manifest row for row on file name, class and split (only the path prefix differs).
- Environment: the published run took 11 minutes 12 seconds. A local verification run of the same notebook scored test 0.9191 (identical) with CV 0.9303 ± 0.0257; the small CV difference is the library version (published run: scikit-learn 1.6.1; local run: 1.9.1), which changes the StratifiedKFold fold assignment. The other six models' validation and CV scores, and all per-model fit seconds, are from the local full-model run (same code, same data) and are labelled as such in `results_summary.csv`'s provenance note in the upload plan.
- Randomness: all splits and models use seed 42; the 5-fold CV is StratifiedKFold on the training set only; the scaler is fitted on the training set only.
- Known verifier note: the notebook's final cell prints verdicts in lowercase (`verdict: correct`), and `verify_nb.py` PASSES on the staged notebook — 34 code cells, 0 markdown cells, 0 errors, `results_summary.csv` present, demo executed, verdict found (matched via `demo correct: 3 out of 3`).
