# Cotton Leaf Disease Classification

Classifying cotton leaf disease from field photos with 227 handcrafted colour, texture and shape features and classical machine learning — no deep learning, no synthetic augmentation in training. 1,373 original field photos in 5 classes, 1,149 images ready after exact-duplicate removal, and a stratified train/val/test split on originals only.

## Honest result

**RandomForest (300 trees, class_weight=balanced_subsample) test accuracy = 0.9191 (n = 173), test macro-F1 0.9203, train accuracy 1.0, 5-fold CV mean 0.9328 ± 0.0254.** That beats the majority baseline (always predicting Fusarium Wilt, the largest test class at 48 of 173, would score 0.2775) by about 64 points, and it clears the 90% bar on a held-out test set — but it sits below the published deep-learning bar on these same originals (95.35%), and the train accuracy of 1.0 is a memorisation artefact of unpruned trees, so the generalisation evidence is the CV mean (0.9328) and the test score (0.9191), not the train score. The weakest class is Bacterial Blight (recall 0.7241). Alternaria Leaf Spot — the weakest class in the published hybrid CNN-KAN work (recall 0.7407) — is recalled at 0.9231 here (indicative only, since the test sets differ). The model is not overfit by the project's own check (learning-curve gap 0.0672, below the 0.10 tolerance), but the headline is honest as measured on the dataset as-is, and the dataset's labels are themselves noisy — see the limitation below.

| Model | Train | CV mean ± std | Val | Test | Macro-F1 |
|---|---|---|---|---|---|
| RandomForest (300 trees, class_weight=balanced_subsample) | 1.0 | 0.9328 ± 0.0254 | 0.9535 | **0.9191** | **0.9203** |

CV is 5-fold StratifiedKFold cross-validation on the training set only. Six other models (HistGradientBoosting, ExtraTrees, XGBoost, SVM RBF, LogisticRegression, kNN) were tried in the model-selection run and were never evaluated on the held-out test set, so their test scores are unknown and are not reported here (their validation scores are in `results_summary.csv`); the final notebook keeps only RandomForest, and only its full-data scores are reported here. The headline uses the standard decision rule of the classifier; no threshold tuning was applied.

## Final prediction demo

The best model predicts the first three test images, in test order:

| # | Predicted | True | Verdict |
|---|---|---|---|
| 1 | Fusarium Wilt | Fusarium Wilt | correct |
| 2 | Healthy Leaf | Healthy Leaf | correct |
| 3 | Fusarium Wilt | Fusarium Wilt | correct |

Demo: **3 of 3 correct**. The demo is reported as it ran. It sits above the full-test accuracy of 0.9191 because the first three test rows happen to be Fusarium Wilt and Healthy Leaf, the two best-recalled classes (0.9375 and 1.0000) — it is not representative of the hardest class, Bacterial Blight (recall 0.7241).

## Leakage-free by design

The dataset ships 4,963 augmented images alongside the 1,373 originals, and 2,151 of the augmented images (43.34%) are near-duplicates of an original (aHash Hamming distance ≤ 5). Training on the augmented set would leak test leaves into training through their augmented copies. This notebook trains on originals only. A controlled check proves the point: adding the 1,110 augmented copies of test leaves to training and re-testing gives 0.9017, against 0.9191 clean — an inflation of −1.73 points, i.e. no inflation at all; the augmented copies add noise, not signal.

## Limitation you must know

224 exact-duplicate images were removed (222 duplicate groups), and most of those groups are CROSS-CLASS: the same image file appears under two different disease labels. The notebook keeps the first occurrence, so the kept label is the alphabetically-first one — an arbitrary choice. About 200 images in the clean set of 1,149 therefore carry an alphabetically-first label that may not be the true label. The headline 0.9191 is honest as measured on the dataset as-is, but the labels themselves are noisy, and no model can score above the label-noise ceiling on this data.

## What is in this repo

- `63-cotton-leaf-disease-github.ipynb` — the full notebook: 34 code cells, 0 markdown cells, fully executed with stored outputs from the published run. Inventory and counts, file-size and dimension checks, readability and exact-duplicate checks, the augmented-image leakage audit, colour/texture/shape EDA, the readiness check, stratified split, model training with cross-validation, learning curve, confusion matrix, the augmentation-inflation check, and the final 3-sample prediction demo.
- `results_summary.csv` — all seven tried models: train accuracy, CV mean ± std and folds, validation accuracy and macro-F1, and test accuracy and macro-F1 for the kept model.
- `REPORT.md` — the full report: gap, innovation, methodology, dataset, results with tables and graphs, validation, prediction demo, future plan, references, reproducibility.
- `figures/` — the three figures from the published run: one sample image per class, mean colour histograms per class, and the confusion matrix.

## Data — not in this repo

The dataset files stay OUT of the repo: 420 MB of images, far over the 25 MB web-upload cap for a single file. Download the Cotton Leaf Diseases dataset (1,373 original photos + 4,963 augmented images) and place its `Cotton_Original_Dataset` folder into `data/` beside the notebook. The staged notebook's loader tries the standard input mount first, then `data/`, then a recursive glob — it runs as-is once the files are in `data/`.

## How to run

Open the notebook and run all cells. It needs the dataset in `data/` (see above) and the usual scientific Python stack (numpy, pandas, scikit-learn, matplotlib, Pillow, imagehash). The full run takes about 11 minutes, most of it the duplicate hashing and the feature extraction. Expected headline: RandomForest test accuracy 0.9191 (n = 173), CV 0.9328 ± 0.0254, demo 3 of 3.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **Project page:** [Cotton Leaf Disease Classification](https://zainmushtaq9.github.io/projects/cotton-leaf-disease-classification.html) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

**Free tools:** [CreatorToolbox](https://zainmushtaq9.github.io/creator-toolbox/) — 60 free online tools for creators, no sign-up
