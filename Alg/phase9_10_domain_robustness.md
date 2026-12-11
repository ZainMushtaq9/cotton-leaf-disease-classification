# Phases 9+10 — Domain Review & Statistical Robustness — Project 63: Cotton Leaf Disease Classification

- **Date:** 8 Dec 2026
- **Worker:** Phases 9+10 worker (parent coordinator 0eb536b7)
- **Scope:** Phase 9 domain-expert review (what the numbers mean for sorting folder-labelled
  cotton-leaf field photos into 5 classes, and what they do not mean for disease diagnosis in a
  field) and Phase 10 robustness/sensitivity (error analysis, label-noise worst-case bound,
  per-class CIs, calibration, test-selection effect, validation design, open items, verbatim
  overreaching sentences in REPORT.md).
- **Sources read first:** `audit_logs/audit_log_63.md` (Phases 1–6);
  `working/63/phase2_dataset_audit.md`; `working/63/phase3_code_audit.md`;
  `working/63/phase4_novelty.md`; `working/63/phase5_6_model_validation.md` (§§1–10);
  `kaggle-original/63-cotton-leaf-disease/github/REPORT.md` (full text);
  `github/README.md`; `results_summary.csv` (both copies);
  `working/62/phase9_10_domain_robustness.md` (structure pattern).
- **Machine discipline:** all new numbers below come from (a) the Phase 5+6 stored test
  predictions (`phase5_6_results.json`, `pred_te` — audit-computed for the six non-RF models,
  project output for RF), verified against the stored confusion-matrix figure fig03;
  (b) light refits of the 6 cheap models on the cached `features.csv` (1,149×227) with
  `~/workspace/venv_nb/bin/python` (scikit-learn 1.9.1, NumPy 2.5.5, XGBoost 3.4.1 — the
  Phase 3/5+6 environment), which reproduce the Phase 5+6 stored test predictions exactly
  (6/6, asserted in the script) and supply the val predictions + test probabilities that
  Phase 5+6 did not store; HGB was NOT refit here (one HGB fit+CV took 2,788 s in Phase 5+6)
  and is excluded from the val-selection bootstrap, noted wherever it matters.
  **No notebook was re-executed; no original file was modified.** Analysis script:
  `~/workspace/master-research-audit/working/63/phase9_10_analysis.py`, log
  `phase9_10_analysis.log`, results `phase9_10_results.json`.
- **Headline verdict: the model is a competent sorter of folder-labelled cotton-leaf field
  photos from one Dhaka university (RandomForest test 0.9191, macro-F1 0.9203, n=173 — full-data
  measurement, independently reproduced), not a disease-diagnosis tool in any sense; its
  headline survives the only measured label-noise mechanism with a floor of 0.9191 — and the
  noise can only raise the score, to at most 0.9364 — but its model ranking does not survive
  a significance test (ExtraTrees ties it, no pairwise difference significant), its worst
  class is a genuine vision failure rather than a labelling artefact (only 1 of its 8 errors
  is a noise image), and its errors concentrate in exactly one pair, Bacterial Blight
  → Verticillium Wilt, which the report's future plan misidentifies.**

## 0. Settled facts used as the starting point (Phases 2–6, not re-litigated here)

- Dataset Kaggle `nguynphancminh/cotton-leaf-diseases-dataset` (Ripon et al., Data in Brief 2025);
  1,373 original field photos in 5 classes (Alternaria Leaf Spot, Bacterial Blight, Fusarium
  Wilt, Healthy Leaf, Verticillium Wilt) + 4,963 augmented images; single site Sher-e-Bangla
  Agricultural University, Dhaka; Apache 2.0 (verified, Phase 2 §6).
- Clean set 1,149 after MD5 removal of 224 files (222 groups, **25 cross-class, not ~200** —
  Phase 2 P2-1, superseding every "~200" sentence in REPORT.md and Phase 4 §5/§3); split
  804/172/173 (seed 42); `features.csv` 1,149×227, 0 NaN.
- RandomForest (300 trees, balanced_subsample): test **0.9191** (n=173, 159 correct),
  macro-F1 **0.9203**, CV 0.9328 ± 0.0254 published / 0.9303 ± 0.0257 local, val 0.9535,
  demo 3/3; Bacterial Blight recall 0.7241 (n=29, weakest); Alternaria recall 0.9231 (n=26);
  Healthy Leaf 1.0000. Majority baseline 0.2775.
- All seven model rows reproduced EXACTLY in Phase 5+6 (deltas 0.0000 incl. every CV fold);
  ExtraTrees ties RF on test (0.9191); XGBoost/HistGradientBoosting 0.9133; SVM 0.8902;
  LogReg 0.8555; kNN 0.8324 (non-RF test scores audit-computed). McNemar RF vs ET/XGB/HGB
  p = 0.68–1.00; after Bonferroni (α = 0.0083) no pairwise difference significant.
  Seed stability (5 seeds, 6 models): RF test mean 0.9376 ± 0.0138, range 0.9191–0.9538;
  ranking among RF/ET/XGB shuffles.
- Leakage: exact duplicates absent from the clean set; pHash ≤ 4 finds 7 train–test pairs
  (5 test images, all same-label); measured impact ≤ ~0.9 points (unflagged test 0.9167 vs
  full 0.9191). Under the project's own aHash ≤ 5 rule, 4,595 train–test pairs span the split
  (Phase 2 P2-3) — the split is NOT leakage-free under its own definition (C63-2).
- Leakage demo: published −1.73 and corrected +1.16 are BOTH confounded (C-03/C63-4); neither
  isolates leakage. The corrected demo cannot separate leakage from more-training-data.
- Label noise: 25 cross-class duplicate groups (2.2% of clean set); 3 in test, RF got 0/3
  right, predicting the duplicate twin's class in all 3 cases.
- Published deep scores on this dataset: KAN 93.71 ± 0.27% (Alternaria 74.07%), MV-HPTNetV2
  95.35% — both on un-cleaned random splits, no common test set, no ranking valid (Phase 4).
- Ablations (Phase 5+6 §4, audit-computed, single seed): colour-only CV 0.9390 > full 0.9303;
  no-HOG test 0.9306 / CV 0.9365 both beat full; texture-only 0.7572.
- Calibration (Phase 5+6 §6, audit-computed): XGB best (log-loss 0.2634, ECE 0.0328); RF ECE
  0.1382 (second-worst); SVM has no probabilities.
- **Correction made in this phase (see §11):** Phase 5+6 §5.7's "stricter floor 0.9017
  (156/173)" is arithmetically wrong — it subtracts 3 from the correct count while keeping
  n=173, which assumes the 3 noise images were counted correct; RF got 0/3 right. The
  correct strip is 159/170 = **0.9353** (accuracy) and 0.9372 (macro-F1, computed here).
  The audit log's repetition of 0.9017 is corrected by this phase (D63-6).
- Labels are folder-derived only. NO agronomist/pathologist ever validated any label; no
  leaf/plant IDs; no external validation; research only, NOT a diagnostic tool.

---

# PART A — PHASE 9: DOMAIN REVIEW

## 1. Domain verdict (one sentence)

**On folder-labelled field photos from one Dhaka university, a 227-feature handcrafted
RandomForest sorts five cotton-leaf classes at 0.9191 test accuracy (n=173; label-noise
worst-case floor 0.9191, ceiling 0.9364) — good enough to be a usable classical research
baseline for this photo collection, and not evidence about diagnosing any cotton disease in
any field, because no label was ever verified against any agronomic or pathological ground
truth.**

## 2. What 0.9191 / 0.9203 actually mean

### 2.1 What they mean — as a sorting task

- The task the numbers describe is: *given a 128×128 downscale of a field photo that the
  dataset publisher placed in one of five folders, predict the folder*. The model does this
  at 0.9191 on the test set (n=173) with macro-F1 0.9203. The two numbers agree to 0.12
  points — unlike Project 62, where macro-F1 sat 2.4 points below accuracy — because the
  per-class F1 range here is narrow at the top (0.81–1.00) and the weakest class is small
  (29/173 test images). The honest headline format is: "test accuracy 0.9191 (n=173; Wilson
  95% CI 0.869–0.951); macro-F1 0.9203 (bootstrap 95% CI 0.878–0.956); per-class F1
  0.81–1.00".
- The ordering of difficulty is stable across all seven models: Healthy Leaf is trivially
  separable (F1 0.96–1.00, recall 0.92–1.00), Bacterial Blight is the hard class (recall
  0.4483–0.7241; every model agrees it is worst), Verticillium Wilt is high-recall /
  low-precision (RF precision 0.8113 — it absorbs errors from every other disease class).
  That stability across seven classifiers is the most robust finding in the project — it
  survives the model choice, while the headline accuracy and the model ranking do not
  (ET ties RF; McNemar p = 1.00 vs ET).
- The ablation (Phase 5+6 §4) gives the mechanism: colour alone reaches 0.9133 test /
  0.9114 macro-F1 — 99% of the full test accuracy — and its CV (0.9390) is *higher* than
  the full model's CV (0.9303). Texture alone is weak (0.7572). The model is, in domain
  terms, mostly a **colour sorter with a texture correction** — which is exactly what the
  EDA shows (Alternaria's green fraction 0.1033 against ~0.30–0.32 for every other class;
  Fusarium's yellow fraction 0.1323, the highest; Healthy's brown fraction 0.0002, the
  lowest). Any claim about the model "recognising disease" is unsupported; it separates
  colour/texture distributions of photo collections that happen to be labelled by symptom
  folder. The single-feature check in §4 makes this concrete: a rule "green fraction <
  0.20 → Alternaria" alone recalls Alternaria at 0.962 on test.
- Macro-F1 must lead, not accuracy (§7): accuracy (0.9191) is flattered by the two easy
  classes (Healthy 26/26 + Verticillium 43/44 = 69/173 test images at ~99% recall), while
  macro-F1 (0.9203) weights the five classes equally and therefore carries the Bacterial
  Blight failure (F1 0.8077) at full weight. The two numbers happen to be nearly equal
  here; the leadership argument is about what each number hides, not about their gap.

### 2.2 What they do NOT mean

1. **No disease-diagnosis claim is supportable.** There is no reference standard anywhere in
   the project: no agronomist adjudication, no pathologist confirmation, no laboratory test,
   no lesion segmentation, no follow-up on the plant. Labels are folder names assigned by
   the dataset publisher. A model trained on unverified folder labels cannot be "diagnostic",
   "field-ready", a "farmer advisory tool", or a "screening tool" — and REPORT.md §4's own
   disclaimer says "not a clinical-grade diagnostic" while §4 item 5 in the same section
   calls the model "the deployable option" for "a field diagnostic tool" (see §17, O-13 and
   D63-17). The report contradicts itself on the one claim that matters most.
2. **No claim about real disease in a field.** The classes are not a differential-diagnosis
   list: Alternaria Leaf Spot and Bacterial Blight are named diseases, Fusarium Wilt and
   Verticillium Wilt are wilts caused by soil-borne fungi, Healthy Leaf is the absence of
   symptoms. The taxonomy mixes named diseases and syndromes under the single word
   "disease". The model sorts symptom folders; it does not identify a causal agent, and no
   sentence in the paper should name a pathogen the data never established.
3. **No claim about plants, fields, or regions.** There are no leaf IDs, plant IDs, field
   IDs, cultivar, growth-stage, season or capture-condition metadata. The same leaf
   photographed twice (or the same plant from two angles) could sit in train and test, and
   the audit can detect it only through perceptual hashes — pHash finds 7 such pairs, aHash
   flags 4,595, and the truth between those two numbers is unmeasured without visual
   inspection (Phase 2 P2-3). "Generalises to unseen fields" is unmeasured; the split
   measures generalisation to unseen *images from the same university's collection* only.
4. **No external validity.** Single site (Sher-e-Bangla Agricultural University, Dhaka),
   single (seed-42) split, no second dataset, no cross-site test, no independent
   replication. The 0.9191 is a within-collection number from one site.
5. **No lesion-level claim.** Features are computed on the whole 128×128 image, not inside
   a lesion region. The model cannot localise, cannot say *where* a symptom is, and its
   "Alternaria" class is really "photos from the Alternaria folder" — a class the model
   separates largely because those photos have almost no green in them (green fraction
   0.1033 vs ~0.30 elsewhere), i.e. a whole-image colour signal, not a lesion signal.
6. **No claim that the classes are equally well-defined.** Bacterial Blight's recall of
   0.7241 (n=29) with precision 0.9130 means the class is missed far more than it is
   over-called (see §3): the folder may be the noisiest label in the collection, or the
   hardest symptom to see at 128×128 — and §3.4 shows the data *can* partly separate those
   two explanations: only 1 of its 8 test errors is a proven noise image, so the failure
   is mostly a vision failure, not a labelling failure.
7. **No per-class conclusion about Bacterial Blight beyond "weakest class, recall 0.7241
   on n=29".** 8 of 29 missed; one test image is 3.4 points of recall and its F1 CI spans
   0.667–0.918 (§12). The weakness is real — every one of the seven models agrees it is
   worst — but *why* it fails (visual similarity vs label noise) is measured only
   partially (§3.4).

### 2.3 Is 0.9191 a plausible result for sorting folder-labelled field photos?

Yes — and the plausibility cuts both ways. A low-0.90s score is exactly what a
colour/texture tree ensemble should reach on five visually overlapping symptom folders
photographed in uncontrolled field light: well above the 0.2775 majority baseline (the
classes are colour-separable in aggregate — a brightness-only rule already scores 0.4220
on test, §4), well below the 93.71%/95.35% deep scores on this dataset's un-cleaned
splits (which cannot be ranked against this one), and almost exactly at the closest
classical analogue (Gabor → SVM at 92%, different dataset — Phase 4 source 19). Nothing
about 0.9191 smells fabricated: the train–test gap is 0.0809 (memorisation, honestly
disclosed), CV agrees (0.9328 published / 0.9303 local), the 5-seed mean is 0.9376, the
per-class structure is stable across all seven models, and the full 7-model table
reproduces to 0.0000 on independent refit. Plausibility is not verification of the
*papering* — the report's text overreaches in 28 sentences (§17) — but there is no
internal reason to disbelieve the headline's magnitude.

### 2.4 What it would take to claim anything about real disease diagnosis in a field

Four things, none of which exists, in increasing order of strength:

1. **Agronomist ground truth.** A plant pathologist (or a panel, with inter-rater agreement
   reported) re-labels a sampled subset — at minimum the 25 cross-class duplicate groups,
   the 8 Bacterial Blight test errors, and a random sample of each class — against the
   actual leaf, not the folder. Until then the label-error rate beyond the MD5-proven 25
   images is unknown and every per-class number conflates model error with label error.
2. **Lesion-level and stage-aware evaluation.** Disease biology is stage-dependent: early
   bacterial blight spots and late wilt look different, and the two wilts mimic each
   other. A diagnostic claim needs per-lesion annotation, severity/stage strata, and a
   demonstration that the model detects *early* disease (the only stage where advice
   changes an outcome), not just advanced symptoms that any observer can see.
3. **A field-disjoint, region-disjoint external test.** A grouped split by leaf/plant on
   the current data (the pHash grouping this audit now makes possible, §15), then a
   genuinely external test set: different fields, preferably a different region and a
   different camera, collected after the model was frozen. The current 0.9191 is a
   same-site, same-collection number.
4. **A field trial with a decision attached.** The model would have to be run prospectively
   in a field, its advice compared against agronomist decisions, and the *consequence*
   measured (spray/no-spray, yield, cost) — not accuracy on held-out photos. A sorting
   accuracy of 0.9191 with Bacterial Blight recall 0.7241 implies roughly 1 in 4 blight
   cases missed; no trial design can be justified from these numbers without first fixing
   the worst class.

## 3. Per-class agronomic relevance — which confusions matter

Confusion matrices below are recovered from the Phase 5+6 stored test predictions
(`phase5_6_results.json`, `pred_te`). Rows = true class, columns = predicted, order
Alternaria Leaf Spot, Bacterial Blight, Fusarium Wilt, Healthy Leaf, Verticillium Wilt.
The RF matrix was verified against the stored figure fig03 cell by cell (assert passed in
the script): every count matches fig03 and REPORT §7.3. The other six matrices are
audit-computed (the project never test-evaluated those models).

### 3.1 RandomForest test (n=173; 14 errors, 8.1%) — verified against fig03

| True \ Pred | Alternaria | Bact. Blight | Fusarium | Healthy | Verticillium | Errors |
|---|---|---|---|---|---|---|
| Alternaria Leaf Spot (26) | **24** | 0 | 0 | 0 | 2 | 2 |
| Bacterial Blight (29) | 0 | **21** | 2 | 0 | 6 | 8 |
| Fusarium Wilt (48) | 0 | 1 | **45** | 0 | 2 | 3 |
| Healthy Leaf (26) | 0 | 0 | 0 | **26** | 0 | 0 |
| Verticillium Wilt (44) | 0 | 1 | 0 | 0 | **43** | 1 |

Largest single off-diagonal cell: **Bacterial Blight → Verticillium Wilt, 6**.
Most-confused pair: **Bacterial Blight ↔ Verticillium Wilt, 7 cross-errors** (6 + 1);
next is Bacterial Blight ↔ Fusarium Wilt (3), then Fusarium ↔ Verticillium (2) and
Alternaria ↔ Verticillium (2). Error absorption (predicted − support): Verticillium
**+9** (53 predicted vs 44 true — over-predicted), Bacterial Blight **−6** (23 vs 29 —
under-predicted), Alternaria −2, Fusarium −1, Healthy 0. The model over-calls
Verticillium and under-calls Bacterial Blight, and 10 of its 14 errors (71%) end in a
Verticillium prediction.

**Ranked by consequence (as a sorting task, not a diagnostic one):**

1. **Bacterial Blight → Verticillium Wilt (6) is the failure that matters.** 6 of 29 blight
   images (21%) are called Verticillium Wilt, and the reverse error happens only once.
   As a sorting result this says bacterial blight and verticillium wilt overlap most in
   colour/texture among the five folders. In agronomic terms — stated only as a property
   of the folder taxonomy, since no label is pathologist-verified — the two are the most
   consequential pair to confuse: bacterial blight is a bacterial disease and verticillium
   wilt a soil-borne fungal wilt, with different management, while the two wilts
   (Fusarium vs Verticillium) share more of their management. The report's future plan
   gets this exactly backwards: §10 item 3 proposes "a Fusarium-vs-Verticillium
   wilt-pair classifier for the most confused pair", but Fusarium ↔ Verticillium has 2
   cross-errors against Bacterial Blight ↔ Verticillium's 7 (see §17, O-28). The plan
   would build the wrong classifier.
2. **Bacterial Blight is the weakest class and the single largest drag on the headline.**
   8 of 29 missed (recall 0.7241, CI [0.543, 0.853]); its F1 0.8077 is the lowest by
   0.08 points. It contributes 8 of the 14 errors (57%). Unlike Alternaria (§3.3), its
   failure is mostly NOT label noise: only 1 of its 8 errors is a proven noise image
   (§3.4).
3. **Verticillium Wilt is the absorber, not a failure.** Recall 0.9773 (43/44, second-best
   after Healthy), precision 0.8113 (the lowest). The model leans toward Verticillium
   when a wilt is ambiguous — 10 of its 53 predicted images are really something else
   (Alternaria 2, Bacterial Blight 6, Fusarium 2). High recall with the lowest precision
   is the signature of a default class, not of a well-learned one.
4. **Healthy Leaf is untouched — in both directions.** 26/26 correct, and no diseased leaf
   is ever predicted as Healthy. The false-reassurance direction (diseased called healthy)
   is absent for RandomForest on this test set. That is the one genuinely reassuring
   property of the matrix — and it is fragile: XGBoost calls 1 Healthy leaf Bacterial
   Blight, and the property rests on n=26.
5. **Alternaria's errors are exactly the label-noise images** (§3.3) — its 2 errors are
   not a model failure at all on the evidence available.

### 3.2 All seven models agree on the confusion structure (audit-computed except RF)

| Model | Errors | Largest cell | Most-confused pair (cross-errors) | BB recall |
|---|---|---|---|---|
| RandomForest | 14 | BB → Vert 6 | BB ↔ Vert 7 | 0.7241 |
| ExtraTrees | 14 | BB → Vert 7 | BB ↔ Vert 9 | 0.7241 |
| XGBoost | 15 | BB → Vert 6 | BB ↔ Vert 8 | 0.7241 |
| HistGradientBoosting | 15 | BB → Vert 7 | BB ↔ Vert 9 | 0.6897 |
| SVM RBF | 19 | BB → Vert 7 | BB ↔ Vert 9 | 0.6897 |
| LogisticRegression | 25 | BB → Vert 8 | BB ↔ Vert 11 | 0.5862 |
| kNN | 29 | BB → Alt 7 | BB ↔ Vert 7 | 0.4483 |

Every model — including kNN, the weakest — puts Bacterial Blight ↔ Verticillium Wilt
first as the most-confused pair (7–11 cross-errors) and Bacterial Blight → Verticillium
as the largest cell (6–8, except kNN's BB → Alternaria 7, which is kNN's own
nearest-neighbour artefact: kNN recalls Alternaria at 1.0000 while collapsing BB to
0.4483). The hard/easy ordering is a property of the features and the labels, not of the
classifier. REPORT §7.3 names the small cells (Alternaria → Verticillium 2, Fusarium →
Verticillium 2, Verticillium → Bacterial Blight 1) but never names the largest cell in
the matrix, Bacterial Blight → Verticillium 6 — the report's confusion story omits its
own biggest number.

### 3.3 Is the "Alternaria hardest" story true? No — and the KAN comparison does not replicate

The published hybrid CNN-KAN model reports Alternaria Leaf Spot as its weakest class
(recall 0.7407, 18.52% → Verticillium Wilt, 7.41% → Fusarium Wilt). This project's
RandomForest recalls Alternaria at 0.9231 (24/26), and **all seven classical models
recall it at 0.9231–1.0000** (ET/XGB/HGB/SVM/LogReg 0.9615, kNN 1.0000). In this project
Alternaria is the *third*-best class by recall, not the hardest — Bacterial Blight
(0.7241) is hardest by a wide margin.

The head-to-head comparison is banned as a claim (different test sets — Phase 4 banned
claim 6), and the intervals show why: KAN's Alternaria 20/27 has Wilson 95% CI
[0.553, 0.868] against this project's 24/26 at [0.759, 0.979] — the intervals overlap
in [0.759, 0.868], so even the indicative comparison is not cleanly separated. But the
*pattern* is informative: the KAN weakness does not replicate on the cleaned split under
any of seven classical models, while MV-HPTNetV2 also reports Alternaria confused as
Verticillium (16.67%) against this project's 2/26 = 7.69%. A plausible mechanism —
labelled as a hypothesis, not a measurement — is the cleaning itself: 15 of the 25
cross-class duplicate groups are Alternaria ↔ Verticillium, so the un-cleaned test sets
of the published deep papers contained Alternaria-labelled images whose identical twin
was filed as Verticillium, and a model that (correctly, by the twin) predicts
Verticillium is scored wrong. The deep papers' Alternaria weakness may be, in part, a
duplicate-labelling artefact of their un-cleaned test sets. That hypothesis is testable
(Phase 12: re-score the published models' confusion against the cleaned labels) and is
not tested here.

### 3.4 Bacterial Blight — hardest disease, or noisiest label? Mostly hardest disease

The data can partly decide this one, unlike Project 62's LEAF BLIGHT:

- **For "noisiest label":** 1 of Bacterial Blight's 8 test errors is a proven noise image
  (`bacterial_(162).png`, predicted Fusarium Wilt — the duplicate twin's class). And 2 of
  Alternaria's 2 errors are noise images (see below). So label noise touches the BB
  failure — but only 1/8 of it.
- **For "hardest disease":** the other 7 BB errors are genuine model errors on
  unambiguous labels, and BB's errors show no brightness or green-fraction separation
  from BB's correct images (errors: brightness mean 0.685, green 0.287; correct:
  brightness 0.694, green 0.280 — essentially identical). The BB → Verticillium errors
  (brightness 0.674, green 0.313) are *brighter* than correctly-classified Verticillium
  (0.615), so they are not being pulled by darkness either (§4). Every model agrees BB
  is worst (recall 0.4483–0.7241). The failure is a vision failure in this feature space:
  bacterial blight's colour/texture distribution overlaps Verticillium's, and no
  single-feature separation exists for it the way green fraction separates Alternaria.
- **Alternaria, by contrast, is entirely a labelling story on this test set:** both of
  its errors are the two MD5-proven noise images (`alternaria_(35).png`,
  `alternaria_(97).png`, both predicted Verticillium Wilt — the twin's class). If the
  twin labels are true, Alternaria's recall on unambiguous test images is 24/24 =
  1.0000. The report's "strongest result is Alternaria" (§2, O-3) is wrong in the other
  direction: Alternaria is not the strongest result (Healthy 1.0000 and Verticillium
  0.9773 recall higher), and its two misses are not model errors at all on the available
  evidence.
- **What would decide the remaining 7/8 of the BB failure:** the Phase 4 open-item
  agronomist review — a pathologist re-labelling the 8 BB test errors. If the expert
  agrees with the folder label on most errors, it is a hard disease; if the expert agrees
  with the model (or neither), it is a noisy label. Until that review exists, the final
  paper must present BB as "hardest class, 1 of 8 errors explained by proven label
  noise, remainder unmeasured".

## 4. The brightness confound — brightness is class-correlated, but the model shows no lighting penalty

This is the sharpest domain finding of this phase, and it is measured, not asserted —
and its conclusion is the opposite of Project 62's.

- **The confound in the data (features.csv f225 = V-channel mean brightness):** class
  brightness means on the clean set span only 0.0613 (Verticillium Wilt 0.6377, lowest;
  Fusarium Wilt 0.6990, highest; Alternaria 0.6777, Bacterial Blight 0.6972, Healthy
  0.6919). But the *spreads* differ sharply: Verticillium's std is 0.0805 (widest by far;
  range 0.450–0.806) against Healthy's 0.0231 (narrowest; range 0.613–0.753). Brightness
  is class-correlated, and the correlation is concentrated in Verticillium's long dark
  tail.
- **How much signal brightness alone carries (this phase, from features.csv):** a rule
  that predicts only from the brightness tercile — dark → Verticillium, normal →
  Healthy, bright → Fusarium (majority class within each tercile, fitted on the clean
  set) — scores **0.3890** on the clean set (447/1,149) and **0.4220** on the test set
  (73/173). That beats the majority baseline (0.2775) by 11–14 points. The conditional
  probabilities are what a learner exploits: P(Verticillium | dark) = 0.452 vs prior
  0.253 (**1.78×**); P(Healthy | normal) = 0.295 vs prior 0.151 (**1.95×**);
  P(Fusarium | bright) = 0.420 vs prior 0.275 (1.53×). A dark image is nearly twice as
  likely to be Verticillium as the base rate — so any model with luminance features in
  it (f225 brightness, f226 contrast, the V-channel colour moments) gets a free prior
  shift on dark photos. The opportunity is real, though weaker and spread across three
  classes than Project 62's single-class 2.27× GALL shortcut.
- **The model's behaviour does NOT match the shortcut:** RandomForest test accuracy by
  brightness tercile is dark **0.9545** (63/66), normal 0.8889 (48/54), bright 0.9057
  (48/53) — the model is *best* on dark images, the opposite of the lighting-penalty
  pattern Project 62 found (bright best by 0.12–0.20). Bacterial Blight recall by
  tercile is dark 0.750 (6/8), normal 0.625 (5/8), bright 0.769 (10/13) — no dark
  penalty for the weakest class either (small-n: 8/8/13, indicative only). And the
  BB-error analysis in §3.4 shows no brightness separation between errors and correct
  images. The brightness opportunity exists in the data, but the headline does not show
  the signature of a model that leans on it.
- **Why the 62 analogy breaks — brightness is partly genuine symptom signal here:**
  in Project 62, gall-midge damage had no pathological reason to be photographed in the
  dark (64.1% dark was a collection artefact). Here, Verticillium wilt genuinely darkens
  leaves — wilting and necrosis reduce brightness — so Verticillium's dark tail is, in
  part, disease signal rather than illumination artefact, and Healthy's narrow brightness
  range (std 0.0231) is what uniform healthy foliage looks like. The data cannot separate
  "dark because wilted" from "dark because poorly lit" — no lighting metadata exists —
  so the honest statement is that brightness carries both symptom signal and acquisition
  signal in an unmeasured proportion.
- **What the gap does not prove:** it does not prove the model *is* a brightness
  classifier — the colour-only ablation (0.9133) and the full model (0.9191) both use
  luminance among many features, and the green-fraction signal (§4, below) is
  independent of brightness. It proves brightness is available as a partial shortcut and
  that the headline mixes disease signal with illumination signal in an unmeasured
  proportion. The decisive experiment — a luminance ablation (drop f225/f226, or
  per-image luminance normalisation before feature extraction) — was never run, in the
  project or in this audit. It is open item D63-10.
- **The green-fraction signal (f66) is the same story in miniature, and it is genuine:**
  Alternaria's green fraction (0.1033) sits far below every other class (0.287–0.321).
  A single-feature rule "green fraction < 0.20 → Alternaria" scores 0.8786 accuracy on
  test with Alternaria recall 0.962 (25/26) and precision 0.556 (25 true, 20 false
  positives — low-green Bacterial Blight and Verticillium leaves). The rule nearly
  matches RF's Alternaria recall (0.9231) but at half its precision (RF 1.0000): the
  full 227-feature model adds the discrimination that green fraction alone cannot. Green
  fraction is a lesion signal (necrotic spots replace green leaf), not an acquisition
  artefact — so this is the model working as intended, not a shortcut. The 20 false
  positives are the reason the other 226 features earn their keep.

## 5. Geographic / device scope, and the demo

- **One site, one collection.** Every photo comes from Sher-e-Bangla Agricultural
  University, Dhaka (REPORT §6 states this; the descriptor confirms it). No cultivar,
  growth-stage, season, camera or lighting metadata exists. The model has never seen
  another site's fields, another cultivar, or another season. Any claim beyond "field
  photos from one Dhaka university" is extrapolation, and the report makes none —
  correctly — except in §4 item 5's "field diagnostic tool" wording (§17, O-13).
  Healthy Leaf's 47.7% duplication rate (159 of 333 originals removed) means its 174
  clean images represent far fewer distinct photo sessions than the count suggests.
- **The demo is a 3-sample anecdote.** Demo 3/3 (verified in this phase from the test
  order: `fusarium_(300).png`, `healthy_(263).png`, `fusarium_(117).png` — Fusarium,
  Healthy, Fusarium; RF predicts all three correctly). REPORT §9 says the demo sits above
  the full-test accuracy "because the first three test rows are Fusarium Wilt and Healthy
  Leaf — the two best-recalled classes". That is wrong: Fusarium recall 0.9375 is
  *third*-best (Verticillium 0.9773 is second, Healthy 1.0000 first). The demo's classes
  are the 1st- and 3rd-best-recalled, and n=3 cannot measure anything: the Wilson 95% CI
  on 3/3 is [0.44, 1.00]. The demo's only legitimate role is the one the report gives
  it in §9's first clause — a plain display of three correct predictions, reported as it
  ran, not cherry-picked — and REPORT §7.2 is the authoritative per-class picture, not
  the demo.

## 6. The "not overfit" verdict's domain meaning

- **What "not overfit" means here:** train accuracy 1.0, CV 0.9328 (published) / 0.9303
  (local), test 0.9191. The train–CV gap is 0.0697 (local; 0.0672 published), below the
  project's 0.10 tolerance, so the verdict is NOT OVERFIT by its own rule. But the train
  score of 1.0 is memorisation — six of seven models memorise train perfectly — and the
  honest generalisation estimate is the test score, as REPORT §8 itself states. The
  verdict is true of the kept model and false as a general statement about the pipeline:
  the 0.10-gap rule was never applied to LogisticRegression (gap 0.1692) or SVM (0.1120),
  which both exceed it — the rule checks only the best model.
- **No underfit either** (contrast Project 62): CV 0.9328 sits well above the project's
  0.80 underfit check, and the learning curve is still rising at the largest training
  size (CV 0.8433 → 0.9229 over train sizes 107–536). The model is data-limited, not
  capacity-limited — REPORT §7.4's reading is defensible, with one undisclosed caveat:
  the learning curve uses 3-fold CV while all other CV is 5-fold (Phase 3 C-09), and
  REPORT never states this.
- **Capacity ceiling vs data ceiling — still unseparated.** Two ceilings are conflated in
  REPORT §8 ("the honest ceiling"): a *model-family* ceiling (handcrafted global
  statistics cannot see lesions) and a *data* ceiling (label noise, single site,
  128×128 downscale). The label-noise part of the data ceiling is now bounded — and it
  is small: at most 25/1,149 clean images (2.2%) carry an arbitrary label by the
  cross-class mechanism, so label noise *cannot* explain more than +1.7 points of
  headline movement, and the observed direction is upward (§11). The remaining
  separation needs the two experiments that do not exist: a deep comparator on the same
  splits (Phase 4 open item 4; C63-3) and a luminance-ablation run (D63-10). Until then,
  "not overfit" describes the RF fit, not the task's difficulty.

## 7. Which metric should lead, and why

**Macro-F1 must lead; accuracy must never lead alone.**

1. The classes are not equally easy (F1 0.81–1.00) and the cost of error is not equal
   across classes (a missed blight case costs more than a missed healthy case, even as a
   sorting result). Accuracy weights the easiest, largest classes most; macro-F1 weights
   the five symptom folders equally, which matches the task ("sort into 5 classes").
2. Accuracy hides the Bacterial Blight failure: 0.9191 looks strong while the model misses
   28% of blight. Macro-F1 (0.9203) carries that failure at full weight — and here the
   two numbers are nearly equal (macro-F1 is actually 0.12 points *higher*), so the
   leadership argument is about what accuracy hides, not about a gap between the numbers.
3. The 90% quality gate is a point-estimate statement, not a confidence statement: the
   point estimate (0.9191) clears 90%, but the Wilson interval dips to 0.8688 and the
   macro-F1 bootstrap interval to 0.8776. "Clears 90%" must always be quoted with the
   interval beside it.
4. The honest headline format is: "macro-F1 0.9203 (bootstrap 95% CI 0.878–0.956, n=173);
   test accuracy 0.9191 (Wilson 95% CI 0.869–0.951); per-class F1 0.81–1.00, weakest
   Bacterial Blight 0.8077 (recall 0.7241, n=29)".

## 8. TRIPOD+AI / CLAIM-style standards check

This is a model-development report on a public image collection, not a clinical or
agronomic prediction model — so TRIPOD+AI (2024) and CLAIM (2024) apply by analogy, and
the field-validity half of both checklists is largely *not applicable* rather than merely
unmet. The distinction matters: the project should not be failed for lacking a field
trial it never claimed, but it must not borrow agronomic credibility from checklist items
it cannot satisfy.

### 8.1 Reproducibility half — mostly met, with the defects already recorded

| Item (TRIPOD+AI / CLAIM) | Verdict | Evidence |
|---|---|---|
| Title/abstract identify model development, data, setting | Partial | REPORT §1/§2 state dataset, classes, split, metrics — but the title itself carries the unmet "Leakage-Free" claim (§17, O-1) |
| Data source, eligibility, dates | Met | Kaggle collection, descriptor Ripon et al. 2025, 1,373 images; per-class counts reproduced exactly (Phase 2 §1) |
| Outcome definition | **Not met in substance** | "Outcome" = publisher folder label; no adjudication, no reference standard (see §8.2) |
| Predictors defined, timing, measurement | Met | 227 features listed (REPORT §5.3); 128×128 resize; extraction code in notebook; feature matrix verified 1,149×227, 0 NaN (Phase 2) |
| Sample size / flow | Met | Full flow 1,373 → 1,149 → 804/172/173, replayed with 0 mismatches vs `split_manifest.csv` (Phase 2 §1) |
| Missing data | Met | 0 NaN in features.csv; 0 unreadable images of 6,336 (Phase 2) |
| Model development: algorithms, hyperparameters, tuning | Partial | All 7 models + hyperparameters stated; selection by **validation** accuracy (clean, unlike Project 62) — but the 90% test gate suppresses the comparison (C63-1; §14) |
| Internal validation | Partial | 5-fold CV on train only (correct); but single seed 42; no repeated-seed stability in the project; no grouped split; CV "±" is population std (C63-5) |
| Performance measures + uncertainty | Partial | Accuracy/macro-F1/per-class reported; **no CIs in the project** (audit adds them: Phase 5+6 §5.1, §12 here); calibration absent from the project (audit-computed §13) |
| Code / data availability | Partial | Notebook + cached CSVs + split manifest present; no model file in the project folder (model.pkl lives in a separate Flask app); data via Kaggle (public, Apache 2.0); staged `results_summary.csv` mixes published/local CV (C63-14) |
| Limitations disclosed | Partial | REPORT §5.2 discloses the label-noise limitation honestly in intent — but with the wrong 8× number (25, not ~200); §§2/3/4/7/8/10 contain the 28 overreaching sentences catalogued in §17 |

### 8.2 Field-validity half — not met, and mostly not applicable to this design

| Item | Verdict | Evidence |
|---|---|---|
| Reference standard / ground truth | **Absent** | No agronomist/pathologist label, no adjudication; folder labels only (Phase 2 §2) |
| Leaf/plant identity, de-duplication at leaf level | **Partially measurable now** | No leaf/plant IDs; but the Phase 5+6 pHash audit (7 pairs ≤ 4) makes a grouped split possible for the first time (§15); aHash ≤ 5 grouping would collapse the dataset (4,595 pairs) and needs a stricter gate |
| External validation | Absent | No second site, no held-out region, no independent replication (Phase 4 verdict I: Weak) |
| Subgroup / fairness analysis (site, cultivar, season, device) | **Impossible from the data** | No site/cultivar/season/device metadata exists; the only measured subgroups are per-class and lighting tercile (§12) |
| Decision thresholds / field utility / net benefit | Absent | No threshold analysis, no decision curve, no intended-use workflow; correctly, no threshold tuning was applied (standard decision rule) |
| Failure / error analysis | Partial in project; now complete in audit | REPORT §7.2 gives the confusion *figure* and counts, but never names the largest cell (BB → Vert 6) and misidentifies the most-confused pair in §10; this phase supplies the counts (§3) and all seven matrices |
| Explainability | Weak | Handcrafted features are interpretable in principle; no feature-importance ranking, no SHAP/permutation importance, no lesion localisation, no per-model ablation in the project (Phase 4 G: Weak) |
| Intended use, target population, care setting | Contradicted | §4 disclaimer says "not a clinical-grade diagnostic" while §4 item 5 calls the model "the deployable option" for "a field diagnostic tool" (D63-17) |

**Net assessment:** as a *reproducible benchmarking report* the work is above the field's
median (exact counts, disclosed defects, CV discipline, val-based selection, honest demo);
as a *field diagnostic model* it scores near zero on the validity half — which is fine,
because it is not one, provided the final paper says so in the same breath as its
numbers. The standards failure in the current REPORT.md is not the absence of field
validation; it is that §§2/3/4/7/8/10 borrow field-adjacent and absolute language
("leakage-free", "no inflation", "deployable option", "most confused pair", "single
highest-value step") while the validity half is empty.

## 9. Honest scope sentence (for the final paper)

> On the 1,373-image, five-class Cotton Leaf Diseases dataset (field photos from
> Sher-e-Bangla Agricultural University, Dhaka), after removing 224 exact-duplicate files
> (222 MD5 duplicate groups, including 25 groups filed under more than one disease label)
> and splitting the remaining 1,149 images stratified 70/15/15 (seed 42), a 227-feature
> handcrafted colour–texture–shape RandomForest reaches 0.9191 test accuracy (n=173;
> Wilson 95% CI 0.869–0.951) and 0.9203 macro-F1 (bootstrap 95% CI 0.878–0.956), with
> 5-fold cross-validation of 0.9328 ± 0.0254 — the first classical, non-deep-learning
> baseline reported for this dataset, measured against a 0.2775 majority baseline, with
> the honest caveats that the model misses about 1 in 12 images, misses 28% of Bacterial
> Blight (recall 0.7241, n=29), over-predicts Verticillium Wilt by 9 images, scores 3 of
> 3 on a three-image demo, and was selected on the validation set; the labels are
> unverified folder labels with no agronomic ground truth, no leaf identifiers and no
> external validation, and the model is a research baseline for sorting photos, not a
> diagnostic tool.

---

# PART B — PHASE 10: ROBUSTNESS / SENSITIVITY

## 10. Error analysis — summary (detail in §3)

- **Errors are concentrated, not diffuse.** RF test: 14 errors; the top cell
  (BB → Vert 6) is 43% of all errors, and the top 3 cells (BB → Vert 6, BB → Fus 2,
  Fus → Vert 2 / Alt → Vert 2) are 10/14 = 71%. Every model shows the same
  concentration (top pair BB ↔ Vert, 7–11 cross-errors).
- **Errors flow uphill into Verticillium.** 11 of 14 RF errors end in a Verticillium
  prediction; Verticillium is over-predicted by +9 while Bacterial Blight is
  under-predicted by −6. The hard class (BB) loses images to the default class (Vert);
  the easy class (Healthy) neither loses nor absorbs an image.
- **The error structure is model-stable in shape and in pair ranking** (§3.2): the
  hard/easy ordering and the largest pair survive the change of classifier — a warning
  that the BB ↔ Vert confusion is a property of the features and the labels, and that
  REPORT §10's Fusarium-vs-Verticillium pair classifier would target the wrong pair.
- **Two of the 14 errors are not model errors at all** (Alternaria's 2 errors are the
  MD5-proven noise images, §3.3); one more (BB's `bacterial_(162).png`) is a noise image.
  The remaining 11 are genuine model errors on unambiguous labels.
- **What the project never did:** no error review of individual images, no sampled manual
  review of the 25 cross-class duplicate groups, no analysis of whether errors track
  brightness beyond the tercile table (§4 — this phase finds no brightness separation),
  no ablation removing luminance features to test the brightness shortcut (§4), no
  feature-importance ranking to say *which* features drive the BB ↔ Vert confusion.
  The 227-feature model could be partly learning "which lighting this photo was taken
  in" rather than "which symptom" — measured as an opportunity (§4), not yet tested as
  a mechanism, and the observed behaviour (best accuracy on dark images) argues against
  it.

## 11. Label-noise sensitivity and the worst-case bound

### 11.1 The measured effect — what label noise can and cannot do

The only *measured* label-noise mechanism is the 25 cross-class MD5 groups (Phase 2
P2-1): 25 clean-set images carry a label chosen by sorted-path order
(alphabetically-first survivor), i.e. an arbitrary label for those images. The arithmetic:

| Quantity | Value |
|---|---|
| Cross-class groups / clean-set images | 25 / 1,149 = **2.2%** of the clean set |
| Expected survivors in the test set (random 15% draw) | 25 × 173/1,149 = **3.8 images** |
| Actual noise images in the test set | **3** (`alternaria_(35).png`, `alternaria_(97).png`, `bacterial_(162).png`) |
| RF correct on those 3 (vs folder label) | **0 of 3** — RF predicted the duplicate twin's class in all 3 |
| Maximum possible headline effect if all 3 had been counted correct | 3/173 = **1.73 points** |

Two consequences follow. First, REPORT §8's "the real ceiling … is the labels" (O-24)
overstates the mechanism by an order of magnitude in effect size: label noise of this
kind caps the achievable accuracy at 97.8%, not at anything near 0.92 — it cannot
explain an 8.1-point miss rate, and the observed direction is *upward*, not downward
(see §11.2). Second, the *unmeasured* part of label noise (ordinary mislabelling of
non-duplicate images — a leaf filed in the wrong folder with no duplicate to betray it)
is unbounded by this audit: no agronomist ever checked a label, so the true label-error
rate could be larger than 2.2% and this bound does not cover it. The bound below is
therefore a bound on the *measured* mechanism only, stated explicitly.

### 11.2 Worst-case bound (headline) — and a correction to Phase 5+6 §5.7

| Floor | Accuracy | Macro-F1 | Reading |
|---|---|---|---|
| Headline (as measured) | 0.9191 (159/173) | 0.9203 | — |
| Hostile floor (strip all noise-test images RF got right) | **0.9191** (159/173) | **0.9203** | Unchanged — RF got none of the 3 right, so there is nothing spurious to strip |
| Stricter floor (strip all 3 noise-test images regardless) | **0.9353** (159/170) | **0.9372** | **CORRECTED — Phase 5+6 §5.7 printed 0.9017 (156/173) for this row, which is arithmetically wrong: it subtracts 3 from the correct count while keeping n=173, i.e. it assumes the 3 images were counted correct. They were not (0/3). The correct strip removes them from numerator and denominator alike (D63-6).** |
| Opposite reading (twin label is the true label in all 3) | 0.9364 (162/173) | 0.9382 | RF would be right on all 3 — the headline could be 1.7 points *higher*, not lower |

So the coherent worst case for the *measured* label-noise mechanism is: **the headline
cannot be deflated below 0.9191 by this mechanism at all, and the true accuracy lies in
[0.9191, 0.9364] depending on the 3 disputed labels** — the noise is a +0 to +1.7-point
uncertainty, upward-only. The report's framing ("no model can score above the
label-noise ceiling", §5.2 O-16; "the real ceiling … is the labels", §8 O-24) is
backwards: the measured noise is a floor-understatement, not a ceiling. The audit log's
repetition of the 0.9017 "stricter floor" (Phases 5+6 summary and change history) is
corrected by this phase; the 0.9017 figure must not be quoted anywhere in the final
paper. Per-class attribution: Alternaria's 2 test errors are both noise images (its
recall on unambiguous test images would be 24/24 = 1.0000 if the twin labels are true);
Bacterial Blight's 8 errors include exactly 1 noise image, so at most 1/8 of the BB
failure is explained by proven label noise.

### 11.3 What cannot be bounded at all: ordinary mislabelling + the aHash/pHash gap

- **Ordinary mislabelling** (a leaf filed in the wrong folder with no duplicate to betray
  it) is unmeasured and unbounded: no expert review exists. The 25-group bound covers
  the MD5-proven mechanism only.
- **Near-duplicate leakage:** the strict-copy leak is bounded (pHash ≤ 4: 7 pairs, 5 test
  images; unflagged test 0.9167 vs full 0.9191 — impact ≤ ~0.9 points, Phase 5+6 §2.3).
  But under the project's own aHash ≤ 5 rule, 4,595 train–test pairs span the split and
  the aHash rule is too coarse to adjudicate them (161/173 test images flagged, flagged
  subset scores *worse*). The gap between the pHash reading (leak ≈ 0) and the aHash
  reading (leak everywhere) is unresolvable without visual inspection of a sample of the
  spanning pairs (Phase 2 open item 2) — the final paper must state this as an
  unmeasured residual risk, not as a zero, and must not claim "leakage-free" (D63-2).
- **Sensitivity summary table**

| Sensitivity | Measurement | Effect on headline |
|---|---|---|
| Label noise, measured mechanism (25 cross-class groups) | 2.2% of clean set; 3 in test, RF 0/3 right | **Upward-only, +0 to +1.7 pts**; floor 0.9191 / ceiling 0.9364 (acc), 0.9203 / 0.9382 (macro-F1) |
| Label noise, unmeasured mechanism (ordinary mislabelling) | No expert review exists | Unbounded; must be stated as a limitation |
| Near-duplicate leakage, strict (pHash ≤ 4) | 7 train–test pairs, 5 test images | Measured impact ≤ ~0.9 pts (unflagged 0.9167) |
| Near-duplicate leakage, project rule (aHash ≤ 5) | 4,595 train–test pairs span the split | Unadjudicated; visual inspection still needed |
| Lighting tercile (see §12) | Dark–bright gap −4.88 pts (dark *best*) | No lighting penalty observed; brightness shortcut untested as a mechanism |
| Test-selection (see §14) | Val-selection optimism mean +0.67 acc pts (bootstrap) | Small on average; p95 +3.49 pts; gate cost is the suppressed comparison, not the headline |

## 12. Per-class confidence intervals and subgroup analysis

### 12.1 RandomForest per-class CIs (test n=173) — Wilson z=1.96; F1 bootstrap 2,000 resamples, seed 42

| Class | Support | Recall [95% CI] | Precision [95% CI] | F1 [bootstrap 95% CI] |
|---|---|---|---|---|
| Alternaria Leaf Spot | 26 | 0.9231 [0.759, 0.979] | 1.0000 [0.862, 1.000] | 0.9600 [0.895, 1.000] |
| Bacterial Blight | 29 | 0.7241 [0.543, 0.853] | 0.9130 [0.732, 0.976] | 0.8077 [0.667, 0.918] |
| Fusarium Wilt | 48 | 0.9375 [0.832, 0.979] | 0.9574 [0.858, 0.988] | 0.9474 [0.893, 0.989] |
| Healthy Leaf | 26 | 1.0000 [0.871, 1.000] | 1.0000 [0.871, 1.000] | 1.0000 [1.000, 1.000] |
| Verticillium Wilt | 44 | 0.9773 [0.882, 0.996] | 0.8113 [0.686, 0.894] | 0.8866 [0.814, 0.948] |

Reading: on n=26–48, one image is 2.1–3.8 points of recall, and the intervals say so
directly — Bacterial Blight's F1 CI spans 0.25 points (0.667–0.918), and its recall CI
[0.543, 0.853] does not overlap Healthy's [0.871, 1.000] or Verticillium's [0.882,
0.996]: the easy/hard gap is real. But BB [0.543, 0.853] overlaps Alternaria [0.759,
0.979] substantially, so the "second-hardest" ordering of Alternaria vs Bacterial
Blight is established only in point estimates, and Alternaria's interval is inflated by
the 2 noise images (§3.3). Verticillium's precision CI [0.686, 0.894] is the widest
precision interval in the table — the Verticillium over-prediction (§3.1) is real in
direction and unquantified in size beyond this interval.

### 12.2 Recall Wilson 95% CIs, all models (test n=173)

| Model | Alternaria | Bact. Blight | Fusarium | Healthy | Verticillium |
|---|---|---|---|---|---|
| RandomForest | 0.923 [0.759, 0.979] | 0.724 [0.543, 0.853] | 0.938 [0.832, 0.979] | 1.000 [0.871, 1.000] | 0.977 [0.882, 0.996] |
| ExtraTrees | 0.962 [0.811, 0.993] | 0.724 [0.543, 0.853] | 0.938 [0.832, 0.979] | 1.000 [0.871, 1.000] | 0.955 [0.849, 0.987] |
| XGBoost | 0.962 [0.811, 0.993] | 0.724 [0.543, 0.853] | 0.938 [0.832, 0.979] | 0.962 [0.811, 0.993] | 0.955 [0.849, 0.987] |
| HistGradientBoosting | 0.962 [0.811, 0.993] | 0.690 [0.508, 0.827] | 0.938 [0.832, 0.979] | 1.000 [0.871, 1.000] | 0.955 [0.849, 0.987] |
| SVM RBF | 0.962 [0.811, 0.993] | 0.690 [0.508, 0.827] | 0.896 [0.778, 0.955] | 1.000 [0.871, 1.000] | 0.909 [0.788, 0.964] |
| LogisticRegression | 0.962 [0.811, 0.993] | 0.586 [0.407, 0.745] | 0.854 [0.728, 0.928] | 1.000 [0.871, 1.000] | 0.886 [0.760, 0.951] |
| kNN | 1.000 [0.871, 1.000] | 0.448 [0.284, 0.625] | 0.854 [0.728, 0.928] | 0.923 [0.759, 0.979] | 0.909 [0.788, 0.964] |

Reading: every model's BB recall CI sits below every model's Healthy CI — the BB
weakness is not a one-model artefact. But the CIs overlap heavily across models within
a class (e.g. BB: RF [0.543, 0.853] vs LogReg [0.407, 0.745] vs kNN [0.284, 0.625]):
no per-class ranking *between models* is supportable beyond "BB worst, Healthy best"
for every model.

### 12.3 Subgroup analysis — lighting terciles (verified in this phase, from features.csv f225)

Terciles cut on the clean set's brightness (cutpoints 0.6612 / 0.7065). RandomForest
test accuracy by tercile:

| Brightness tercile | n (test) | RF accuracy | BB recall (n) |
|---|---|---|---|
| Dark (< 0.6612) | 66 | **0.9545** (63/66) | 0.7500 (6/8) |
| Normal (0.6612–0.7065) | 54 | 0.8889 (48/54) | 0.6250 (5/8) |
| Bright (> 0.7065) | 53 | 0.9057 (48/53) | 0.7692 (10/13) |
| Gap (dark − bright) | — | **+0.0488 (dark best)** | — |

The test set is darker than the clean set overall (66/173 = 38% dark vs 33% expected),
which slightly favours the model on this draw — a composition note, not a bias: the
dark tercile is the model's best, so the darker test draw flatters the headline by a
fraction of a point, unquantified beyond the tercile table. No demographic, site,
cultivar, season or device subgroup exists in the data (Phase 2 §7), so no subgroup
analysis beyond per-class and lighting is possible. The per-class tables above *are*
the subgroup analysis the data supports.

## 13. Calibration (audit-computed — NOT project output; extended from Phase 5+6 §6)

**Status in the project: missing.** No predicted probabilities are saved, no log-loss,
Brier score, ECE, or reliability diagram exists in either notebook or in REPORT.md. The
numbers below are this phase's audit computation from light-refit probabilities on the
test set (n=173; refits reproduce Phase 5+6 stored test predictions exactly, 6/6).
SVM has no probabilities (`probability=False`) — no calibration is computable for it
without refitting with `probability=True`. ECE-10/log-loss reproduce Phase 5+6 §6 to
< 0.002 (asserted in the script).

| Model | Log-loss | Brier (multiclass) | ECE-10 | ECE-5 | Mean max-prob |
|---|---|---|---|---|---|
| XGBoost | **0.2634** | 0.1342 | **0.0328** | 0.0328 | 0.9370 |
| HistGradientBoosting | 0.3029 | **0.1266** | 0.0688 | — (not refit) | 0.9782 |
| RandomForest | 0.3400 | 0.1574 | 0.1382 | 0.1309 | 0.7882 |
| ExtraTrees | 0.3631 | 0.1657 | 0.1642 | 0.1574 | 0.7617 |
| LogisticRegression | 0.4352 | 0.1996 | 0.0721 | 0.0688 | 0.9243 |
| kNN | 0.9433 | 0.2275 | 0.0312 | 0.0312 | 0.8266 |
| SVM | — (no probabilities) | — | — | — | — |

Reference point: chance log-loss ln 5 = 1.609; every probability model beats chance
comfortably. XGBoost is the best-calibrated model (lowest log-loss and ECE) despite
ranking 3rd–4th on accuracy — calibration and accuracy disagree about which model is
"best", which is itself a reason the paper should report both.

Reliability detail — RandomForest, 10 bins (n per bin shown, so the reader sees n=173
can barely support 10 bins):

| Bin (confidence) | n | Mean conf | Accuracy | Gap (conf − acc) |
|---|---|---|---|---|
| [0.3, 0.4] | 5 | 0.3660 | 0.4000 | −0.0340 |
| [0.4, 0.5] | 8 | 0.4542 | 0.3750 | +0.0792 |
| [0.5, 0.6] | 20 | 0.5543 | 0.9000 | **−0.3457** |
| [0.6, 0.7] | 22 | 0.6524 | 0.9091 | **−0.2567** |
| [0.7, 0.8] | 21 | 0.7681 | 0.9524 | −0.1843 |
| [0.8, 0.9] | 35 | 0.8617 | 1.0000 | −0.1383 |
| [0.9, 1.0] | 62 | 0.9542 | 0.9839 | −0.0297 |

(Bins below 0.3 are empty.) Reading: RF is **systematically under-confident** in every
populated bin above 0.5 — its accuracy exceeds its confidence by 0.14–0.35 points in the
middle bins. The ECE of 0.1382 is an under-confidence penalty, not an over-confidence
one: the model is right far more often than it thinks it is. The top bin (62/173 test
images, 36%) is nearly calibrated (conf 0.954 vs acc 0.984). The 5-bin version is the
honest one (ECE-5 0.1309 vs ECE-10 0.1382 — the ECE itself is nearly binning-independent
here, unlike Project 62): [0.2, 0.4] n=5, conf 0.366 vs acc 0.400; [0.4, 0.6] n=28,
conf 0.526 vs acc 0.750; [0.6, 0.8] n=43, conf 0.709 vs acc 0.930; [0.8, 1.0] n=97,
conf 0.921 vs acc 0.990. On 5 bins RF looks under-confident throughout — but that
verdict rests on 173 images, and the middle bins still hold only 28–43 images each.

XGBoost's reliability is the mirror image: its top bin holds 144/173 test images (83%)
at mean confidence 0.9857 vs accuracy 0.9792 — essentially perfectly calibrated at the
top — but its one populated middle bin ([0.8, 0.9], n=12) is over-confident (conf
0.8652 vs acc 0.5833). LogReg's top bin holds 139/173 (conf 0.9877 vs acc 0.9496 —
slightly over-confident) while its middle bins are erratic on n ≤ 9. kNN's ECE (0.0312)
looks good but its log-loss (0.9433) is by far the worst — its probabilities come from
5 neighbours, so they take only 4 distinct values (0.4/0.6/0.8/1.0) and the ECE bins
hide the miscalibration. Do not quote kNN's ECE without its log-loss.

Per-class calibration (one-vs-rest Brier / mean P(true class) / recall) — RF:

| Class | OvR Brier | Mean P(true) | Recall | Reading |
|---|---|---|---|---|
| Alternaria Leaf Spot | 0.0169 | 0.7992 | 0.9231 | Well-calibrated; confident and right |
| Bacterial Blight | **0.0600** | **0.5037** | 0.7241 | **Worst-calibrated: least sure exactly where it is weakest** |
| Fusarium Wilt | 0.0303 | 0.8374 | 0.9375 | Good |
| Healthy Leaf | 0.0047 | 0.8810 | 1.0000 | Best-calibrated; confident and right |
| Verticillium Wilt | 0.0455 | 0.7696 | 0.9773 | Middling; high recall, moderate confidence |

Bacterial Blight is the worst-calibrated class for **every** probability model (ovr
Brier 0.058–0.081; LogReg BB mean P(true) 0.599 vs recall 0.586 is the best-matched of
the six). The model is least sure exactly where it fails most — which is the honest
behaviour for a hard class, and the reason no probability from this model should be
presented as a diagnostic confidence. No full-data calibration beyond this test set is
computable (no other predictions on disk). The final paper must not claim calibrated
probabilities; nothing in the project supports it.

## 14. Test-selection effect — quantified

### 14.1 What happened

Full notebook cell 33 selects by **validation** accuracy
(`res_df.sort_values("val_acc")`, `best_key = res_df.iloc[0]` — "best model by val
accuracy: RandomForest … 0.9535"). The final 34-cell notebook asserts that winner but
**inherits** a val-selected winner, not a test-selected one. The test set is touched
once for the kept model (full notebook cell 36 / original cell 30) and once for the
leakage demo. This is the opposite of Project 62's failure (selection by test, FAIL):
here check 1 is a PASS with a gate caveat (Phase 5+6 §8). What remains to quantify is
(a) how optimistic the *validation* estimate itself is, since the max over 7 models was
taken on n=172; (b) what the 90% test gate cost; and (c) the winner's-curse bound had
selection been by test.

### 14.2 Bootstrap estimate of the val-selection optimism (this phase)

Method: light refits of the 6 cheap models (HGB excluded on cost — its val accuracy
0.9477 is below RF's 0.9535, so it could only rarely be selected and its exclusion
slightly *understates* the optimism); 2,000 bootstrap resamples of the val set (seed
7); in each resample, select the best model by bootstrap val accuracy; optimism = the
selected model's score on the bootstrap resample minus the same model's score on the
*original* val set.

| Quantity | Value |
|---|---|
| Val-selection optimism, mean | **+0.67 points** |
| Val-selection optimism, median / p95 / max | +0.58 / **+3.49** / +5.81 points |
| RF selected on val resamples | **71.8%** (ET 11.8%, XGB 15.7%, SVM 0.7%, LogReg/kNN 0%) |
| Selected-model val acc minus its test acc, mean / p95 | +3.87 / +6.35 points |
| RF val acc 0.9535, bootstrap 95% CI (val n=172) | [0.9186, 0.9826] — the test score 0.9191 sits at the very bottom edge |
| RF val − test gap (observed) | +3.44 points |

Reading: selecting the max over 6–7 models on a 172-image val set inflates the val
estimate by +0.67 points on average, and by more than +3.49 points in 5% of bootstrap
worlds. The val number 0.9535 is therefore an optimistic estimate of the selected
model, and the test number 0.9191 — measured once, on untouched data, for a model
selected without looking at it — is the unbiased estimate. The +3.44-point val−test gap
is consistent with val noise + selection, not with test optimism: the winner's
test−CV gap is −1.12 points (test *below* CV), so there is no test-optimism signature
to explain away.

### 14.3 What the 90% test gate cost (the real selection effect)

The gate (REPORT §5.4/§7.1: kept models must clear 90% on the held-out test) is what
kept the other models' test scores unknown in the project. The audit's test evaluation
shows what it suppressed:

| Model | Val acc | Clears 90% on val? | Test acc (audit) | Clears 90% on test? |
|---|---|---|---|---|
| RandomForest | 0.9535 | Yes | 0.9191 | Yes |
| ExtraTrees | 0.9419 | Yes | **0.9191** | **Yes — suppressed** |
| XGBoost | 0.9419 | Yes | **0.9133** | **Yes — suppressed** |
| HistGradientBoosting | 0.9477 | Yes | **0.9133** | **Yes — suppressed** |
| SVM RBF | 0.9128 | Yes | 0.8902 | No |
| LogisticRegression | 0.8605 | No | 0.8555 | No |
| kNN | 0.8547 | No | 0.8324 | No |

**Four models clear 90% on test, not one.** The gate did not change *which* model was
kept (val already crowned RF, and test would crown RF tied with ET) — but it did
suppress the comparison, and REPORT's "the only model with a verified 90%+ held-out
test accuracy" (§5.4/§7.1) is an artefact of the gate, not a property of the models
(C63-1). The honest correction (Phase 12) is to test-evaluate all seven models in the
final notebook (done here as audit measurement) and drop the test-gate framing.

### 14.4 Winner's curse, had selection been by test (Phase 5+6 §5.6, restated)

Bootstrap winner's-curse estimate (2,000 resamples of the test set, 7 models):
expected max test accuracy 0.9259 vs expected RF test accuracy 0.9183 — **expected
optimism had selection been by test is +0.76 points**. But selection was by val, not
test, so 0.76 points is an upper bound on a bias that mostly does not apply. In 54.75%
of bootstrap resamples some *other* model beats RF on test — a coin flip. The RF win
is not robust to resampling the test set; the leading group (RF/ET/XGB/HGB) is.

### 14.5 What the flaw costs the paper

The paper *can* present 0.9191 / 0.9203 as unbiased estimates of the val-selected
model's performance — the test set was not used for selection, and the test−CV gap is
negative. What it cannot present is (a) 0.9535 as an unbiased estimate of anything
(val-selection optimism mean +0.67, p95 +3.49); (b) "RandomForest is the best model" as
an established result (ET ties it; McNemar p = 1.00; P(other beats RF) = 0.5475); or
(c) "only RandomForest clears 90% on test" (three other models do). The fix is the
design in §15.

## 15. Validation-split / nested-CV design (NOT executed — design only)

A design that would fix the test-gate suppression (C63-1/D63-5), the ungrouped split
(C63-2), the missing deep comparator (C63-3), the unmeasurable leakage demo (C63-4)
and the brightness-shortcut question (D63-10) together. Nothing below was run; it is
specified here for Phase 12.

**Precondition (must happen first): the pHash grouping is now possible.** Phase 5+6
saved the perceptual hashes of all 1,149 clean originals
(`phase5_6_hashes.npz`); run pHash (and dHash) grouping over them once, with transitive
closure at Hamming ≤ 4, and report the group-size distribution, the largest group, and
the share of images in groups of size > 1. The 25 cross-class MD5 groups are
expert-reviewed or dropped *before* grouping (Phase 12; the highest-value data fix at
only 25 images). aHash ≤ 5 is a **sensitivity rule only, not a grouping rule**: its
4,595 train–test pairs would collapse most of the dataset into mega-groups under
transitive closure (161/173 test images flagged), so it cannot group the split as-is —
it needs a stricter gate (e.g. aHash ≤ 2, or aHash ≤ 5 *and* pHash ≤ 8, or visual
adjudication of a sample) before it can be used for grouping.

**Design — nested group-aware CV with a locked holdout:**

1. **Grouping (once):** group the clean set by pHash Hamming ≤ 4 (transitive closure;
   cap group size by visual inspection of mega-groups; report the largest group and the
   share of images in groups of size > 1). Cross-label pHash pairs (5 of 20 at ≤ 8) are
   expert-adjudicated or dropped — never resolved by filename order.
2. **Outer split (once per seed, seeds 42, 43, 44):** group-aware stratified split of the
   clean set into development (80%) and locked holdout (20%), stratified by class
   *within* the group constraint (use iterative group-stratified assignment; report the
   per-class shares and reject the draw if any class's holdout share differs from its
   overall share by > 3 points — this is the composition check the current split never
   had). The holdout is touched exactly once, at the end, for the selected model only.
3. **Inner loop (model selection, development set only):** 5-fold group-aware CV (same
   grouping) over the development set; all seven models plus a mandatory deep comparator
   (EfficientNetB0 fine-tuned, as in the KAN paper — the comparator is mandatory, C63-3,
   and it is what decomposes the 0.9191-vs-0.9535 gap into model gap vs protocol gap);
   select by inner-CV macro-F1 (primary) with accuracy as secondary. The scaler goes
   inside a `Pipeline` in every fold (fixes C-06). Report per-fold scores and the sample
   std (fixes C63-5).
4. **Brightness handling (inside the inner loop):** add one arm with illumination
   normalisation (per-image luminance standardisation before feature extraction, or
   dropping the luminance-correlated features f225/f226) and report the dark-tercile
   accuracy with and without it — this tests the §4 shortcut hypothesis directly instead
   of asserting it.
5. **Leakage-demo redesign (paired design, same training size in both arms):** arm A adds
   *verified* copies of holdout leaves only (pHash ≤ 4, folder-class labels) to training;
   arm B adds the *same number* of class-matched verified non-copies (pHash > 8 from any
   holdout leaf). The difference A − B isolates leakage from the more-training-data
   benefit, because both arms add the same number of correctly-labelled in-distribution
   images. Retire both the −1.73 and +1.16 figures as leakage measurements (C63-4).
6. **Outer evaluation:** refit the selected model on the full development set; evaluate
   *once* on the locked holdout. Report macro-F1 (primary), accuracy, per-class F1 with
   bootstrap CIs, the lighting-tercile table, and audit-computed calibration (Brier /
   log-loss / ECE from a `CalibratedClassifierCV` wrapper, with a 5-bin reliability
   diagram — n=173 cannot support 10 bins, §13). The quality gate (macro-F1 ≥ 0.90,
   restated from the current accuracy gate) is evaluated on the holdout only, and all
   seven models are test-evaluated and reported — no test gate suppresses any model.
7. **Stability:** repeat steps 2–6 with seeds 43 and 44 (three outer draws total); report
   the mean, SD and range of holdout macro-F1 across seeds *for every model*, not just
   the winner — this measures the split-draw variance that no current number captures,
   and it decides whether RF or ET is kept. Expected cost: ~3× the current compute
   (feature extraction is cached; classical training is seconds; the deep comparator
   dominates; HGB is the slowest classical model and may be run once per seed).
8. **Reporting rule:** the holdout numbers are reported once, with their seed; the
   inner-CV numbers are the selection evidence; the two are never mixed. Every number is
   labelled with its data scale and its split in the same table.

**What this design does not fix:** label noise beyond the 25 groups (needs the
agronomist review, §2.4 item 1); same-leaf leakage if the hash grouping misses true
near-duplicates (no IDs — unfixable from this data, must be stated as a limitation);
the single-site scope (needs a second collection, §2.4 items 3–4).

## 16. Open items (Phases 9+10; D63-* are new, others carried)

| # | Item | Owner phase |
|---|---|---|
| D63-1 | **Major — REPORT.md §10 item 3 names Fusarium-vs-Verticillium "the most confused pair"** — wrong; the most-confused pair is Bacterial Blight ↔ Verticillium Wilt (7 cross-errors vs 2), and the largest cell BB → Vert 6 is never named in §7.3. Rewrite §§7.3/10 from the matrix (see §17, O-28). | Phase 12 / 22 |
| D63-2 | **Major — "leakage-free" in the title and §§2/3/4** while 4,595 aHash ≤ 5 pairs span the split (C63-2). Narrow to "duplicate-audited, originals-only" everywhere; the absolute claim must go. | Phase 12 / 22 |
| D63-3 | **Major — the −1.73 "no inflation" figure quoted as a measurement** in §§2/4/5.6/7.6; corrected demo gives +1.16 and neither isolates leakage (C63-4). Retire both figures; run the §15 paired-design demo. | Phase 12 |
| D63-4 | **Major — "~200 / most cross-class" label-noise claim (8× wrong; 25)** in §§2/5.2/6.1/8/10; the ceiling argument is backwards — noise moves the headline only upward, 0.9191 → 0.9364 (§11). Correct every occurrence; rewrite the ceiling discussion. | Phase 12 / 22 |
| D63-5 | **Major — "only RF clears 90% on test" (§§5.4/7.1)** false after audit test evaluation (ET ties, XGB/HGB clear 90%). Test-evaluate all seven models in the final notebook and drop the test-gate framing. | Phase 12 |
| D63-6 | **Major — Phase 5+6's "stricter floor 0.9017" is arithmetically wrong** (correct strip 0.9353 acc / 0.9372 macro-F1). Correct the audit log's Phases 5+6 summary and change history; never quote 0.9017 in the final paper. | Phase 12 (log correction) |
| D63-7 | Minor — "two best-recalled classes" (§9) wrong: Fusarium 0.9375 is third (Verticillium 0.9773 second). Correct to "the best- and third-best-recalled classes". | Phase 12 / 22 |
| D63-8 | Minor — "strongest result is Alternaria" (§2) wrong: Healthy 1.0000 and Verticillium 0.9773 recall higher; Alternaria is third, and its 2 errors are both noise images. | Phase 12 / 22 |
| D63-9 | Minor — "largest per-class improvement" (§4 item 4) cherry-picks Alternaria (+18.24 vs KAN) while omitting Bacterial Blight (−21.71 vs KAN). Present the full per-class comparison or drop the claim. | Phase 12 / 22 |
| D63-10 | Minor — brightness is class-correlated (tercile rule 0.389/0.422 vs majority 0.278; P(Vert\|dark) 1.78×, P(Healthy\|normal) 1.95×) with no luminance ablation run — mechanism untested. Run the §15 brightness arm. | Phase 12 |
| D63-11 | Minor — per-class CIs (§12) and audit calibration (§13) should be folded into the final notebook/report, attributed as audit-computed until the notebook produces them itself. | Phase 12 |
| D63-12 | Minor — "first measured answer" (§4 item 3) and "quantifies exactly how leaky" (§4 item 2) overstate a confounded demo and a lower-bound hash audit (43.34% is a lower bound — rotation scrambles aHash, Phase 2 P2-2). | Phase 12 / 22 |
| D63-13 | Minor — ref. 4 notebooks F1 up to 0.98 (§3/§11) not verified (Phase 4) — the 0.98 figures are papers on other datasets. Needs the live-browser Code-tab check or removal. | Phase 12 / 22 |
| D63-14 | Minor — "price of a classical model" gap (§8) cannot be decomposed without a deep comparator on the clean split (C63-3); no ranking vs 93.71%/95.35% is valid without a common test set. | Phase 12 |
| D63-15 | Info — demo 3/3, Wilson CI [0.44, 1.00] — anecdote, correctly not headlined; record for traceability. | Phase 12 |
| D63-16 | Info — green-fraction single-feature rule recalls Alternaria at 0.962 (precision 0.556) — Alternaria separability is largely a colour-fraction effect; RF adds precision (1.0000). Worth one sentence in the final paper's feature discussion. | Phase 22 |
| D63-17 | Info — "field diagnostic tool … deployable option" (§4 item 5) contradicts the report's own §4 disclaimer ("not a clinical-grade diagnostic"). Remove the diagnostic framing. | Phase 12 / 22 |
| D63-18 | Info — KAN/MV-HPTNetV2 Alternaria weakness does not replicate (all 7 classical models recall Alternaria ≥ 0.9231) — indicative only; plausible mechanism is the Alternaria ↔ Verticillium duplicate cleaning (hypothesis, §3.3). Testable in Phase 12 by re-scoring against cleaned labels. | Phase 12 |
| OI-19 | Carried: deep comparator on the exact clean split (single most important missing experiment, C63-3); grouped split by pHash ≤ 4 (§15); visual inspection of a sample of orig–orig near-duplicate pairs spanning splits (Phase 2 open item 2); expert relabelling/quarantine of the 25 cross-class groups (Phase 2 open item 4); agronomist review of the 8 BB test errors (§3.4); EDA recomputed on the clean 1,149 + imbalance-ratio note (Phase 2 open items 5–6); licence notice + dataset citation in the repo (Phase 2 open item 6). | Phase 12 |

## 17. Overreaching sentences in REPORT.md — quoted verbatim with section numbers

Method: every sentence below was read in the on-disk `github/REPORT.md` and is quoted
exactly; the "why it overreaches" column cites the phase record that disproves or
qualifies it. README.md repeats four of these (the "~200" claim, the −1.73 claim, the
"Leakage-free by design" heading, and "the two best-recalled classes") — listed in the
short table after O-28, not double-counted. **28 sentences.**

| # | REPORT.md location | Verbatim sentence | Why it overreaches | Corrected wording |
|---|---|---|---|---|
| O-1 | §1 Title | "Cotton Leaf Disease Classification with Handcrafted Features and a Leakage-Free Evaluation on Original Field Photos Only" | "Leakage-Free" as an absolute: 4,595 aHash ≤ 5 pairs span the split (Phase 2 P2-3, C63-2); the strict-copy leak (pHash ≤ 4: 7 pairs) is small but the absolute is unclaimable. | "Cotton Leaf Disease Classification with Handcrafted Features and a Duplicate-Audited Evaluation on Original Field Photos Only" |
| O-2 | §2 Abstract | "accuracy falls to 0.9017, an inflation of −1.73 points — no inflation, the augmented copies add noise rather than signal." | The −1.73 is an artefact of ~73% mislabelled copies (Phase 3 C-03); the corrected demo gives +1.16, and neither number isolates leakage (C63-4). "Add noise rather than signal" is an interpretation of a confounded demo. | "A controlled leakage demonstration adds the 1,110 augmented copies of test leaves to training and re-tests (see §5.6 for why neither the published −1.73 nor the corrected +1.16 isolates leakage)." |
| O-3 | §2 Abstract | "The strongest result is Alternaria Leaf Spot (recall 0.9231), against 0.7407 reported for the same class by the published hybrid CNN-KAN model (indicative only — test sets differ)." | "Strongest result" is false: Healthy Leaf recalls 1.0000 and Verticillium Wilt 0.9773 — Alternaria is third. The KAN comparison is correctly hedged, but the superlative is wrong on the report's own table. | "Alternaria Leaf Spot is recalled at 0.9231, against 0.7407 reported for the same class by the published hybrid CNN-KAN model (indicative only — test sets differ); Healthy Leaf (1.0000) and Verticillium Wilt (0.9773) recall higher." |
| O-4 | §2 Abstract | "most duplicate groups are cross-class, so about 200 clean-set images carry an alphabetically-first label that may not be the true label." | Wrong by 8×: only 25 of 222 groups are cross-class; only 25 clean images (2.2%) carry an arbitrary label (Phase 2 P2-1). | "25 of the 222 duplicate groups are cross-class, so 25 clean-set images (2.2%) carry an alphabetically-first label that may not be the true label." |
| O-5 | §2 Abstract | "The work's contribution is the first classical, leakage-free benchmark on this dataset, not a new accuracy record — the published deep-learning bar is 95.35%." | "First classical" stands (Phase 4); "leakage-free" does not (C63-2). The compound phrase smuggles the unproven absolute inside a true first. | "The work's contribution is the first classical, duplicate-audited benchmark on this dataset, not a new accuracy record — the published deep-learning bar is 95.35%." |
| O-6 | §3 Gap 1 | "No leakage-free evaluation exists." | False as written: both published deep papers trained on originals only (Phase 4 §3); what does not exist is a *duplicate-audited* leakage-free evaluation. The project's own evaluation is not leakage-free under its own rule either. | "No duplicate-audited, leakage-free evaluation exists: the two published originals-only evaluations use random splits on un-cleaned originals." |
| O-7 | §3 Gap intro | "the public notebooks on this dataset report F1 scores up to 0.98 while evaluating on the full image set — including the augmented images, which are near-duplicates of the originals." | NOT VERIFIED (Phase 4): no such notebook was found; the only notebook on this dataset is this project itself. The 0.98 F1 figures are papers on OTHER datasets. | Delete until the Kaggle Code-tab check (Phase 4 open item 1) verifies a notebook; the 0.98 figures are papers on other datasets, not notebooks on this one. |
| O-8 | §3 Gap 4 | "No one has reported the duplicate-label problem. The same image file appears under two disease labels, which caps what any model can honestly score — and no published number accounts for it." | "Caps what any model can honestly score": with 25 images (2.2%) the cap is 97.8%, and the observed effect is upward-only (§11.2). The first clause is true; the ceiling clause overstates the mechanism 8×. | "No one has reported the duplicate-label problem. The same image file appears under two disease labels in 25 of 222 duplicate groups (2.2% of the clean set) — a small, upward-only uncertainty on the headline, not a binding ceiling." |
| O-9 | §3 Gap, closing | "This work fills all four: an originals-only, leakage-free split; the first classical model on the dataset; a measured augmentation-inflation check; and a disclosed label-noise audit." | "Fills all four" inherits O-6 (no leakage-free split under the project's own rule) and O-11 (the "measured" check does not measure inflation). Two of the four fillings are overstated. | "This work addresses all four: an originals-only, duplicate-audited split; the first classical model on the dataset; a controlled augmentation demonstration (see §5.6 for its limits); and a disclosed label-noise audit." |
| O-10 | §4 Innovation 2 | "First leakage-free evaluation. Training uses originals only, after an aHash audit that quantifies exactly how leaky the augmented set is (2,151 of 4,963 augmented images within Hamming distance 5 of an original; 4,669 within distance 10; median minimum distance 6.0)." | Two overreaches: "First leakage-free evaluation" (see O-6) and "quantifies exactly how leaky" — 43.34% is a *lower bound*, not exact: geometric augmentation scrambles the hash (rot90 median 14 bits, Phase 2 P2-2). | "First duplicate-audited evaluation. Training uses originals only, after an aHash audit that finds at least 2,151 of 4,963 augmented images (43.34%) within Hamming distance 5 of an original — a lower bound on the true near-duplicate rate." |
| O-11 | §4 Innovation 3 | "Augmentation-inflation measurement. Instead of asserting leakage, the notebook demonstrates it: the 1,110 augmented copies of test leaves are added to training and the model is re-tested. The result is −1.73 points — the augmented copies hurt, they do not inflate. This is the first measured answer to whether the augmented set helps." | "Demonstrates it" and "the result is −1.73 points" are both wrong: the demo's labels were ~73% wrong (Phase 3 C-03); the corrected demo gives +1.16, and neither isolates leakage (C63-4). The "first measured answer" stands only if the measurement were valid — it is confounded. | "Augmentation demonstration. The notebook adds the 1,110 augmented copies of test leaves to training and re-tests; the published −1.73-point result is an artefact of mislabelled copies (corrected: +1.16), and neither figure isolates leakage from the more-training-data benefit (see §5.6)." |
| O-12 | §4 Innovation 4 | "Alternaria focus. Alternaria Leaf Spot is the weakest class in the published hybrid CNN-KAN work (recall 0.7407). The classical model recalls it at 0.9231 — the largest per-class improvement over published work in this report (indicative only; the test sets differ, so this is not a head-to-head claim)." | "Largest per-class improvement" is arithmetically true (+18.24) but cherry-picked: Bacterial Blight is 21.71 points *worse* than KAN (0.7241 vs 0.9412), Fusarium 6.25 worse — the full per-class comparison is one win, two losses, one tie. | "Alternaria Leaf Spot is the weakest class in the published hybrid CNN-KAN work (recall 0.7407). The classical model recalls it at 0.9231 (indicative only; test sets differ) — its one large per-class gain over the KAN paper, against a 21.71-point loss on Bacterial Blight (0.7241 vs 0.9412)." |
| O-13 | §4 Innovation 5 | "Lightweight field model. A RandomForest on 227 handcrafted features runs on CPU in seconds at prediction time, against deep models with millions of parameters. For a field diagnostic tool in a low-resource setting, that is the deployable option." | "Field diagnostic tool" / "deployable option" is diagnostic framing for a model with no agronomist validation, no field trial, and Bacterial Blight recall 0.7241 (Phase 4 verdict J: diagnostic None) — and it contradicts the same section's disclaimer ("not a clinical-grade diagnostic"). | "Lightweight research model. A RandomForest on 227 handcrafted features runs on CPU in seconds at prediction time, against deep models with millions of parameters — a usable classical baseline for low-resource settings, not a diagnostic tool." |
| O-14 | §5.2 Disclosed limitation | "Most of those groups are CROSS-CLASS: the same image file appears under two different disease labels — for example, one file is labelled Alternaria Leaf Spot and the identical file is labelled Verticillium Wilt." | False: only 25 of 222 groups are cross-class (Phase 2 P2-1). The example is real (one verified group) but the quantifier "most" is wrong. | "25 of those groups are CROSS-CLASS: the same image file appears under two different disease labels — for example, one file is labelled Alternaria Leaf Spot and the identical file is labelled Verticillium Wilt." |
| O-15 | §5.2 Disclosed limitation | "About 200 images in the clean set of 1,149 therefore carry a label that may not be the true label." | Wrong by 8×: 25 images (Phase 2 P2-1). Same error as O-4, in the section the report tells the reader to read first. | "25 images in the clean set of 1,149 therefore carry a label that may not be the true label." |
| O-16 | §5.2 Disclosed limitation | "The headline test accuracy of 0.9191 is honest as measured on the dataset as-is, but no model can score above the label-noise ceiling on this data, and the per-class recalls — especially Bacterial Blight at 0.7241 — partly reflect label noise, not model error." | "No model can score above the label-noise ceiling": the ceiling is 97.8% (25 images), and the observed direction is upward (§11.2) — the headline is understated, not capped, by the noise. "Partly reflect label noise" is true for BB only in the proportion 1/8 (§3.4); the sentence implies more. | "The headline test accuracy of 0.9191 is honest as measured on the dataset as-is. The 25 arbitrarily-labelled images are a +0 to +1.7-point upward-only uncertainty on it; of Bacterial Blight's 8 test errors, 1 is a proven noise image and 7 are model errors." |
| O-17 | §5.4 Models and selection | "The final notebook keeps only RandomForest — the only model with a verified 90%+ held-out test accuracy." | False once the other models are test-evaluated: ExtraTrees ties RF at 0.9191 and XGBoost/HistGradientBoosting clear 90% (audit-computed, Phase 5+6 §1.1; C63-1). "Only" is an artefact of the 90% test gate. | "The final notebook keeps only RandomForest — the model with the highest validation accuracy (0.9535). Three other models also clear 90% on test when evaluated (ExtraTrees 0.9191, XGBoost 0.9133, HistGradientBoosting 0.9133; audit-computed)." |
| O-18 | §5.6 Leakage demonstration | "The 0.9017 it scores is reported only to measure inflation (−1.73 points); it is never presented as a model result." | The −1.73 does not measure inflation (C63-4): the demo's labels were ~73% wrong, and the corrected figure is +1.16. "Reported only to measure inflation" claims a measurement the demo cannot make. | "The 0.9017 it scores is reported only as the leakage demonstration's output; it does not measure inflation (the demo's copy labels were ~73% wrong — see Phase 3 C-03 — and the corrected figure is +1.16)." |
| O-19 | §6.1 Noise audit table | "Duplicate groups that are cross-class | most of the 222 (see Section 5.2)" | False: 25 of 222 (Phase 2 P2-1). Same error as O-14, in the "exact counts" table. | "Duplicate groups that are cross-class | 25 of 222 (see Section 5.2)" |
| O-20 | §7.1 Model comparison | "Only RandomForest was test-evaluated, because it was the only model the project keeps under its rule (kept models must clear 90% on the held-out test)." | Circular: the rule keeps only models that clear 90% on test, but only RF was test-evaluated, so the rule could never have kept any other model. The sentence presents a selection rule as if it had been applied to all models. | "Only RandomForest was test-evaluated, because the final notebook applies a 90%-on-test keep rule to a model that was never test-evaluated for the other six — so their test scores were unknown until this audit (see §14.3)." |
| O-21 | §7.6 Augmentation-inflation check | "The augmented copies of test leaves do not inflate the score — they lower it by 1.73 points." | False as a leakage measurement (C63-4; corrected +1.16). The direction itself reverses when the copy labels are fixed. | "The published leakage demonstration reports −1.73 points; with corrected copy labels the same demonstration reports +1.16, and neither figure isolates leakage (see §5.6)." |
| O-22 | §7.6 Augmentation-inflation check | "The augmented set is not just leaky, it is noisy: its copies carry the same label noise as the originals (Section 5.2) plus augmentation artefacts, so adding them hurts." | "So adding them hurts" is contradicted by the corrected run: with correct labels, adding the copies *raises* accuracy to 0.9306 (+1.16). The "noisy" explanation was an interpretation of a mislabelled demo. | "The augmented set's copies carry the same label noise as the originals (Section 5.2) plus augmentation artefacts; whether adding them helps or hurts cannot be read off this demonstration, which confounds leakage with more training data." |
| O-23 | §8 Validation, honest-ceiling discussion | "That gap is the price of a classical model — and it is close enough to be useful: the classical model needs no GPU, trains in seconds, and its features are interpretable." | "The price of a classical model" presents the 3.44-point gap vs 95.35% as a model gap, but the gap cannot be decomposed into model gap vs protocol gap without a deep comparator on the clean split (C63-3) — no ranking vs 93.71%/95.35% is valid without a common test set (Phase 4 banned claims 5, 7). | "That gap is partly model and partly protocol — the published deep scores were measured on un-cleaned random splits, so the gap cannot be decomposed without a deep comparator on this split (see §10 item 4)." |
| O-24 | §8 Validation, honest-ceiling discussion | "The real ceiling on this dataset is not the model, it is the labels: with about 200 of 1,149 clean images carrying an alphabetically-first label (Section 5.2), a perfect model would still disagree with the given labels on those images." | Two errors: "~200" is 25 (Phase 2 P2-1), and "the real ceiling … is the labels" is backwards — the noise moves the headline only upward, +0 to +1.7 points (§11.2); the ceiling is 97.8%, not ~0.92. | "The label noise is a small, upward-only uncertainty on the headline: 25 of 1,149 clean images (2.2%) carry an alphabetically-first label, so a perfect model would disagree with the given labels on at most those images — the headline could be up to 1.7 points higher, not lower." |
| O-25 | §8 Validation, honest-ceiling discussion | "Relabelling the cross-class duplicate groups is the single highest-value next step, worth more than any model change." | "Single highest-value" is asserted without measurement and inflated 8× by the ~200 error: relabelling 25 images moves the headline by at most +1.7 points, while a deep comparator or a grouped split addresses larger unknowns (C63-3, C63-2). | "Relabelling the 25 cross-class duplicate groups is a cheap, high-value data fix (worth up to +1.7 points); the larger unknowns — the deep comparator and the grouped split — are the higher-value experiments." |
| O-26 | §9 Final Prediction Demo + Verdict | "It is above the full-test accuracy (0.9191) because the first three test rows are Fusarium Wilt and Healthy Leaf — the two best-recalled classes." | "The two best-recalled classes" is wrong: Fusarium Wilt recall 0.9375 is third-best (Verticillium Wilt 0.9773 is second, Healthy Leaf 1.0000 first). | "It is above the full-test accuracy (0.9191) because the first three test rows are Fusarium Wilt and Healthy Leaf — the best- and third-best-recalled classes." |
| O-27 | §10 Future Plan, item 1 | "Expert relabelling of the ~222 cross-class duplicate groups — the highest-value step; it raises the label ceiling for every model, including the published deep ones." | "~222 cross-class duplicate groups" is wrong: 25 groups (Phase 2 P2-1). "Highest-value step" inherits O-25's overstatement. | "Expert relabelling of the 25 cross-class duplicate groups — a cheap data fix; it raises the label ceiling for every model, including the published deep ones." |
| O-28 | §10 Future Plan, item 3 | "Bacterial Blight focus: lesion-localised features (spot colour and shape inside the leaf mask) for the weakest class (recall 0.7241), and a Fusarium-vs-Verticillium wilt-pair classifier for the most confused pair." | "The most confused pair" is wrong: Fusarium ↔ Verticillium has 2 cross-errors; the most-confused pair is Bacterial Blight ↔ Verticillium Wilt with 7 (§3.1). The plan would build the wrong classifier. | "Bacterial Blight focus: lesion-localised features (spot colour and shape inside the leaf mask) for the weakest class (recall 0.7241), and a Bacterial-Blight-vs-Verticillium pair classifier for the most confused pair (7 cross-errors)." |

**Count: 28 overreaching sentences quoted verbatim.** Of these, 6 are "~200 / most
cross-class" sentences (O-4, O-14, O-15, O-19, O-24, O-27 — the largest cluster is the
label-noise cluster, 9 sentences counting the ceiling-argument sentences O-8, O-16 and
O-25), 5 are "leakage-free" sentences (O-1, O-5, O-6, O-9, O-10), 5 are "−1.73 / no
inflation" sentences (O-2, O-11, O-18, O-21, O-22), 2 are "only RF clears 90%"
sentences (O-17, O-20), 2 are per-class superlative errors (O-3, O-26), and the rest are
the ceiling argument (O-8, O-16, O-25), cherry-picking (O-12), diagnostic framing
(O-13), the unverified notebook claim (O-7), the undecomposable gap (O-23), and the
wrong most-confused pair (O-28). The abstract alone contains 4 (O-2, O-3, O-4, O-5).
Every one needs rewriting in Phase 12/22 — O-28 in particular cannot be fixed by
deleting a word, because the report's future plan names the wrong pair, and O-24/O-16
cannot be fixed by correcting "~200" to "25" alone, because the ceiling argument itself
is backwards.

README.md repeats (not double-counted — same claims, same corrections apply):
| README.md location | Sentence |
|---|---|
| "Limitation you must know" | "About 200 images in the clean set of 1,149 therefore carry an alphabetically-first label that may not be the true label." |
| "Leakage-free by design" | "A controlled check proves the point: adding the 1,110 augmented copies of test leaves to training and re-testing gives 0.9017, against 0.9191 clean — an inflation of −1.73 points, i.e. no inflation at all; the augmented copies add noise, not signal." |
| "Leakage-free by design" (heading) | "Leakage-free by design" |
| "Final prediction demo" | "it is not representative of the hardest class, Bacterial Blight (recall 0.7241)" — preceded by "the two best-recalled classes (0.9375 and 1.0000)"; Fusarium 0.9375 is third-best (see O-26). |

## 18. Phase 9+10 issue list (new in this phase)

| # | Severity | Issue |
|---|---|---|
| D63-1 | Major | REPORT.md §10 item 3 names Fusarium-vs-Verticillium "the most confused pair" — wrong; the most-confused pair is Bacterial Blight ↔ Verticillium Wilt (7 cross-errors vs 2), and the largest cell BB → Vert 6 is never named in §7.3. |
| D63-2 | Major | "Leakage-free" claimed in the title and §§2/3/4 while 4,595 aHash ≤ 5 pairs span the split (C63-2). The absolute must be narrowed to "duplicate-audited, originals-only". |
| D63-3 | Major | The −1.73 "no inflation" figure is quoted as a measurement in §§2/4/5.6/7.6; the corrected demo gives +1.16 and neither isolates leakage (C63-4). Both figures must be retired as leakage measurements. |
| D63-4 | Major | "~200 / most cross-class" label-noise claim (8× wrong; 25) in §§2/5.2/6.1/8/10; the ceiling argument is backwards — the noise moves the headline only upward, 0.9191 → 0.9364 (§11). |
| D63-5 | Major | "Only RF clears 90% on test" (§§5.4/7.1) false after audit test evaluation — ExtraTrees ties RF at 0.9191, XGBoost/HistGradientBoosting clear 90%; the 90% test gate suppressed the comparison (C63-1). |
| D63-6 | Major | Phase 5+6's "stricter floor 0.9017" is arithmetically wrong — correct strip is 159/170 = 0.9353 (accuracy) / 0.9372 (macro-F1); the 0.9017 formula assumes the 3 noise images were counted correct, but RF got 0/3 right. Audit-log correction required. |
| D63-7 | Minor | "Two best-recalled classes" (§9) wrong — Fusarium 0.9375 is third (Verticillium 0.9773 second). |
| D63-8 | Minor | "Strongest result is Alternaria" (§2) wrong — Healthy 1.0000 and Verticillium 0.9773 recall higher; Alternaria is third, and its 2 errors are both noise images. |
| D63-9 | Minor | "Largest per-class improvement" (§4 item 4) cherry-picks Alternaria (+18.24 vs KAN) while omitting Bacterial Blight (−21.71 vs KAN). |
| D63-10 | Minor | Brightness is class-correlated (tercile rule 0.389/0.422 vs majority 0.278; P(Vert\|dark) 1.78×, P(Healthy\|normal) 1.95×) with no luminance ablation run — the shortcut mechanism is untested, though no lighting penalty is observed. |
| D63-11 | Minor | No per-class CIs or calibration in the project; audit adds them (§12/§13) — RF is systematically under-confident in middle bins (ECE 0.1382), Bacterial Blight worst-calibrated per class. |
| D63-12 | Minor | "First measured answer" (§4 item 3) and "quantifies exactly how leaky" (§4 item 2) overstate a confounded demo and a lower-bound hash audit (43.34% is a lower bound — rotation scrambles aHash). |
| D63-13 | Minor | Ref. 4 notebooks F1 up to 0.98 (§3/§11) not verified (Phase 4) — the 0.98 figures are papers on other datasets, not notebooks on this one. |
| D63-14 | Minor | "Price of a classical model" gap (§8) cannot be decomposed without a deep comparator on the clean split (C63-3); no ranking vs 93.71%/95.35% is valid without a common test set. |
| D63-15 | Info | Demo 3/3, Wilson CI [0.44, 1.00] — anecdote, correctly not headlined. |
| D63-16 | Info | Green-fraction single-feature rule recalls Alternaria at 0.962 (precision 0.556) — Alternaria separability is largely a colour-fraction effect; RF adds precision (1.0000). |
| D63-17 | Info | "Field diagnostic tool … deployable option" (§4 item 5) contradicts the report's own §4 disclaimer ("not a clinical-grade diagnostic") — diagnostic framing must go. |
| D63-18 | Info | KAN/MV-HPTNetV2 Alternaria weakness does not replicate (all 7 classical models recall Alternaria ≥ 0.9231) — indicative only; plausible mechanism is the Alternaria ↔ Verticillium duplicate cleaning (hypothesis, §3.3). |

**Counts: Critical 0, Major 6 (D63-1–D63-6), Minor 8 (D63-7–D63-14), Info 4 (D63-15–D63-18).**

---
*Phases 9+10 complete. Every new number above traces to `phase9_10_results.json`
(script `phase9_10_analysis.py`, log `phase9_10_analysis.log`) or to the cited phase
record; the RandomForest confusion matrix in §3.1 was verified cell by cell against the
stored figure `github/figures/fig03_confusion_matrix.png` (assert passed in the script)
and the other six matrices come from the Phase 5+6 stored test predictions
(`phase5_6_results.json`, `pred_te`); the six light refits reproduce those stored
predictions exactly (6/6, asserted). No notebook was re-executed; no original file was
modified. One correction to the audit's own record: Phase 5+6 §5.7's "stricter floor
0.9017" is wrong (D63-6) — the correct strip is 0.9353 (accuracy) / 0.9372 (macro-F1).*
