# Phase 2 — Dataset Authenticity & Quality Audit — Project 63: Cotton Leaf Disease Classification

- **Date:** 8 Dec 2026 (audit run 8 Dec 2026 01:26–01:33 PKT; follow-ups 01:33–01:35 PKT)
- **Auditor:** Phase 2+3 worker (parent coordinator 0eb536b7)
- **Project folder:** `~/workspace/kaggle-original/63-cotton-leaf-disease/`
- **Dataset:** Kaggle `nguynphancminh/cotton-leaf-diseases-dataset`
- **Method:** independent recomputation from disk with `working/63/phase2_audit.py`
  (stdlib + PIL + NumPy + pandas + scikit-learn, run from the project folder; no download — the
  dataset was already on disk). Full numeric output: `working/63/phase2_audit_results.json`.
  Follow-up verifications: `working/63/phase2_followup.py` (hash cross-check, brute-force popcount,
  per-distance orig–orig pairs, same/other-class min distances, cell-32 copy labels).
  Log: `working/63/phase2_audit.log` (elapsed 235.9 s) and `working/63/phase2_followup.log`.
- **Verdict: PASS WITH QUALIFICATIONS.** Every headline count in REPORT.md / the notebook's stored
  outputs was reproduced exactly from disk (see §1), and the licence (Apache 2.0) is verified (§6).
  Two qualifications, both Major: (a) the project's central disclosed label-noise claim is wrong by
  8× — only **25** of 222 duplicate groups are cross-class, so only **25** clean-set images (2.2%),
  not "~200", carry an alphabetically-first label (§4); (b) the 8×8 aHash used for the leakage audit
  cannot attribute an augmented image to its source class (nearest-neighbour class agreement is at
  chance, ~24%), and geometric augmentation scrambles the hash, so the 43.34% is a lower bound and
  the cell-32 leakage demo's copy labels are ~73% wrong (§5, §7). A third finding, for Phase 6: under
  the project's own Hamming ≤ 5 definition, **4,595 near-duplicate pairs span train–test** among the
  clean originals (§5.3).

## 1. Reproduction summary — every published count verified exactly

| Claim (REPORT.md / notebook stored outputs) | Independent recomputation | Match |
|---|---|---|
| 1,373 originals, 5 classes (Fusarium 337, Healthy 333, Verticillium 312, Bacterial Blight 218, Alternaria 173) | Same counts from disk, same class folders | ✅ exact |
| 4,963 augmented (aug_Bacterial_Blight 1,027; aug_Healthy_Leaf 1,015; aug_Alternaria_Leaf 987; aug_Verticillium_Wilt 977; aug_Fusarium_Wilt 957) | Same counts from disk | ✅ exact |
| 6,336 total images | 1,373 + 4,963 = 6,336 files on disk | ✅ exact |
| Originals 700×700 JPEG, all RGB, 58.37 MB; sizes 27.2–78.8 KB, mean 43.5, median 41.1 | PIL on all 1,373: all 700×700, JPEG/RGB; sizes identical to 0.1 KB; per-class means identical (Alternaria 39.8, BB 44.4, Fusarium 45.4, Healthy 39.6, Verticillium 47.2) | ✅ exact |
| Augmented PNG, all RGB, 342.4 MB; sizes 32.9–106.7 KB, mean 70.6, median 69.8 | PIL on all 4,963: all **256×256** PNG/RGB (REPORT does not state augmented dimensions — now established); sizes identical | ✅ exact |
| 0 corrupt/unreadable originals | PIL `verify()` + `load()` on all 6,336 images (originals and augmented): 0 failures | ✅ exact |
| Exact duplicates: 222 groups, 224 extra copies, 1,149 unique md5 | MD5 recomputed for all 1,373 originals: 1,149 unique hashes, 222 groups (220 × size 2, 2 × size 3), 224 extra copies | ✅ exact |
| Clean set 1,149 (Fusarium 316, Verticillium 291, BB 195, Healthy 174, Alternaria 173) | Same, applying the notebook's keep-first rule | ✅ exact |
| Split train 804 / val 172 / test 173 with the stated per-class counts | Replayed `train_test_split` (seed 42, same order): split identical to stored `split_manifest.csv` on all 1,149 rows (0 mismatches on file, class, split) | ✅ exact |
| Augmented near-duplicates: 2,151/4,963 (43.34%) at Hamming ≤ 5; 4,669 ≤ 10; 11 at distance 0; median min distance 6.0; mean 6.16 | Independent aHash recomputation (different code path: `np.packbits` vs the notebook's bit-shift loop — 0 mismatches on a 100-file cross-check) + `np.bitwise_count` min distances: **identical counts in every figure**, incl. the full distance distribution (0: 11, 1: 76, 2: 236, 3: 431, 4: 652, 5: 745, 6: 782, …) | ✅ exact |
| `features.csv` 1,149 × 227, 0 NaN, 0 constant columns | Verified: shape (1149, 228 incl. `inventory_key`), 0 NaN, 0 constant columns; `inventory_key` = md5 of the sorted clean paths, matches | ✅ exact |
| Zip archive matches disk | `cotton-leaf-diseases-dataset.zip` (422,194,867 B): 6,336 entries, file set identical to disk (0 in either direction missing), no non-image entries, no licence file inside | ✅ exact |
| 1,110 augmented copies of test leaves (cell 32) | Recomputed from the stored split + hashes: 1,110 augmented images within Hamming ≤ 5 of a test leaf | ✅ exact |

Evidence commands (all run from the project folder; script `working/63/phase2_audit.py`):
`find` counts → 1373/4963; MD5 recompute → 1,149 unique / 222 groups / 224 extra;
aHash recompute (packbits) vs notebook method (shift-loop) → 0 mismatches on 100 files;
brute-force `bin().count("1")` popcount on a 200-image sample → 0 mismatches vs vectorised
`bitwise_count`; split replay vs `split_manifest.csv` → 0 mismatches; zip listing vs disk → 0 differences.

## 2. Source, organisation, and provenance

- **Source:** Kaggle dataset `nguynphancminh/cotton-leaf-diseases-dataset` (downloaded 5 Dec 2026 per
  `download.log`, which records the URL and `License(s): apache-2.0`; 403 MB zip).
  The Kaggle page text (fetched 8 Dec 2026) states the composition table matching disk exactly
  (333 / 218 / 173 / 337 / 312 = 1,373) and a **License: Apache 2.0** section.
- **Descriptor:** Ripon et al., *Data in Brief*, October 2025; photos from Sher-e-Bangla Agricultural
  University, Dhaka (single site — field generalisation beyond that site is unproven, as REPORT §6 states).
- **Organisation on disk:** folder-only labelling, no metadata file, no per-image source manifest:
  `Cotton_Original_Dataset/Cotton_Original_Dataset/{Alternaria Leaf Spot, Bacterial Blight, Fusarium Wilt,
  Healthy Leaf, Verticillium Wilt}/` (note the doubled folder level) and
  `Cotton_Augmented_Dataset/Cotton_Augmented_Dataset/{aug_Alternaria_Leaf, aug_Bacterial_Blight,
  aug_Fusarium_Wilt, aug_Healthy_Leaf, aug_Verticillium_Wilt}/`. Augmented files are named
  `aug_<stem>_(N).png` with N running 1..(folder count) — the numbers are sequential within the augmented
  folder and do **not** point at the source original: the same-numbered original in the mapped class sits
  at median Hamming distance 18.0 (only 9 of 1,373 within ≤ 5), i.e. the numbering carries no source link.
- **No per-image provenance** exists in the download, so no per-image source check is possible.
  The augmented set's derivation (which transform was applied to which original) is not recorded anywhere
  on disk.

## 3. Class distribution and imbalance

| Class | Originals | Share | Removed (exact dup) | Kept | Kept share |
|---|---|---|---|---|---|
| Fusarium Wilt | 337 | 24.54% | 21 (6.2%) | 316 | 27.50% |
| Healthy Leaf | 333 | 24.25% | **159 (47.7%)** | 174 | 15.14% |
| Verticillium Wilt | 312 | 22.72% | 21 (6.7%) | 291 | 25.33% |
| Bacterial Blight | 218 | 15.88% | 23 (10.6%) | 195 | 16.97% |
| Alternaria Leaf Spot | 173 | 12.60% | **0 (0%)** | 173 | 15.06% |
| **Total** | **1,373** | — | **224 (16.3%)** | **1,149** | — |

- Imbalance (original set): largest/smallest = 337/173 = **1.95×** (as REPORT states). Imbalance
  (clean set): 316/173 = **1.83×** — REPORT §6 quotes 1.95 without saying it is the pre-cleaning ratio.
- The removal is wildly uneven: Healthy Leaf loses almost half its images (159 of 333) to exact
  duplication, while Alternaria Leaf Spot loses none. The clean set's smallest class is still Alternaria
  (173), but Healthy Leaf drops from joint-largest to second-smallest. The duplicate burden is a property
  of the source folders, not of the notebook's rule.
- Split crosstab (stored manifest, re-verified): train Fusarium 221 / Verticillium 204 / BB 136 /
  Healthy 122 / Alternaria 121; val 47 / 43 / 30 / 26 / 26; test 48 / 44 / 29 / 26 / 26.
  Test is small per class (26–48); one test image is 2.1–3.8 points of per-class recall.

## 4. Duplicates and label quality — the "~200" claim is wrong (Major, P2-1)

- **Exact duplicates (MD5):** 222 groups, 224 extra copies. Group sizes: 220 × 2, 2 × 3.
  **Only 25 of the 222 groups are cross-class; 197 are within-class.** The cross-class pairs are
  15 × Alternaria Leaf Spot ↔ Verticillium Wilt, 5 × Bacterial Blight ↔ Fusarium Wilt,
  5 × Bacterial Blight ↔ Verticillium Wilt — all size 2.
- **Survivor rule (verified):** the notebook keeps the first member in sorted-path order and deletes the
  rest. Sorted paths sort by class folder alphabetically, so the kept label is the alphabetically-first
  class: the 25 kept arbitrary-label images are 15 Alternaria Leaf Spot and 10 Bacterial Blight.
  (One group verified by hand: `alternaria_(1).png` and `verticillium_(132).png` share md5
  `16113bb2aaf1a505a7b787c546d33517`.)
- **Quantification:** exactly **25 clean-set images (2.2% of 1,149)** carry an alphabetically-first label
  chosen arbitrarily between two classes — **not "~200" (17.4%)** as README ("About 200 images in the
  clean set of 1,149 therefore carry an alphabetically-first label") and REPORT §2/§5.2/§6.1/§8/§10
  state. The defect is real but 8× smaller than claimed. The "honest ceiling" discussion (§8) and the
  future-plan item 1 ("relabel ~222 cross-class groups") inherit the same error: only 25 groups need
  relabelling, not ~222.
- **Likely origin of the error:** the notebook prints only the first 10 duplicate groups (cell 8,
  `list(dups.items())[:10]`), and all 10 happen to be cross-class — dict insertion order starts with
  Alternaria files, so the first groups printed are the 15 Alternaria↔Verticillium pairs. Generalising
  from those 10 printed groups to "most of the 222" is the error. The notebook never counts cross-class
  groups; the claim was never computed.
- **Consequence for the headline:** with 25 (not ~200) arbitrarily-labelled images, the label-noise ceiling
  is far less binding than the report argues. 25/1,149 = 2.2% of the clean set; at most ~4 of the 173 test
  images can carry an arbitrary label (25 × 173/1,149 ≈ 3.8 expected; the actual test count is a Phase 6
  check). The 0.9191 headline is therefore *more* trustworthy than the report's own framing suggests —
  but the report's text must be corrected (Phase 12), since it currently understates the result's
  reliability by overstating the noise.
- **Within-class duplication is the real story:** 197 within-class groups (159 of them Healthy Leaf) mean
  the dataset ships the same file repeatedly inside one class folder. That is a curation defect (the same
  photo counted many times), but it does not mislabel anything — the notebook's removal handles it correctly.
- **No other label verification was possible:** labels are folder-derived only; no ground truth exists on
  disk. Beyond the 25 MD5-proven conflicts, label correctness is unverified — recorded as a limitation,
  not assumed. The near-duplicate analysis (§5.3) shows the 8×8 hash cannot adjudicate further conflicts.

## 5. Near-duplicates and the leakage audit — numbers exact, method limited (Major, P2-2)

### 5.1 The 2,151/4,963 = 43.34% figure is verified exactly

Independent recomputation (different hash code path + `np.bitwise_count`) reproduces the notebook's
augmented-vs-original min-Hamming distribution exactly: distance 0: 11; 1: 76; 2: 236; 3: 431; 4: 652;
5: 745 (cumulative ≤ 5: **2,151, 43.34%**); ≤ 10: 4,669; median 6.0; mean 6.16. A brute-force
`bin().count("1")` popcount on a 200-image sample agrees on all 200 minima. The arithmetic is right.

### 5.2 The hash cannot attribute an augmented image to its source — three independent checks

1. **Nearest-original class agreement is at chance.** For each augmented image, the nearest original by
   aHash belongs to the augmented image's own folder-implied class in only **1,186/4,963 (23.9%)** of cases
   (chance ≈ 21%). Restricting to the 2,151 near-duplicates (≤ 5): only **533 agree (24.8%)**.
   By distance band, same-class agreement is 27.3% at distance 0, 24.0% at 1–2, 18.0% at 3–5 — no better
   for the closest matches. The nearest neighbour by this hash carries essentially no class information.
2. **Same-class originals are farther than other-class originals.** Median min-distance to a same-class
   original is **8.0**, to an other-class original **6.0**. For 3,336 augmented images the nearest
   other-class original is strictly closer than the nearest same-class one (vs 890 the other way, 737 ties).
   If augmented images were derived from same-class originals and the hash preserved identity, the
   same-class distance should be much smaller. It is larger.
3. **Geometric augmentation scrambles the hash.** Controlled test on 20 originals: a 90° rotation moves
   the aHash by median **14** bits (0 of 20 within ≤ 5); horizontal flip median **10** (5 of 20 within ≤ 5);
   vertical flip median **10**; brightness change median **2** (19 of 20 within ≤ 5). The 8×8 average hash
   detects photometric copies but is blind to rotated/flipped copies — the commonest image augmentations.
   **43.34% is therefore a lower bound on true augmentation leakage, not the total**, and the "nearest
   original" for any given augmented image is usually not its source.

### 5.3 Near-duplicates among the originals themselves — the split is not leakage-free under the project's own definition

The notebook never checks original-vs-original similarity. Pairwise aHash over all 1,373 originals
(941,778 pairs) finds **33,084 pairs at Hamming ≤ 5**, of which **32,858 are distinct files**
(not MD5 duplicates) and **20,278 are cross-class**. Per distance: 0: 338 pairs; 1: 479; 2: 1,940;
3: 4,746; 4: 9,476; 5: 16,105. Among clean-set pairs, the numbers spanning splits are:

| Hamming | Pairs | Clean–clean spanning train–test | train–val | val–test |
|---|---|---|---|---|
| 0 (identical hash) | 338 | **9** | 16 | 1 |
| 1 | 479 | 62 | 87 | 11 |
| 2 | 1,940 | 252 | 324 | 62 |
| 3 | 4,746 | 696 | 757 | 151 |
| 4 | 9,476 | 1,321 | 1,452 | 320 |
| 5 | 16,105 | 2,255 | 2,533 | 514 |
| **≤ 5 cumulative** | **33,084** | **4,595** | **5,169** | **1,059** |

Even at Hamming 0 — identical 8×8 hashes, distinct files — 9 clean pairs span train–test. At the
project's own ≤ 5 threshold, **4,595 near-duplicate pairs span train–test** (plus 5,169 train–val and
1,059 val–test). The "leakage-free by design" claim holds only against *augmented* copies; it does not
hold against near-identical *originals* under the project's own similarity definition. Two readings are
both honest and must both be stated: (a) under the stated Hamming ≤ 5 rule the split leaks; (b) the rule
is so coarse on this data (all leaves, similar framing — 3.5% of all original pairs fall within ≤ 5,
61% of them cross-class) that most of these "near-duplicates" are probably distinct leaves that merely
share a coarse average hash, not copies. Which reading is right needs visual inspection of a sample of
the spanning pairs (Phase 12 task) and/or a stricter similarity test (e.g. Hamming ≤ 2, or a perceptual
hash + embedding gate). What is established now: **the notebook's leakage audit does not establish a
leakage-free split**, because it never looks at original–original similarity at all.

### 5.4 Consequence for the cell-32 leakage demonstration (feeds Phase 3, issue C-03)

Cell 32 labels each of the 1,110 added "copies" with the class of its nearest *test* leaf. That label
agrees with the augmented image's own folder-implied class in only **297/1,110 (26.8%)** cases — 813 of
the added images carry a label that contradicts their folder label (agreement by distance: 0% at distance
0, 44% at 1, 36% at 2, 22% at 3, 26% at 4, 27% at 5). If the folder labels are right, the leaky run adds
~813 mislabelled images to training — which by itself explains the accuracy drop (0.9191 → 0.9017/0.9075)
without any statement about leakage. The −1.73-point "no inflation" reading is therefore confounded:
the demo measures mislabelling as much as leakage. (Detail in `phase3_code_audit.md` §2, C-03.)

## 6. Licence and permitted use — Apache 2.0 VERIFIED

- **On disk:** no licence file exists in the dataset folders or in the zip (6,336 entries, all images).
  Nothing on disk states a licence.
- **Kaggle download record:** `download.log` (the actual download transcript) records
  `License(s): apache-2.0` for `nguynphancminh/cotton-leaf-diseases-dataset`.
- **Kaggle page text (fetched 8 Dec 2026):** the dataset page carries a **License: Apache 2.0** section,
  and the composition table on the page matches disk exactly. The published notebook page likewise notes
  release under Apache 2.0.
- **Conclusion:** the Apache 2.0 licence is verified from two independent records (Kaggle API metadata in
  the download log + the Kaggle page text). Research/educational use is permitted; Apache 2.0 requires
  preservation of the licence/attribution notices on redistribution — the staged repo carries no licence
  file and no dataset attribution (the dataset itself is not redistributed, only the notebook, so this is
  a minor gap for Phase 12/22, not a blocker). NOTE the contrast with Project 61, where the "CC0" claim
  was unverifiable: here the licence claim checks out.
- **Use limits:** single-site field photos (Sher-e-Bangla Agricultural University, Dhaka); no demographic
  or acquisition metadata; the dataset is a research benchmark, not a validated diagnostic tool.

## 7. Other quality observations

- **Outliers / suspicious files:** none by size — originals span 27.2–78.8 KB with 0 files under 20 KB;
  augmented 32.9–106.7 KB, 0 under 20 KB. No zero-byte files, no non-image files, no missing files
  (disk = zip = page = 6,336). All originals are exactly 700×700; all augmented are exactly 256×256 —
  the two sets were resized by the curator to fixed dimensions, so dimension is a perfect set-membership
  signal (a classifier could trivially tell originals from augmented images, though the model never sees
  augmented images).
- **Augmented set is internally clean:** 4,963 unique MD5s, 0 exact duplicates within the augmented set,
  and **0 augmented files are byte-identical to any original** — the augmented images are all transformed
  copies, never verbatim copies.
- **No missing values:** the dataset is images only; there are no tabular fields to be missing.
  `features.csv` (the derived table) has 0 NaN in 1,149 × 227.
- **Bias / coverage:** no per-image metadata (cultivar, growth stage, lighting, camera, severity) exists,
  so no subgroup or fairness analysis is possible from the data as supplied. All photos come from one
  university site in Dhaka; field generalisation beyond that site is unproven (REPORT states this).
  The Healthy-Leaf class's 47.7% duplication rate means its 174 clean images represent far fewer distinct
  photo sessions than the count suggests.
- **Sampling:** no sampling was applied; the notebook uses the full collection as downloaded. The download
  itself (5 Dec 2026, `download.log`) fetched the 403 MB zip and extracted it; the on-disk tree stores the
  same content twice (top-level folder 414 MB + zip 422 MB + part0–part3), per Phase 1.
- **EDA is computed on the pre-cleaning set:** the notebook's EDA tables (cells 12–19) use all 1,373
  originals including the 224 duplicate copies. Recomputed on the clean 1,149, RGB means shift by up to
  2.3 points (Bacterial Blight R 165.85 → 168.18; Verticillium R 159.70 → 158.00; B 144.96 → 142.97).
  Small, but the REPORT §6.3 EDA values describe the duplicated set, not the clean set the model trains on
  (Phase 3, issue C-07).

## 8. Findings register (Phase 2)

| # | Severity | Finding | Evidence |
|---|---|---|---|
| P2-1 | **Major** | "~200 cross-class duplicate groups / ~200 arbitrarily-labelled clean images" is wrong: only 25 of 222 groups are cross-class; only 25 clean images (2.2%) carry an arbitrary label. README + REPORT §2/§5.2/§6.1/§8/§10 must be corrected; the label-noise ceiling argument is overstated 8×. Likely origin: generalising from the 10 printed groups, all cross-class. | §4; `phase2_audit_results.json` (cross 25 / within 197); hand-verified md5 |
| P2-2 | **Major** | aHash leakage audit is exact arithmetically but method-limited: nearest-original class agreement at chance (23.9%); geometric augmentation scrambles the hash (rot90 median 14 bits); 43.34% is a lower bound, not the total leak; cell-32 copy labels agree with folder labels only 26.8%. | §5.1–5.2, §5.4; `phase2_followup.log` |
| P2-3 | **Major** | Original–original near-duplicates never audited: 33,084 pairs ≤ Hamming 5; 4,595 clean pairs span train–test (9 even at identical hash). The leakage-free-split claim is not established under the project's own definition. Needs visual/sampled verification (Phase 12). | §5.3; per-distance table |
| P2-4 | **Minor** | EDA tables describe the pre-cleaning 1,373 (duplicates counted twice); clean-set RGB means differ by up to 2.3 points. | §7; RGB means clean vs all |
| P2-5 | **Minor** | REPORT §6 quotes imbalance 1.95× without noting it is the pre-cleaning ratio; clean-set ratio is 1.83×. Healthy Leaf loses 47.7% of its images to duplication; Alternaria loses 0%. | §3 |
| P2-6 | **Minor** | No licence file in the repo or the zip; Apache 2.0 verified only from Kaggle metadata/page. Add the licence notice + dataset citation to the repo in Phase 12/22. | §6 |
| P2-7 | **Info** | All headline counts reproduced exactly (see §1 table). No fabrication or arithmetic error found in the dataset counts, the leakage-audit arithmetic, the split, or `features.csv`. Licence verified (unlike Project 61). | §1, §6 |
| P2-8 | **Info** | Augmented images are all 256×256 PNG (REPORT omits augmented dimensions); 0 augmented files byte-match any original; 0 duplicates within the augmented set. | §1, §7 |

## 9. Open items for later phases

1. Correct the "~200" label-noise claim everywhere (README, REPORT §2/§5.2/§6.1/§8/§10, future plan) to 25 images / 25 groups — Phase 12/22.
2. Visually inspect a sample of the orig–orig near-duplicate pairs spanning train–test (esp. the 9 identical-hash pairs and a sample at ≤ 2) — are they copies or distinct leaves? Decides whether the split leaks (Phase 12).
3. Re-run the leakage audit with a rotation/flip-robust similarity test (e.g. pHash, or aHash over multiple orientations, or an embedding gate) to bound the true augmentation leak (Phase 12).
4. Relabel-or-quarantine the 25 cross-class duplicate groups by an expert (the highest-value data fix; much smaller than the report's "~222 groups" framing suggests) — Phase 12.
5. Recompute EDA on the clean 1,149 and correct REPORT §6.3 / the imbalance ratio note — Phase 12/22.
6. Add the Apache 2.0 licence notice + dataset citation to the repo — Phase 12/22.

---
*Phase 2 complete. All numbers above are recomputed from disk in this audit; stored CSVs were used only as
the comparison target, never as the source of a claimed number. One correction to the audit's own first pass:
`phase2_audit.py` initially reported 42 identical-hash orig–orig pairs due to a column-indexing slip
(`bits[r, j-ii]` instead of `bits[r, j]`); the follow-up recomputation gives the correct 338, and the
per-distance table in §5.3 comes from the corrected code. The JSON was patched accordingly.*
