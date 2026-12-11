# Project 63 — Cotton Leaf Disease Classification

**Delivery folder:** `~/workspace/master-research-audit/Project_63_Cotton_Leaf_Disease/Alg/`
**Audit:** Master Research Audit, Project 63 (Scope A — Kaggle 58–65). Phases 1–12 + 22 complete; this folder is the Phases 13/14/15 delivery (final structure, quality control, packaging).
**Author:** Muhammad Zain Mushtaq
**Dataset:** Cotton Leaf Diseases dataset — Kaggle `nguynphancminh/cotton-leaf-diseases-dataset` (1,373 original field photos in 5 classes + 4,963 augmented images = 6,336 total). Classes: Fusarium Wilt 337, Healthy Leaf 333, Verticillium Wilt 312, Bacterial Blight 218, Alternaria Leaf Spot 173. Photos from Sher-e-Bangla Agricultural University, Dhaka; descriptor Ripon et al., *Data in Brief*, Oct 2025.

## Headline results

**Final notebook (run 4, 8 Dec 2026 — verified, primary):**

- **RandomForest, test accuracy 0.9191** (159 / 173), Wilson 95% CI [0.8688, 0.9512]
- **Macro-F1 0.9203**, bootstrap macro-F1 95% CI [0.8776, 0.9563]
- **5-fold CV 0.9303 ± 0.0257** (population std; published run 0.9328 ± 0.0254 — the −0.0025 mean difference is the known sklearn 1.6.1-vs-1.9.1 fold effect)
- **Validation accuracy 0.9535** (n=172); model selected on validation, not on test
- Demo (first three test images): **3 / 3 correct**
- Tied-leading group: **RF / ExtraTrees 0.9191, XGBoost / HistGradientBoosting 0.9133 — four models clear 90%** on test. The "only RandomForest clears 90%" claim in the original report is false and is corrected everywhere.

**Qualifications (read before quoting any headline):** the split is **not leakage-free** under the project's own aHash ≤ 5 rule — 4,595 train–test pairs span the split (161/173 test images flagged). The measured impact of strict near-duplicates is small (unflagged-test accuracy 0.9167 vs full 0.9191, at most ~0.9 points), but no leakage floor exists for the headline: the correct label-noise strip is **0.9353 accuracy / 0.9372 macro-F1** (hostile floor 0.9191). **0.9017 is only the published leaky-run test accuracy — it is not a floor**; it is quoted in the paper only with that explicit note, never as a floor. The paired-design leakage demo (S3) could not isolate leakage: the pHash ≤ 4 verified-copy arm is empty, and the aHash ≤ 5 fallback arms (1,110 vs 942 images) score an identical 0.9306 but are not the same size. The most-confused pair is **Bacterial Blight ↔ Verticillium Wilt (7 cross-errors; largest cell BB → Vert 6)**, not Fusarium ↔ Verticillium as the original report claimed. Only 25 of 222 MD5 duplicate groups cross classes (2.2%) — the original report's "~200 arbitrarily-labelled images" was wrong by 8×. No deep-learning comparator was run (torch not installed — S2 not done), so the classical-vs-deep gap (headline 1.80–3.44 points below the published deep scores on the same originals) cannot be decomposed. No agronomist reviewed the labels and no visual inspection of spanning near-duplicate pairs was done (S8/S10 not done). This is a benchmarking / validation-methodology contribution — **a research baseline for sorting photos, not a diagnostic tool** — no label was ever verified against agronomic or pathological ground truth.

## Licence — READ BEFORE SUBMISSION

The dataset licence is **Apache 2.0** (verified: Kaggle page text fetched 8 Dec 2026 carries a "License: Apache 2.0" section; Phase 2 §6). **The paper is NOT SUBMITTED** (stated in the front matter, reading note, licence note and footer of both paper outputs). Target venue: *Computers and Electronics in Agriculture* (Elsevier); also suitable: *Discover Artificial Intelligence* (which published the two deep papers on this exact dataset). Not suitable: plant-pathology/agronomy journals or generalist high-impact venues.

## What is in this folder

| File | What it is |
|---|---|
| `63-final.ipynb` | **The EXECUTED final notebook** (663,540 B): 48 code cells, 0 markdown, 0 comments, 0 docstrings; exec 1–48 sequential, 0 errors, 0 stderr, 6 inline PNGs; delivered run 4, 2,699.3 s (Phase 12). |
| `Project_Final_Report.docx` | Final research paper, DOCX (1,131,714 B): 14,827 words, 14 sections, 15 tables, 6 figures, 28 references. |
| `Project_Final_Report.pdf` | Same paper, PDF (1,310,593 B, 36 pages, A4). DOCX and PDF were built from one content model, so they cannot drift; Phase 22 cross-check PASS, 0 numeric mismatches; this phase's 37-number spot-check also 0 mismatches (see `Verification_Checklist.md` §1). |
| `REPORT-corrected.md` | The Phase 12 corrected report (43,831 B, 6,876 words) — the paper's source text. Byte-identical to `working/63/final/REPORT-corrected.md`; 0 real placeholders (the single `RUNTIME` grep hit is the word "runtime" in "runtime 11m 12s"). |
| `results_summary.csv` | Consolidated results table (32,930 B, 189 data rows + header) with a provenance column labelling every row as final-notebook run 4, published stored output, or audit-computed. Shipped here per the Phase 13/14/15 task — unlike Projects 58–62, which did not ship their consolidated CSV. |
| `graphs/` | The 6 figures (fig01–fig06, PNG, 300 dpi), byte-identical to the Phase 12 verified figures. |
| `phase2_dataset_audit.md` | Phase 2 — dataset authenticity & quality audit (1,373 originals verified exactly from disk; licence Apache 2.0 verified; aHash audit; 25 cross-class groups). |
| `phase3_code_audit.md` | Phase 3 — notebook code audit (original re-execution PASS, 0 errors; corrected notebook; issue list incl. the leakage-demo and test-gate defects). |
| `phase4_novelty.md` | Phase 4 — research gap & novelty (2020–2026 literature, 32-work comparison table; defensible novelty is dataset-specific + audit-methodological; banned claims). |
| `phase5_6_model_validation.md` | Phases 5+6 — model & technology audit + training/validation verification (all seven model rows refit exactly, deltas 0.0000; 8-check tally 5 PASS / 1 qualified PASS / 2 PARTIAL / 0 FAIL — selection by validation, split not leakage-free under aHash ≤ 5). |
| `phase7_8_graphs_consistency.md` | Phases 7+8 — graph audit + report/notebook consistency audit (all 3 original figures PASS; Critical 2, Major 5, Minor 14 — the most serious is the false "first leakage-free evaluation" title claim). |
| `phase9_10_domain_robustness.md` | Phases 9+10 — domain review + statistical robustness (most-confused pair corrected to Bacterial Blight ↔ Verticillium Wilt; label-noise strip 0.9353/0.9372; winner's-curse analysis; 5 Major issues D63-1–D63-5). |
| `phase11_reviewer_simulation.md` | Phase 11 — three simulated reviewers (R1 Major Revision; R2 Major Revision conditional on S1+S2+S3 being executed; R3 Reject as diagnostic paper / Major Revision as benchmarking-methods paper) + consolidated Major Revision decision and 13 MUST-FIX items (M1–M13). |
| `phase12_verification_log.md` | Phase 12 — verification log for the final notebook, figures and corrected report (MUST-FIX 13/13 DONE; S1 DONE; S2 NOT DONE; S3 DONE WITH qualifications; originals 10/10 md5 OK). |
| `build_log.md` | Phase 13 — this delivery's build record (what was copied, from where, with byte-identity hashes). |
| `verification_log.md` | Phase 14 — this delivery's QC record (summary; the full per-deliverable record is `Verification_Checklist.md`). |
| `Verification_Checklist.md` | Phase 14 — full quality-control record (per-deliverable PASS/FAIL with measured values). |
| `README.md` | This file — delivery index. |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in this folder except itself. Verify with `sha256sum -c SHA256SUMS.txt` from inside this folder. |

**Deliverable filenames:** this folder ships `Project_Final_Report.docx` / `.pdf` — the same names as Projects 58/59/60/62. Project 61 used `Project_61_Final_Report.*`. The names were **kept as built** (they match the delivery pattern and the Phase 22 build outputs); no rename was made.

**Figures folder name:** the figures live in `graphs/` (the 58–62 delivery-pattern name), not `figures/` — the PNGs are byte-identical to `working/63/final/figures/`.

**Not shipped:** the pre-execution clean notebook (`63-final-clean.ipynb`, 437,718 B) and the archived run artefacts (`final/run/`, `execution_final.log`, `run_final_stdout.log`, `phase22_crosscheck.md`, `build_paper63.py`, `build_final.py`) remain in `working/63/final/` and `working/63/`, unedited. Nothing was excluded for carrying a wrong number (see `Verification_Checklist.md` §4 — the sweep found none in the shipped set).

## How to reproduce

1. Original data and notebooks are under `~/workspace/kaggle-original/63-cotton-leaf-disease/` (never modified; pre/post-run md5 of 10 files identical — see `phase12_verification_log.md`).
2. Open `63-final.ipynb` and run all cells in a clean kernel (Python 3.12.3, scikit-learn 1.9.1, XGBoost 3.4.1, pandas, numpy, matplotlib; ~45 min on the audit machine for the full 6,336-image set — delivered run 4 took 2,699.3 s). The notebook reads the original `data/` tree read-only and writes only into its own run directory.
3. The paper is generated from `working/63/build_paper63.py` (python-docx + WeasyPrint 70.0) from `REPORT-corrected.md` + the Phase 12 log; the DOCX/PDF in this folder are the Phase 22 outputs, not re-rendered here.

## How to verify this delivery

```bash
cd ~/workspace/master-research-audit/Project_63_Cotton_Leaf_Disease/Alg
sha256sum -c SHA256SUMS.txt   # every file must report OK
```

`Verification_Checklist.md` records the full QC: notebook cell/comment/docstring/execution counts, DOCX/PDF section and caption counts, key-number counts identical in DOCX and PDF, all 6 figures at 300 dpi and byte-identical to the Phase 12 verified figures, and md5 byte-identity of every copied file against its source.

## Status

Proposed Section 18 label: **VERIFIED WITH LIMITATIONS** (proposal only — the coordinator/parent confirms the final label). See `Verification_Checklist.md` §6 for the justification. Nothing in this folder has been submitted to, or modified on, Kaggle or GitHub.
