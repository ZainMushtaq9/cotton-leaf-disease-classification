# Verification Checklist — Project 63: Cotton Leaf Disease Classification

- **Project:** 63 — Cotton Leaf Disease Classification (nguynphancminh/cotton-leaf-diseases-dataset)
- **Phase:** 14 — Final Quality Control (Phases 13/14/15 worker, 8 December 2026)
- **Delivery folder:** `~/workspace/master-research-audit/Project_63_Cotton_Leaf_Disease/Alg/`
- **Sources verified against:** `~/workspace/master-research-audit/working/63/final/` (executed final notebook, Phase 22 DOCX/PDF, REPORT-corrected.md, results_summary.csv, phase22_crosscheck.md, figures) and `~/workspace/master-research-audit/working/63/` (phase audit docs, `pre_run_md5.txt`); live project folder `~/workspace/kaggle-original/63-cotton-leaf-disease/` for the originals check.
- **Method:** every check below was run programmatically against the Alg/ copies on 8 December 2026 (nbformat + Python `tokenize`/`ast` for the notebook; PIL for the PNGs; python-docx and `pdftotext`/`pdfinfo`/`pdfimages` for DOCX/PDF; md5/sha256 for byte-identity; `wc -w` for the report word count, matching the Phase 12 method). No check result below is asserted from memory.

## 1. Per-deliverable QC results

### Deliverable 1 — Final notebook: `63-final.ipynb` — PASS

| Check | Result |
|---|---|
| Opens (JSON parse) | PASS — parses cleanly |
| Cell count / types | PASS — **48 cells, all code; 0 markdown cells** |
| Comments (programmatic count) | PASS — **0 comment tokens** (Python `tokenize`, all 48 cells, incl. inline comments); **0 docstring-expression statements** (AST check); 0 source lines containing `#` |
| Execution counts | PASS — **1–48 sequential, 0 error outputs, 0 stderr outputs**. This is the **executed** copy (the 58/59/60 precedent). |
| Inline images | PASS — **6 inline PNG images** |
| Byte-identical to the Phase 12 final notebook | PASS — md5 `5d6d895fc7b0d6d0980159f626988f0f`, identical to `working/63/final/63-final.ipynb`; size 663,540 bytes |
| Execution evidence | Phase 12 delivered run (run 4): nbclient, exit 0, runtime **2,699.3 s** (~45 min), kernel cwd `final/run/`; `execution_final.log` "EXECUTION COMPLETED, exit 0", "cells with error outputs: 0", "sequential 1..N: True", "inline image/png display_data outputs: 6", "stderr stream outputs: 0". Cache withheld (features.csv / split_manifest.csv forced recompute). See `phase12_verification_log.md` §1. |
| Re-execution in this phase | **NOT performed, by design** — the notebook already passed its full clean-kernel delivered run in Phase 12 (2,699.3 s, 0 errors). A re-execution is not required by the Phase 13/14/15 task and was not repeated here. The pre-exec copy (`63-final-clean.ipynb`, 437,718 B) was deliberately **not** shipped. |
| Last cell | PASS — final prediction demo cell: 3 test samples, predicted AND true label, CORRECT/WRONG verdict each, "demo correct: 3 of 3" |

### Deliverable 2 — `Project_Final_Report.docx` — PASS

| Check | Result |
|---|---|
| Opens (python-docx) | PASS — 179 paragraphs, 15 tables, 6 inline shapes |
| Sections | PASS — **14/14** present as Heading 1: Abstract, Keywords, 1. Introduction, 2. Related Work, 3. Research Gap and Contributions, 4. Materials and Methodology, 5. Experimental Setup, 6. Results, 7. Discussion, 8. Limitations and Threats to Validity, 9. Ethical Considerations, 10. Conclusion and Future Work, References. (The Title block is a separate paragraph, not a Heading 1 — 13 H1s + Title = 14 sections, matching the Phase 22 record.) |
| Figures embedded | PASS — **6** inline shapes |
| Figure captions | PASS — **6/6** caption paragraphs ("Figure 1" … "Figure 6") |
| Table captions | PASS — **15/15** caption paragraphs ("Table 1" … "Table 15"); the 22 "Table N." regex hits include 7 in-text references, not captions |
| References | PASS — **28** reference entries ([1]–[28]) |
| Key numbers | PASS — counts in the DOCX (paragraphs + tables): 0.9191 ×46, 0.9203 ×10, 0.9303 ×9, 0.0257 ×7, 0.9328 ×11, 0.0254 ×7, 0.9535 ×7, 0.9353 ×3, 0.9372 ×5, 0.9017 ×6, 0.9133 ×9, 0.9306 ×12, 0.9075 ×2, 0.9167 ×2, 0.8555 ×1, 0.8548 ×1, 0.8308 ×1, 0.8605 ×1, 1,373 ×17, 4,963 ×8, 6,336 ×2, 804 ×11, 172 ×10, 173 ×34 |
| Licence + status | PASS — "Apache 2.0" ×8; "NOT SUBMITTED" ×4 in body text (title page, reading note, licence note, footer note) and in the running footer on every page |
| Banned-claim sweep | PASS — "leakage-free" ×5, all in negated/qualified contexts ("the split is not leakage-free under the project's own aHash rule", "this paper never claims it", "No duplicate-audited, leakage-free evaluation existed" as the prescribed gap wording); unqualified "first leakage-free" ×0; "first model" ×1, only in the negated sentence "it is not the first model on this dataset"; "diagnostic tool" ×4, only in the negated sentence "not a diagnostic tool"; "0.9017" ×6, every instance labelled "the published leaky-run test accuracy, not a floor" (or the correction record naming the arithmetically wrong "stricter floor 0.9017" as never quoted as a floor); "~200" only in correction-record negations ("the true count is 25"); ref. 4 (0.98-F1 notebooks) never cited as fact — all "0.98" occurrences are the correction record or papers on other datasets |
| Byte-identical to Phase 22 DOCX | PASS — md5 `65199a76dcebedbdaaa078c79e9ee069`; size 1,131,714 bytes |

**Note on word counts:** the Phase 22 record is 14,827 words (content model). This phase's python-docx count is 14,855 words (paragraphs + tables, Python `split()`) — a counting-method artefact, not a content difference; the key-number counts above match the Phase 22 record exactly.

### Deliverable 3 — `Project_Final_Report.pdf` — PASS

| Check | Result |
|---|---|
| Pages | PASS — **36 pages** A4 (WeasyPrint 70.0; `pdfinfo` Page size 595.276 × 841.89 pts) |
| Embedded images | PASS — **6 unique embedded images** (`pdfimages -list`: 6 rows of type `image`; the 6 additional `smask` entries are the images' alpha masks, not figures; rendered at 400–750 ppi) |
| Sections | PASS — **14/14** present in the extracted text (title text, Abstract, Keywords, "1. Introduction" … "10. Conclusion", References) |
| Figure captions | PASS — **6/6** ("Figure N." matches, one each for 1–6) |
| Table captions | PASS — **15/15** captions; a 16th "Table 5." regex hit is an in-text reference, not a caption |
| Key numbers | PASS — 37 numbers spot-checked against the DOCX (all headline, CV, CI, calibration, ablation, grouped-holdout, repeated-seed, demo and count values): **0 deltas** — every count identical in both outputs. (Phase 22 checked ~120 numbers with the same result: 0 mismatches.) |
| DOCX↔PDF agreement | PASS — the two outputs were built from one content model in `build_paper63.py`, so they cannot drift apart |
| Licence + status | PASS — "Apache 2.0" in the extracted text; "NOT SUBMITTED" ×40 = title-page/reading-note instances + the running footer on all 36 pages |
| Byte-identical to Phase 22 PDF | PASS — md5 `b50754d51ff9b928fda7b966d0fe3de7`; size 1,310,593 bytes |

**Note on word counts:** `pdftotext` on the PDF gives 15,288 words — higher than the DOCX count because the PDF extraction repeats the running header/footer on every page. Counting artefact only; key-number counts are identical in both outputs. **Note on "leakage-free":** DOCX ×5 vs PDF ×4 is the documented pdftotext line-break artefact (the Appendix audit-trace instance is split "leakage- | free" in the PDF text) — see `phase22_crosscheck.md`. Not content drift.

### Deliverable 4 — `graphs/` (6 PNGs) — PASS

| Figure | Size (bytes) | Dimensions (px) | dpi (PIL) | md5 vs `working/63/final/figures/` | Verdict |
|---|---|---|---|---|---|
| fig01_sample_images.png | 133,329 | 4500 × 900 | 299.9994 | `5a0a936a97cb85faa3eb49ef3600a4d2` identical | PASS |
| fig02_mean_histograms.png | 491,549 | 4500 × 1200 | 299.9994 | `4d122c06d170a6ddd533401512c9ce86` identical | PASS |
| fig03_confusion_matrix.png | 161,309 | 2100 × 1800 | 299.9994 | `7b5c8fcd5615debc287c26e5547afd22` identical | PASS |
| fig04_model_comparison.png | 182,798 | 2700 × 1500 | 299.9994 | `d1a8b9147e8f4bcb9983ea9c6ab596a6` identical | PASS |
| fig05_learning_curve.png | 110,058 | 2400 × 1500 | 299.9994 | `e71a25506e8a52a59376cfaabfcba2a1` identical | PASS |
| fig06_reliability_rf.png | 141,337 | 1800 × 1800 | 299.9994 | `c9a862ae4af47931260e426a27451b9b` identical | PASS |

**Visual verification (Phase 12, carried over — the bytes in this folder are md5-identical to the Phase 12 verified figures, so the Phase 12 visual verification carries over to these copies):** all 6 visually checked in Phase 12; fig01 title states "first file per class in sorted order"; fig02 title states the pooled-thumbnail wording; the demo wording fix (M12) is in the notebook.

### Deliverable 5 — `phase2_dataset_audit.md` — PASS

Phase 2 record reproduced in full (23,751 B, byte-identical to `working/63/phase2_dataset_audit.md`, md5 `fe6d32ef43ee0b5da023cf4d2ea87285`). Spot-check: 1,373 originals, 5 classes (Fusarium 337 / Healthy 333 / Verticillium 312 / Bacterial Blight 218 / Alternaria 173); licence Apache 2.0 VERIFIED (§6, Kaggle page text fetched 8 Dec 2026); 25 cross-class MD5 groups. PASS.

### Deliverable 6 — `phase3_code_audit.md` — PASS

Phase 3 record reproduced in full (24,240 B, byte-identical, md5 `bb25b7a25abf640ab33f995f840719c6`). Spot-check: original re-execution 0 errors; corrected notebook; the leakage-demo (C-03) and test-gate defects recorded. PASS.

### Deliverable 7 — `phase4_novelty.md` — PASS

Phase 4 record reproduced in full (55,233 B, byte-identical, md5 `ae0e3c739db3a34d3457063d999de6a7`). Spot-check: 32-work comparison table; novelty verdicts (Strong E, H; Moderate C, F; Weak A, D, G, I, J-practical; None B, J-diagnostic); banned claims incl. "first leakage-free" and the 0.98-F1 notebooks. PASS.

### Deliverable 8 — `phase5_6_model_validation.md` — PASS

Phases 5+6 record reproduced in full (52,320 B, byte-identical, md5 `d9b50b4bb8e40e2f8e0c54e465248e17`). Spot-check: all seven model rows refit with deltas 0.0000; 8-check tally 5 PASS / 1 qualified PASS / 2 PARTIAL / 0 FAIL (test used for selection: PASS with a gate caveat — selection is by validation accuracy); near-duplicate impact ≤ ~0.9 points; paired-demo confound (C63-4). PASS.

### Deliverable 9 — `phase7_8_graphs_consistency.md` — PASS

Phases 7+8 record reproduced in full (43,652 B, byte-identical, md5 `cd992ee30d79648cac61c2245946c7c6`). Spot-check: all 3 original figures PASS; REPORT/README issues Critical 2 / Major 5 / Minor 14; most serious is the false "first leakage-free evaluation" title claim (P78-63-C2). PASS.

### Deliverable 10 — `phase9_10_domain_robustness.md` — PASS

Phases 9+10 record reproduced in full (97,410 B, byte-identical, md5 `425342cb57e370ddb9cefa58a0281cfe`). Spot-check: most-confused pair Bacterial Blight ↔ Verticillium Wilt (7 cross-errors, largest cell BB → Vert 6); label-noise strip 0.9353 / 0.9372, hostile floor 0.9191; winner's-curse analysis; 5 Major issues D63-1–D63-5. PASS.

### Deliverable 11 — `phase11_reviewer_simulation.md` — PASS

Phase 11 record reproduced in full (107,073 B, byte-identical, md5 `296dfac22c3dbee7432243b8efd06048`). All three verdicts present: R1 Major Revision; R2 Major Revision conditional on S1+S2+S3 being executed; R3 Reject as diagnostic paper / Major Revision as benchmarking-methods paper. Counts present: 13 MUST-FIX (M1–M13) / 10 SHOULD-FIX. Target venue Computers and Electronics in Agriculture, also suitable Discover Artificial Intelligence (verified by web search 8 Dec 2026). Simulation disclaimer present (does not guarantee acceptance). PASS.

### Deliverable 12 — `phase12_verification_log.md` — PASS

Phase 12 record reproduced in full (18,529 B, byte-identical to `working/63/phase12_verification_log.md`, md5 `5c1291f4e74cc81ae804d8096f1b88fe`). Spot-check: run 4, 2,699.3 s; 0.9191 / 0.9203; MUST-FIX 13/13 DONE; S1 DONE, S2 NOT DONE, S3 DONE WITH qualifications; originals 10/10 md5 OK; grouped-holdout macro-F1 means RF 0.9322, ET 0.9354, XGB 0.9348, HGB 0.9372; repeated-seed RF mean 0.9376 ± 0.0138. PASS.

### Deliverable 13 — `REPORT-corrected.md` — PASS

Delivery copy of the Phase 12 corrected report (43,831 B, md5 `8f77080e18f52a1f06e5bcb5b72e841c`), byte-identical to `working/63/final/REPORT-corrected.md`. The `working/63/final/` source copy was **not** edited. Checks on the delivered copy: **6,876 words** (`wc -w`, the Phase 12 method); headline count 0.9191 ×26; **0 real placeholders** — grep for `RUNTIME` / `to be filled` / `PLACEHOLDER` / `TODO` / `XXX` / `95%%` returns one hit only, the word "runtime" inside "runtime 11m 12s" (line 304), which is a legitimate sentence, not a placeholder. Banned-claim sweep: "first leakage-free" appears once, inside the sentence "the unqualified 'first leakage-free' claim is permanently [retired]" (line 725) — a correction-record negation, not a claim. PASS.

### Deliverable 14 — `results_summary.csv` — PASS

Consolidated results table (32,930 B, md5 `ef70a0657739b16ec2189f564da29624`, 190 lines = header + 189 data rows), byte-identical to `working/63/final/results_summary.csv`. Spot-check: first rows are the seven-model test table from final-notebook run 4 (LogReg test 0.8555 / macro-F1 0.8548, CV 0.8308, val 0.8605); every row carries a provenance column (final-notebook run 4 / published stored output / audit-computed). Shipped here per the Phase 13/14/15 task — Projects 58–62 did not ship their consolidated CSV; this folder deliberately differs on that one point, and the difference is recorded in the README. PASS.

### Deliverable 15 — `build_log.md` — PASS (this delivery's build record)

Phase 13 build record: what was copied, from where, with byte-identity hashes. PASS.

### Deliverable 16 — `verification_log.md` — PASS (this delivery's QC summary)

Phase 14 QC summary record; the full per-deliverable record is this checklist. PASS.

### Deliverable 17 — `Verification_Checklist.md` — PASS (this document)

Per-deliverable QC results recorded above with PASS/FAIL; 0-md/0-comments counts (§1, deliverable 1); the not-shipped files (§4); licence + NOT SUBMITTED status (§2); Section 18 status recommendation (§6).

### Deliverable 18 — `README.md` — PASS

Delivery index: what each file is, headline results with their qualifications (0.9191 / 0.9203 / 0.9303 ± 0.0257 / 0.9535 / demo 3/3; four models clear 90%; strip 0.9353/0.9372; 0.9017 not a floor; S3 arms 1,110 vs 942), licence Apache 2.0 + paper NOT SUBMITTED, how to reproduce, how to verify checksums (`sha256sum -c SHA256SUMS.txt`), the deliverable-filename decision, the figures-folder name, and the not-shipped files. Headline numbers in the README were checked against the notebook/paper (0.9191, 0.9203, 0.9303, 0.0257, 0.9328, 0.9535, 0.9353, 0.9372, 0.9017, 1,373, 4,963, 6,336, 2,699.3 s). PASS.

### Deliverable 19 — `SHA256SUMS.txt` — PASS

SHA-256 checksums computed after all files were final, covering every file in `Alg/` except `SHA256SUMS.txt` itself (a file cannot contain its own hash — standard practice, stated in the README). Verification: `cd Alg && sha256sum -c SHA256SUMS.txt` — **all files report OK** (see §5).

## 2. Licence status — Apache 2.0 (verified, not a placeholder)

- The dataset licence is **Apache 2.0** — verified by the fetched Kaggle page text on 8 Dec 2026 (Phase 2 §6: the dataset page carries a "License: Apache 2.0" section). No licence was invented.
- The paper carries the licence + "Manuscript status: NOT SUBMITTED" on its title page in both DOCX and PDF (verified in §1: "Apache 2.0" ×8 and "NOT SUBMITTED" ×4 in the DOCX body; the PDF's ×40 "NOT SUBMITTED" count is the title-page/reading-note instances plus the same notice in the running footer of all 36 pages).
- Authorship: the paper names the project owner (Muhammad Zain Mushtaq); affiliation and funding are left blank ("[to be supplied by the author]"), not invented.
- **The paper is NOT SUBMITTED.** Unlike Project 60, the licence is confirmed, so the licence is not the blocker here — the blockers are the missing deep comparator, the un-isolated leakage measurement, and the missing domain review (see §6).

## 3. QC failures — NONE

**Nothing failed QC in this phase.** All 19 deliverables passed every check in §1. No file was re-done, no number was altered to pass a check, and no check was waived.

Known non-failures recorded for completeness (all previously disclosed, none blocking):

- The "leakage-free" count delta (DOCX ×5 vs PDF ×4) is a pdftotext line-break artefact — the word is present in the PDF (§1, deliverable 3; documented in `phase22_crosscheck.md`). Not a QC failure.
- The PDF's 16th "Table 5." regex hit is an in-text reference, not a caption; the 15 table captions are all present in both outputs. Not a QC failure.
- DOCX word count via python-docx (14,855) vs the Phase 22 record (14,827) and PDF `pdftotext` word count (15,288) — counting/extraction artefacts only (running header/footer repeated in the PDF extraction); key-number counts are identical in both outputs. Not a QC failure.
- The single `RUNTIME` grep hit in REPORT-corrected.md is the word "runtime" in "runtime 11m 12s" — a legitimate sentence, not a placeholder. Not a QC failure.
- S2 (deep comparator), S8 (agronomist review), S9 (direct paper reads) and S10 (visual inspection) were **not done** in Phase 12 — torch not installed, no agronomist, no live browser — and are disclosed as not run in REPORT §10 and the paper §8, not promised. Not a QC failure — scoped impossibilities, recorded in the Phase 12 log.
- **The leakage floor is unmeasurable as a single number** from the data on disk (the pHash ≤ 4 verified-copy arm is empty; the aHash ≤ 5 fallback arms are different sizes); the label-noise strip is bounded (0.9353 / 0.9372) and the strict near-duplicate impact is bounded (≤ ~0.9 points), but "leakage-free" as an absolute remains unclaimable and is never claimed. Disclosed in the report/paper limitations. Not a QC failure.
- Two Phase 4 details were corrected in Phase 22 (CottonLeafNet Sci. Rep. 2026, 16, 4476 — not 2025; potato DOI 10.3389/fcomp.2026.1946705 — not 2025); unverifiable DOIs are flagged inside the references; no DOI invented. Not a QC failure.

## 4. Phase 22 residuals — none open; excluded artifacts — none with a wrong number

**No open Phase 22 residuals.** The Phase 22 cross-check record lists no unresolved residual for Project 63 (unlike Project 62's filename residual). The paper was built once, passed the cross-check on the first build, and was not rebuilt.

### Excluded artifacts — none

The wrong-number exclusion sweep (the Project 60 `phase5_6_nearduplicates.json` rule) was run over every shipped file: grep for the banned claims as positive assertions — "~200 arbitrarily-labelled images" as a fact, unqualified "first leakage-free", "0.9017 as a floor", unqualified "first model", "diagnostic tool" as a positive claim, ref. 4 (0.98-F1 notebooks) as a fact — across `Alg/` returns only correction-record negations and the prescribed gap wording (see §1, deliverables 2 and 13). **No shipped file carries a known-wrong number as a fact, so nothing was excluded.**

**Deliberately not shipped (pattern, not a wrong number):** the pre-execution clean notebook (`63-final-clean.ipynb`, 437,718 B) and the build/run artefacts (`final/run/`, `execution_final.log`, `run_final_stdout.log`, `phase22_crosscheck.md`, `build_paper63.py`, `build_final.py`, `Project_Final_Report.html`) remain in `working/63/final/` and `working/63/`, unedited. **Deliberately shipped here (differs from 58–62):** `results_summary.csv` — the Phase 13/14/15 task for this project names it as part of the delivery structure; the difference from the 58–62 pattern is recorded in the README and in §1, deliverable 14.

## 5. Checksums and ZIP verification

- `SHA256SUMS.txt` was computed after all files in `Alg/` were final (including this checklist and the README), covering every file in `Alg/` except itself. Re-verification with `sha256sum -c SHA256SUMS.txt` from inside `Alg/`: **all files OK**.
- ZIP (Phase 15): `~/workspace/master-research-audit/Project_63_Cotton_Leaf_Disease.zip` contains the complete `Project_63_Cotton_Leaf_Disease/` folder (extracts to `Project_63_Cotton_Leaf_Disease/Alg/...`). The ZIP was built fresh (never appended), extracted to a temp dir and verified: all 19 deliverables present (24 files including the 6 graphs), unique entries, `testzip` OK, and `sha256sum -c SHA256SUMS.txt` re-verified **all OK** inside the extracted copy. ZIP size and SHA-256 are recorded in the audit log (they are not repeated here because this checklist is itself inside the ZIP and cannot contain the ZIP's hash of itself — the ZIP hash is in the delivery report and the audit log).
- Originals untouched: nothing under the originals tree was edited, overwritten, or deleted in Phases 13–15 (no notebook execution was performed in this phase, so no `results_summary.csv` side effect could occur). Re-verified after this phase's work: `md5sum -c working/63/pre_run_md5.txt` from inside the project folder — **10/10 OK, 0 FAILED**. Nothing was submitted to or modified on Kaggle or GitHub.

## 6. Section 18 status recommendation — VERIFIED WITH LIMITATIONS (PROPOSED)

**Proposed label: VERIFIED WITH LIMITATIONS** (from the allowed set: VERIFIED, VERIFIED WITH LIMITATIONS, NEEDS CORRECTION, NOT VERIFIED, BLOCKED). Proposed by the Phases 13/14/15 worker; the coordinator/parent confirms the final label.

**Justification.** The work itself is verified to the full extent the audit program can verify it:

- The final notebook (48 code cells, 0 markdown, 0 comments, 0 docstrings) executes clean from a clean kernel (Phase 12, run 4, 2,699.3 s, 0 errors) and the shipped executed copy is byte-identical to the Phase 12 final notebook.
- Every headline number that can be checked reproduces exactly (Phase 3 clean-kernel re-execution; Phase 5+6 independent refits, 0.0000 deltas on all seven model rows incl. every CV fold; Phase 12 headline reproduction table, every row matched; Phase 22 DOCX↔PDF key-number cross-check, 0 mismatches across ~120 numbers; this phase's 37-number DOCX↔PDF spot-check, 0 deltas).
- All 13 MUST-FIX reviewer items were implemented; the validation redesign R2 conditioned its verdict on was executed (S1 grouped split, nested group-aware CV + locked holdout × 3 seeds; grouped-holdout macro-F1 means RF 0.9322, ET 0.9354, XGB 0.9348, HGB 0.9372) and the paired leakage demo S3 was executed with its qualifications stated in full.
- The figures are the 300-dpi set, visually checked, byte-identical to the Phase 12 verified figures.
- The licence is verified (Apache 2.0), unlike Projects 60/61 where the licence was the blocker.

**Why not VERIFIED:** five limitations prevent an unqualified label, and marking VERIFIED just because the notebook executes would misrepresent them:

1. **S2 deep comparator not done.** No torch on the machine; no deep model was run on these splits, so the classical-vs-deep gap is a cross-protocol comparison, not a head-to-head measurement — and it is the gap the paper's headline is judged against.
2. **S3 paired leakage demo cannot isolate leakage.** The pHash ≤ 4 verified-copy arm is empty; the aHash ≤ 5 fallback arms (1,110 vs 942) are different sizes and score identically, so no leakage floor exists for the headline — only the label-noise strip (0.9353 / 0.9372) and the ≤ ~0.9-point strict near-duplicate bound.
3. **S8 agronomist review not done.** No domain expert reviewed the labels or the 25 cross-class sets, so the label-error rate is unbounded beyond those 25 sets and the paper is a benchmarking contribution, not a diagnostic one.
4. **S9 direct paper reads not done and S10 visual inspection not done.** Two Phase 4 sources (MV-HPTNetV2, Ripon descriptor) were not read directly and no spanning near-duplicate pairs were visually inspected.
5. **HGB repeated-seed / inner-CV coverage and the grouped split at the original 804/172/173 sizes were not run.** HGB's repeated-seed and inner-CV results rest on seed 42 only; the grouped split was run at the redesigned sizes, not the original split sizes.

**Why not a lower label:** NEEDS CORRECTION would require an uncorrected defect in the deliverables — there is none (every MUST-FIX item is implemented; the residuals above are missing experiments, not wrong results in the shipped files). NOT VERIFIED / BLOCKED would misrepresent a package whose numbers, code, figures, and paper all pass QC; the missing items block *submission as-is*, not verification of the work that was done. VERIFIED WITH LIMITATIONS is the honest label: the audit is complete, the numbers are verified to the extent the data and machine allow, and the limitations that remain are disclosed in the paper's Abstract and Limitations sections, not hidden.
