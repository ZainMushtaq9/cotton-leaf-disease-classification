# Build Log — Project 63: Cotton Leaf Disease Classification (Phase 13)

- **Date:** 8 December 2026
- **Worker:** Phases 13/14/15 delivery worker (parent orchestrator 0eb536b7)
- **Delivery folder:** `~/workspace/master-research-audit/Project_63_Cotton_Leaf_Disease/Alg/`
- **Pattern:** mirrors the Projects 58–62 delivery folders (`Project_62_Mango_Leaf_Disease/Alg/` is the closest template), with two deliberate, task-directed differences recorded below.

## Sources (nothing rebuilt, nothing edited)

All files below were **copied** (not rebuilt, not re-rendered, not edited) from the verified Phase 12 / Phase 22 sources. The paper DOCX/PDF are the Phase 22 builds, byte-identical to `working/63/final/` — the paper was **not** rebuilt in this phase.

| Delivered file | Source | Size (bytes) | md5 (delivered = source) |
|---|---|---|---|
| `63-final.ipynb` | `working/63/final/63-final.ipynb` | 663,540 | `5d6d895fc7b0d6d0980159f626988f0f` |
| `Project_Final_Report.docx` | `working/63/final/Project_Final_Report.docx` | 1,131,714 | `65199a76dcebedbdaaa078c79e9ee069` |
| `Project_Final_Report.pdf` | `working/63/final/Project_Final_Report.pdf` | 1,310,593 | `b50754d51ff9b928fda7b966d0fe3de7` |
| `REPORT-corrected.md` | `working/63/final/REPORT-corrected.md` | 43,831 | `8f77080e18f52a1f06e5bcb5b72e841c` |
| `results_summary.csv` | `working/63/final/results_summary.csv` | 32,930 | `ef70a0657739b16ec2189f564da29624` |
| `graphs/fig01_sample_images.png` | `working/63/final/figures/fig01_sample_images.png` | 133,329 | `5a0a936a97cb85faa3eb49ef3600a4d2` |
| `graphs/fig02_mean_histograms.png` | `working/63/final/figures/fig02_mean_histograms.png` | 491,549 | `4d122c06d170a6ddd533401512c9ce86` |
| `graphs/fig03_confusion_matrix.png` | `working/63/final/figures/fig03_confusion_matrix.png` | 161,309 | `7b5c8fcd5615debc287c26e5547afd22` |
| `graphs/fig04_model_comparison.png` | `working/63/final/figures/fig04_model_comparison.png` | 182,798 | `d1a8b9147e8f4bcb9983ea9c6ab596a6` |
| `graphs/fig05_learning_curve.png` | `working/63/final/figures/fig05_learning_curve.png` | 110,058 | `e71a25506e8a52a59376cfaabfcba2a1` |
| `graphs/fig06_reliability_rf.png` | `working/63/final/figures/fig06_reliability_rf.png` | 141,337 | `c9a862ae4af47931260e426a27451b9b` |
| `phase2_dataset_audit.md` | `working/63/phase2_dataset_audit.md` | 23,751 | `fe6d32ef43ee0b5da023cf4d2ea87285` |
| `phase3_code_audit.md` | `working/63/phase3_code_audit.md` | 24,240 | `bb25b7a25abf640ab33f995f840719c6` |
| `phase4_novelty.md` | `working/63/phase4_novelty.md` | 55,233 | `ae0e3c739db3a34d3457063d999de6a7` |
| `phase5_6_model_validation.md` | `working/63/phase5_6_model_validation.md` | 52,320 | `d9b50b4bb8e40e2f8e0c54e465248e17` |
| `phase7_8_graphs_consistency.md` | `working/63/phase7_8_graphs_consistency.md` | 43,652 | `cd992ee30d79648cac61c2245946c7c6` |
| `phase9_10_domain_robustness.md` | `working/63/phase9_10_domain_robustness.md` | 97,410 | `425342cb57e370ddb9cefa58a0281cfe` |
| `phase11_reviewer_simulation.md` | `working/63/phase11_reviewer_simulation.md` | 107,073 | `296dfac22c3dbee7432243b8efd06048` |
| `phase12_verification_log.md` | `working/63/phase12_verification_log.md` | 18,529 | `5c1291f4e74cc81ae804d8096f1b88fe` |

## Files written in this phase (new, not copies)

| File | What it is |
|---|---|
| `README.md` | Delivery index (headlines with qualifications, licence, contents, reproduce/verify instructions). |
| `Verification_Checklist.md` | Phase 14 full QC record (per-deliverable PASS/FAIL with measured values). |
| `build_log.md` | This file. |
| `verification_log.md` | Phase 14 QC summary (points to `Verification_Checklist.md` for the full record). |
| `SHA256SUMS.txt` | SHA-256 checksums for every file in `Alg/` except itself, computed **after** all other files were final. |

## Differences from the 58–62 pattern (deliberate, recorded)

1. **`results_summary.csv` is shipped.** Projects 58–62 did not ship their consolidated results CSV. The Phase 13/14/15 task for Project 63 explicitly names `results_summary.csv` as part of the delivery structure, so it is included (32,930 B, 189 data rows + header, provenance column). Recorded in the README and in `Verification_Checklist.md` §1 deliverable 14 / §4.
2. **`build_log.md` and `verification_log.md` are shipped.** The task names them as part of the delivery structure; Projects 58–62 carried the same information inside `phase12_verification_log.md` and `Verification_Checklist.md`. Both are present here as well, so nothing is lost.
3. **Figures folder is `graphs/`** (the 58–62 pattern name), not `figures/` — the PNGs are byte-identical to `working/63/final/figures/`.

## What was NOT done in this phase

- The final notebook was **not** re-executed (Phase 12 delivered run 4 stands: 2,699.3 s, 0 errors).
- The paper was **not** rebuilt (Phase 22 builds stand; byte-identical copies).
- No source file under `working/63/` or `~/workspace/kaggle-original/63-cotton-leaf-disease/` was modified, overwritten, or deleted. Originals re-verified 10/10 md5 OK after this phase's work (see `verification_log.md`).
- Nothing was sent to Kaggle or GitHub.
