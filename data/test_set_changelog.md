# Test set changelog

The test set in `data/test_set.jsonl` was frozen before the main run (git tag `test-set-frozen`). After the freeze, the only allowed change is correcting a reference answer found to be wrong. Every such correction is logged here with the date, the question ID, the old and new reference, and the reason.

| Date | Question ID | Old reference | New reference | Reason |
|---|---|---|---|---|
| 2026-12-04 | Q019 | RhinoInsight has an average score of 50.00 on the DeepResearch Bench (RACE). | RhinoInsight has an average score of 50.92 on the DeepResearch Bench (RACE). | The draft reference took the last value (50.00) of the RhinoInsight row in the page-8 table, which is not the overall score. Page 2 states "RhinoInsight reaches 50.92 on the DeepResearch Bench (Du et al., 2025) on the RACE evaluation". Found while reviewing a robustness answer; checked against the PDF and confirmed by the reviewer. Scores that use the reference (context precision, context recall, factual correctness) were recomputed for Q019; the earlier scores remain in the log, marked as superseded. |
