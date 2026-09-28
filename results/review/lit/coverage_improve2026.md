# Coverage improvement of on-policy preference learning (arXiv 2601.08421)

**Citation:** (authors per PDF) *Coverage Improvement and Fast Convergence of On-policy Preference Learning.* arXiv:2601.08421.  
**PDF:** `pdfs/coverage_improve2026.pdf` (full-read).  
**Quality:** provisional (very recent theory). Close hit from search Q6.

## Setting

On-policy DPO / preference learning theory. Argues each policy update moves into a region with **better** coverage of the target, yielding faster rates than offline fixed-reference sampling.

## Overlap

**Partial tension with C1’s rhetoric, not a pre-emption.** Their “coverage” is about identifying the optimal *policy/preference ranking* under on-policy batches in LLM DPO — not about BT feature-difference span of segment pairs in PEBBLE windows. They celebrate on-policy sampling; we show a failure mode when both segments come from the *same* recent window so shared drift cancels.

Still cite: reviewers will ask; answer = different coverage object (policy-optimal actions vs \(\mathrm{span}\{\Delta g\}\)).
