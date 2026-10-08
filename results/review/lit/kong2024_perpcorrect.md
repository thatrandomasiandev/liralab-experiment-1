# Kong et al. 2024 — PerpCorrect

**Citation:** Keyi Kong, Xilie Xu, Di Wang, Jingfeng Zhang, Mohan Kankanhalli. “Perplexity-aware Correction for Robust Alignment with Noisy Preferences.” NeurIPS 2024.  
**URL:** https://papers.nips.cc/paper_files/paper/2024/file/31a57804448363bcab777f818f75f5b4-Paper-Conference.pdf  
**Read:** 2026-10-07; abstract, §§1–3, Figures 1–2, noise model, and limitations.  
**Quality:** trust.

## Decisive result

PerpCorrect uses perplexity-difference distributions and about 50 clean validation pairs to classify likely clean/noisy preferences, then swaps responses for predicted noisy pairs. Its synthetic condition independently flips pair directions.

## C1–C3

- **C1 — partly pre-empts detection-and-correction.** It does not measure whether a separately trained reward model reproduces each known flip.
- **C2 — does not touch margin-dependent versus uniform noise.**
- **C3 — partial practical comparator only.** Estimated correction is not an exact oracle-correction arm or RIME ceiling share.

Phase 2 should include PerpCorrect-style correction as an external method comparator only if the required clean validation set is available and counted.
