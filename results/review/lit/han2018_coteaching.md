# Han et al. 2018 — Co-teaching

**Citation:** Bo Han et al. “Co-teaching: Robust Training of Deep Neural Networks with Extremely Noisy Labels.” NeurIPS 2018.  
**URL:** https://proceedings.neurips.cc/paper/2018/hash/a19744e268754fb0148b017647355b7b-Abstract.html  
**Read:** 2026-10-07; proceedings abstract/method and the algorithm description in Liu et al. 2020 §2.  
**Quality:** trust.

## Decisive result

Two networks select small-loss examples for one another, exploiting the tendency for clean examples to be learned before noisy ones. This is an important ancestor of RIME’s sample selection and TREND’s tri-teaching.

## C1–C3

- **C1 — partly pre-empts the intervention family.** Small-loss filtering to limit memorization is established. It does not report preference-RM flip reproduction.
- **C2 — does not touch.** Its benchmark noise types are not the matched-accuracy PbRL contrast.
- **C3 — partly motivates an oracle-filter control but does not run the proposed downstream decomposition.**

**Non-claim:** RIME/TREND-style filtering is not a new general idea; the PbRL-specific measurement is the possible delta.
