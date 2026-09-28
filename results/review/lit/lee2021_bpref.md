# Lee et al. 2021 — B-Pref

**Citation:** Lee, Smith, Abbeel. *B-Pref: Benchmarking Preference-Based Reinforcement Learning.* NeurIPS Datasets & Benchmarks 2021. arXiv:2111.03026.  
**PDF:** `pdfs/lee2021_bpref.pdf` (full-read).  
**Quality:** trust. **Our teacher / eval harness.**

## Setting

Benchmark for PbRL with scripted teachers encoding irrationalities: Mistake (ε flips), Stoch, Skip, Equal, Myopic, etc. Locomotion + manipulation; metrics under teacher mismatch.

## Exact claims

1. Need a common PbRL benchmark with non-ideal teachers.
2. SOTA methods that look good on perfect teachers degrade under Mistake/Stoc/etc.
3. Releases code (B-Pref) used by PEBBLE follow-ons (QPA, RIME, us).

## Overlap with C1–C3

**None** as a method paper. Defines the Mistake teacher and Walker-style tasks we use. Cite as experimental protocol, not competitor.
