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

## Flip-claim audit (2026-10-07)

**URL:** https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/d82c8d1619ad8176d665453cfb2e55f0-Paper-round1.pdf  
**Read:** 2026-10-07; §3.2, teacher definitions, Figure 2, and evaluation discussion.

B-Pref compares Mistake at epsilon 0.1 with stochastic Bradley–Terry preferences at beta 1, one irrationality at a time. Figure 2 shows both wrong-label teachers degrade PEBBLE and PrefPPO, but the comparison is at fixed teacher parameters and does not report realized teacher accuracy. It therefore does not pre-empt C2.

- **C1:** supplies the teacher and protocol; no reward-model flip-reproduction rate.
- **C2:** partial precedent for comparing teacher families, not matched-accuracy comparison.
- **C3:** no exact-flip removal or correction ceiling.
