# Patel et al. 2024 — Paradox of Preference

**Citation:** Arkil Patel et al. “The Paradox of Preference: A Study on LLM Alignment Algorithms and Data Acquisition Methods.” COLM 2024, Insights Workshop.  
**URL:** https://aclanthology.org/2024.insights-1.16.pdf  
**Read:** 2026-10-07; §3.3, Table 4, and §3.4.  
**Quality:** provisional — workshop evidence, but directly contradictory and worth reporting.

## Decisive result

In the studied LLM setup, DPO trained with 25% synthetic flip noise outperforms clean-data DPO on the reported evaluation, and conservative DPO is consistently worse than DPO across the tested configurations. The authors explicitly call this contrary to cDPO’s expected stability.

## C1–C3

- **C1 — contradicts a broad monotone narrative.** More fitted flips or more injected noise need not monotonically reduce every downstream metric.
- **C2 — partial warning.** Noise amount alone does not determine performance, but no margin-dependent matched-accuracy comparison is run.
- **C3 — warns that an oracle-cleaned condition need not be the empirical maximum.**

Therefore C3 should be called an oracle correction/removal reference, not an absolute return ceiling.
