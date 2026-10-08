# Lim et al. 2025 — human-like clustered label noise

**Citation:** Gordon Lim, Stefan Larson, Kevin Leach. “Robust Testing for Deep Learning using Human Label Noise.” DeepTest workshop at ICSE 2025, pp. 21–28.  
**URL:** https://arxiv.org/html/2412.00244  
**Read:** 2026-10-07; §§I–V, Figures 1–6, Table I, and conclusion.  
**Quality:** provisional — peer-reviewed workshop, three seeds, and a tuned embedding/clustering construction.

## Decisive result

At matched rates, tested noisy-label methods perform worse under clustered feature-space corruption than under polynomial margin-diminishing boundary noise. Reported CIFAR-10 degradation ranges are 4.54–8.96 points at 35% noise and 13.90–30.11 at 70%.

## C1–C3

- **C1 — does not touch.**
- **C2 — partial corroboration only.** Clustered corruption can exceed boundary-centered corruption, but the evidence is provisional and not PbRL.
- **C3 — does not touch.**
