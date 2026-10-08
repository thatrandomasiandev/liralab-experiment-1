# Oyen et al. 2022 — shape of label noise

**Citation:** Diane Oyen, Michal Kucer, N. Hengartner, Har Simrat Singh. “Robustness to Label Noise Depends on the Shape of the Noise Distribution.” NeurIPS 2022.  
**URL:** https://proceedings.neurips.cc/paper_files/paper/2022/file/e7a217c3389b323fe156046ed3aa1e0e-Paper-Conference.pdf  
**Read:** 2026-10-07; full main paper, Claim 3.7, Table 1, Figures 2 and 4–6, plus supplemental Figure S2.  
**Quality:** trust.

## Decisive result

At matched noise rates, corruption geometry changes robustness. GapMin targets nearest-boundary points; GapMax targets farthest/high-posterior-gap points. GapMax can be worst at low rates because coherent high-margin flips create a new noisy boundary.

## C1–C3

- **C1 — no direct overlap.**
- **C2 — partly pre-empts the broad idea.** “Noise type matters beyond rate” and “high-margin flips can be unusually harmful” are established in classification. It does not study pairwise reward learning, match realized teacher accuracy, or measure collapse.
- **C3 — does not touch.**

**Contradiction/limit:** other studies find boundary noise worse in binary tasks. Margin alone is not a monotone harm index; concentration and target coherence also matter.
