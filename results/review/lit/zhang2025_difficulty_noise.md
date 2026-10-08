# Zhang et al. 2025 — difficulty versus noise

**Citation:** Kuan Zhang et al. “Handling Label Noise via Instance-Level Difficulty Modeling and Dynamic Optimization.” NeurIPS 2025.  
**URL:** https://proceedings.neurips.cc/paper_files/paper/2025/file/429e7b31625a8b7839f9e4d6e2aa9bb9-Paper-Conference.pdf  
**Read:** 2026-10-07; abstract, §§1–3, Figure 1, Table 1, and §5.  
**Quality:** trust, but indirect for the harm ordering.

## Decisive result

Boundary-near hard examples and far-boundary noisy examples have different learning dynamics. Easy noisy points can be consistently predicted incorrectly, while hard clean points fluctuate. Margin is therefore not a sufficient noise diagnosis.

## C1–C3

- **C1 — partly motivates temporal diagnostics.**
- **C2 — partly pre-empts a scalar margin explanation.** Hardness and corruption must be separated.
- **C3 — does not touch.**
