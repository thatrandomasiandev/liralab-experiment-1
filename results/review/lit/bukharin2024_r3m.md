# Bukharin et al. 2024 — R³M

**Citation:** Alexander Bukharin, Ilgee Hong, Haoming Jiang, Zichong Li, Qingru Zhang, Zixuan Zhang, Tuo Zhao. “Robust Reinforcement Learning from Corrupted Human Feedback.” NeurIPS 2024.  
**URL:** https://proceedings.neurips.cc/paper_files/paper/2024/file/e04101138a3c94544760c1dbdf2c7a2d-Paper-Conference.pdf  
**Read:** 2026-10-07; abstract, §§3–5, Theorem 4.4/Remarks 4.9–4.10, §5.1 definitions, Figure 1, and §5.2.  
**Quality:** trust — peer-reviewed NeurIPS paper, theory plus ten-seed robotics experiments.

## Decisive result

R³M jointly estimates reward and sparse instance-specific preference perturbations with an L1-regularized likelihood. In robotics it compares:

- stochastic Bradley–Terry noise, concentrated where true differences are unclear;
- myopic preferences;
- “irrational” flips deliberately assigned to the largest true-return gaps.

Figure 1 reports normalized returns across these types and rates. Figure 2/related analysis gives outlier enrichment, not precision/recall.

## C1–C3

- **C1 — partly pre-empts robust-outlier attribution, not reproduction.** It identifies likely corrupt pairs and improves return, but does not report the fraction whose wrong direction the RM predicts.
- **C2 — strong partial pre-emption.** Near-tie stochastic versus blatant high-margin noise is already an explicit experimental taxonomy. The remaining gap is matching realized teacher accuracy and testing downstream collapse under the same PEBBLE/Walker protocol.
- **C3 — does not touch.** No exact realized-flip removal/relabel arm or practical-method share of that intervention.

The paper must be cited before any claim that comparing near-tie and blatant preference noise is itself new.
