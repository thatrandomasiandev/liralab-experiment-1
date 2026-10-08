# Li et al. 2026 — feature-dependent noise in PbRL

**Citation:** Yuxuan Li, Harshith Reddy Kethireddy, Srijita Das. “Evaluating Feature Dependent Noise in Preference-based Reinforcement Learning.” arXiv:2601.01904.  
**URL:** https://arxiv.org/html/2601.01904v2  
**Read:** 2026-10-07; §§3–4, noise definitions, Tables 1/2/7/8, Figure 4, and additional-domain appendices.  
**Quality:** provisional-to-weak — directly relevant 2026 preprint, but not peer-reviewed and setup/reporting ambiguities remain.

## Decisive result

The paper compares uniform corruption with structured and margin-dependent preference noise. Its margin condition targets the epsilon fraction nearest the current reward-model boundary. Conditions share nominal corruption fractions; they are not matched on realized preference accuracy. RIME is not uniformly best under feature-dependent noise.

## C1–C3

- **C1 — does not report exact flip reproduction.**
- **C2 — partly pre-empts the closest design.** A direct PbRL comparison of uniform versus margin-targeted corruption already exists. The surviving gap is accuracy matching, stochastic Bradley–Terry near-tie noise, the Walker/Mistake protocol, and collapse/return inference.
- **C3 — does not touch.**

Because this is the closest direct threat, the paper should discuss it even if later review weakens its empirical authority.
