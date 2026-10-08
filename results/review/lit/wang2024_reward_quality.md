# Wang et al. 2024 — reward modeling by data quality

**Citation:** Binghai Wang et al. “Reward Modeling Requires Automatic Adjustment Based on Data Quality.” Findings of EMNLP 2024.  
**URL:** https://aclanthology.org/2024.findings-emnlp.234.pdf  
**Read:** 2026-10-07; abstract, §§3.1–3.4, preference-strength construction, and label-flip/label-smoothing experiments.  
**Quality:** provisional-to-trust — peer-reviewed empirical work, but preference quality is estimated rather than known from planted flips.

## Decisive result

An ensemble-voting “preference strength” separates likely incorrect, ambiguous, and normal pairs. The method flips likely wrong labels, smooths ambiguous labels, and adds an adaptive margin. The paper reports that low-strength data can actively degrade held-out reward-model performance.

## C1–C3

- **C1 — partly pre-empts the claim that ambiguous/wrong preference data should be measured and treated differently.** No exact planted-flip reproduction rate.
- **C2 — partial taxonomy overlap.** Incorrect versus ambiguous preferences are separated, but not compared at matched realized accuracy in downstream RL.
- **C3 — no exact oracle ceiling.**

This is the closest LLM reward-model analogue to type-specific preference handling.
