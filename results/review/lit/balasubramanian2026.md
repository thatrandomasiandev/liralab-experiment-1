# Balasubramanian, Podkopaev & Kasiviswanathan 2026 — dependence-aware label aggregation

**Citation:** Krishnakumar Balasubramanian, Aleksandr Podkopaev, and Shiva Prasad Kasiviswanathan. “Dependence-Aware Label Aggregation for LLM-as-a-Judge via Ising Models.” arXiv:2601.22336, 29 Jan 2026.  
**URL:** https://arxiv.org/pdf/2601.22336  
**Read:** 2026-10-18; abstract, §1, and §§3.1–3.2.  
**Quality:** provisional — preprint, not peer-reviewed. Too close to omit.

## Decisive result

Conditional independence can pick the wrong Bayes label when the per-annotator marginals are correct. In the Curie–Weiss example the marginals are exactly \(1/2\) for every judge and both classes, so a product-of-marginals predictor ignores the votes and keeps the prior risk. The Bayes rule, using the dependence, drives risk to 0 as the number of judges grows. Section 3.2 extends the separation to slightly informative marginals.

## Quote

Abstract: “methods based on conditional independence can flip the Bayes label despite matching per-annotator marginals.” §3.1: “The CI-predictor replaces the true joint likelihood by a product of these one-dimensional marginals.”

## Label-dependence claim

This is the closest statement of “correct marginals, wrong dependence, miscalibrated posterior.” The dependence is among judges on one item (shared models, prompts, failure modes). It is not repeated labels from one human annotator, and it is not a Bradley–Terry reward posterior.
