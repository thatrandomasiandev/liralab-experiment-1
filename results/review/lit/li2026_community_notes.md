# Li & Bakker 2026 — LLM Community Notes on X

**Citation:** Haiwen Li and Michiel A. Bakker. “AI Fact-Checking in the Wild: A Field Evaluation of LLM-Written Community Notes on X.” arXiv:2604.02592v3, 19 Aug 2026.  
**URL:** https://arxiv.org/pdf/2604.02592  
**Read:** 2026-10-18; abstract, Table 1, and Supplementary Information A.1.  
**Quality:** provisional — preprint field evaluation. The Bradley–Terry line is an analysis choice, not a methods contribution.

## Decisive result

On X Community Notes, a Bradley–Terry logistic model with standard errors clustered by rater says the LLM note was preferred in 54.4% of non-tied within-rater comparisons (\(\beta=0.178\), SE \(=0.035\), \(z=5.10\)). The main rating regression (Table 1, Model 3) uses two-way cluster-robust standard errors by note and rater.

## Quote

Supplementary A.1: “Excluding ties, a Bradley-Terry logistic model with standard errors clustered by rater indicates that the LLM note was preferred in 54.4% of non-tied comparisons.”

## Label-dependence claim

This is a real use of rater-clustered standard errors on a Bradley–Terry logit. It does not make that practice a methods literature, and it does not study posterior dependence among corrected labels.
