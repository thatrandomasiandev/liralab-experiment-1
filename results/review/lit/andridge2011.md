# Andridge 2011 — fixed-effects imputation in cluster trials

**Citation:** Rebecca R. Andridge. “Quantifying the impact of fixed effects modeling of clusters in multiple imputation for cluster randomized trials.” *Biometrical Journal*, 2011.  
**URL:** https://pmc.ncbi.nlm.nih.gov/articles/PMC3124925/ ; DOI 10.1002/bimj.201000140  
**Read:** 2026-10-18; PMC full text, §§1, 4, and 7.  
**Quality:** trust.

## Decisive result

Ignoring clusters was already known to inflate Type I error (Taljaard et al. 2008, as cited in §1). Andridge’s own result is the convenient alternative: imputing with fixed effects for cluster makes the multiple-imputation variance of a group mean positively biased, and the bias is larger at small intraclass correlations.

## Quote

§1: “if ICCs are larger, ignoring the clustering will lead to severe inflation of the Type I error.” §7: fixed-effects imputation “can lead to severe overestimation of variance of group means, and that the overestimation is more severe for small cluster sizes and small ICCs.”

## Label-dependence claim

The ignore-versus-model contrast is cited, not proved, here. Andridge’s theorem is fixed-effects dummies versus random effects. Both mistakes move the variance while the analysis target is a mean. Scholar Labs’ “impute ignoring clusters vs impute with clusters” is looser than this paper.
