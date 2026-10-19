# Drechsler 2015 — multilevel imputation, rigor versus simplicity

**Citation:** Jörg Drechsler. “Multiple Imputation of Multilevel Missing Data—Rigor Versus Simplicity.” *Journal of Educational and Behavioral Statistics* 40(1):69–95, 2015.  
**URL:** https://doi.org/10.3102/1076998614563393  
**Read:** 2026-10-18; abstract, introduction, and the random-intercept section of the full HTML.  
**Quality:** trust.

## Decisive result

The comparison is fixed-effects dummies for clusters against a multilevel imputation model, not “ignore clusters” against “model clusters.” Cluster effects and the between-cluster variance can be substantially biased under the dummy imputation. Fixed-effect coefficients usually are not. The bias depends on the missingness rate, the intraclass correlation, and the cluster size.

## Quote

Introduction: procedures in standard software “assume that observations are independent and ignore intercluster correlations.” Abstract: “the bias for the random effects can be substantial while the bias for the fixed effects will be negligible in most real-data situations.”

## Label-dependence claim

Supports “the imputation has to be as rich as the analysis,” including clustering. It is the dummy-indicator arm, the same third procedure Andridge studies. It is not Bailey’s ignore-versus-random-effects contrast.
