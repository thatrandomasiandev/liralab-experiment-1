# Lüdtke, Robitzsch & Grund 2017 — multilevel multiple imputation

**Citation:** Oliver Lüdtke, Alexander Robitzsch, and Simon Grund. “Multiple imputation of missing data in multilevel designs: A comparison of different strategies.” *Psychological Methods* 22(1):141–165, 2017.  
**URL:** https://simongrund1.github.io/publications/pdf/Luedtke_etal_2017_PM.pdf ; DOI 10.1037/met0000096  
**Read:** 2026-10-18; abstract and the opening derivation of the single-level bias.  
**Quality:** trust.

## Decisive result

A single-level normal imputation, which ignores the nesting, biases intraclass correlations downward and can bias multilevel regression coefficients. Dummy indicators for groups are not a free repair when groups are small or the intraclass correlation is low. A multivariate linear mixed-effects imputation was the only strategy that stayed valid under most of their conditions.

## Quote

Abstract: “ignoring the multilevel structure in the imputation may lead to substantial negative bias in estimates of intraclass correlations as well as biased estimates of regression coefficients in multilevel models.”

## Label-dependence claim

This is the “impute ignoring clusters” arm, stated directly. The harm they measure is bias in variance components and coefficients, not a preference-label posterior.
