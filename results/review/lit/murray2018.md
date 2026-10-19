# Murray 2018 — multiple imputation review

**Citation:** Jared S. Murray. “Multiple Imputation: A Review of Practical and Theoretical Findings.” *Statistical Science*, 2018. The opened text is the arXiv preprint, which says “Submitted to Statistical Science.”  
**URL:** https://arxiv.org/pdf/1801.04058 ; DOI 10.1214/18-STS644  
**Read:** 2026-10-18; abstract, §§3.3–3.4, and §4.1.  
**Quality:** trust.

## Decisive result

Proper imputation needs the between-imputation variance to match the variance of the repeated completed-data estimate. That fails if the imputation plugs in a point estimate. The fix is to draw the imputation parameter from its posterior and then draw the missing values given that parameter.

## Quote

§4.1: “Methods that do not appropriately reflect both sources of uncertainty tend to violate (3.8) and underestimate the between-imputation variance, yielding standard errors that are too small.” Equation (4.1) is the integral \(P(Y_{\mathrm{mis}}\mid Y_{\mathrm{obs}})=\int P(Y_{\mathrm{mis}}\mid\theta,Y_{\mathrm{obs}})P(\theta\mid Y_{\mathrm{obs}})\,d\theta\).

## Label-dependence claim

This is the established mechanism. Shared parameter uncertainty is what couples the imputed values. Drawing them independently given a plugged-in \(\theta\) drops that coupling and understates variance.
