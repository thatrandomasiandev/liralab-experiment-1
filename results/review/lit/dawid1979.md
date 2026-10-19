# Dawid & Skene 1979 — observer error rates by EM

**Citation:** A. P. Dawid and A. M. Skene. “Maximum Likelihood Estimation of Observer Error-Rates Using the EM Algorithm.” *Applied Statistics* 28(1):20–28, 1979.  
**URL:** https://doi.org/10.2307/2346806  
**Read:** 2026-10-18; JSTOR scan at https://crowdsourcing-class.org/readings/downloads/ml/EM.pdf ; summary, §1, and §2.  
**Quality:** trust.

## Decisive result

The true response is missing data. EM estimates each observer’s error rates and the marginal probability of the true response together. Conditional independence given the true response is an assumption, and the authors say it is restrictive.

## Quote

§2: “The responses given by a single patient to successive clinicians or to repeated questioning by a single clinician are independent, given the true response. Further, all patients respond independently.” They add: “The restrictive nature of these assumptions should be carefully noted.”

## Label-dependence claim

Joint inference of latent truth and observer reliability: yes. Preserved posterior dependence among corrected labels: no. The likelihood factors given the truth and the error rates.
