# Li, Rubinstein & Cohn 2019 — EBCC

**Citation:** Yuan Li, Benjamin I. P. Rubinstein, and Trevor Cohn. “Exploiting Worker Correlation for Label Aggregation in Crowdsourcing.” ICML 2019, PMLR 97:3886–3895.  
**URL:** http://proceedings.mlr.press/v97/li19i/li19i.pdf  
**Read:** 2026-10-18; abstract, §§4.2–4.4.  
**Quality:** trust for the correlation model; the inference does not keep the joint posterior.

## Decisive result

A mixture of intra-class reliabilities induces inter-worker correlation. Inference is mean-field variational Bayes. On 17 datasets, EBCC with \(M=10\) has mean accuracy 84.5%, against 83.4% for iBCC-MF.

## Quote

§4.2: “Although worker labels are still assumed to be independently generated under subtypes.” §4.4: point estimates “lose the uncertainty information. Therefore, we favor a fully Bayesian inference algorithm, and adopt a mean-field variational approach.”

## Label-dependence claim

Worker correlation in the generative model: yes. Preserved dependence in the approximate posterior over labels: no. The Scholar Labs grouping of EBCC with Dawid–Skene as joint posterior inference overstates the inference.
