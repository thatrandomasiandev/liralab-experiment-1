# Chen et al. 2013 — Crowd-BT

**Citation:** Xi Chen, Paul N. Bennett, Kevyn Collins-Thompson, and Eric Horvitz. “Pairwise Ranking Aggregation in a Crowdsourced Setting.” WSDM 2013, pp. 193–202.  
**URL:** http://www.cs.cmu.edu/~pbennett/papers/wsdm2013-preference-chen-et-al.pdf ; DOI 10.1145/2433396.2433420  
**Read:** 2026-10-18; abstract and §§1–3.  
**Quality:** trust.

## Decisive result

Crowd-BT puts an annotator quality \(\eta_k\) inside Bradley–Terry. \(\eta_k=1\) recovers Bradley–Terry, \(\eta_k=0.5\) is a spammer whose pairs drop out, and \(\eta_k=0\) is a malicious annotator whose labels are flipped.

## Quote

§3: “For a perfect annotator with \(\eta_k=1\), \(\Pr(o_i\succ_k o_j)\) will reduce to the Bradley-Terry model. For a spammer with \(\eta_k=0.5\), \(\Pr(o_i\succ_k o_j)\equiv 0.5\).”

## Label-dependence claim

Joint estimation of ranking scores and annotator quality on pairwise labels: yes. This is the Bradley–Terry ancestor of Dawid–Skene. It does not study the posterior dependence among corrected labels after \(\eta_k\) is integrated out.
