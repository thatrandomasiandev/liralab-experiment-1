# Search log — label-noise type and margin

**Read/search date:** 2026-10-07  
**Question:** Is “noise near the boundary is less harmful than blatant/high-margin flips” established?  
**Surfaces:** Scholar-targeted web, general web, arXiv/ar5iv, NeurIPS proceedings/supplements, Springer, IEEE metadata, BMVC, and ICSE workshop pages.

## Queries actually run

1. `site:scholar.google.com classification instance dependent label noise decision boundary near boundary less harmful high margin mislabeled examples`
2. `site:scholar.google.com classification label noise decision boundary high margin flips less harmful`
3. `site:scholar.google.com "instance-dependent label noise" survey symmetric asymmetric boundary margin`
4. `site:scholar.google.com "boundary label noise" classification harmful margin`
5. `site:scholar.google.com label noise "classification margin" mislabeled examples high confidence`
6. `classification label-noise survey symmetric uniform class-dependent asymmetric instance-dependent boundary ambiguity noise taxonomy`
7. `experimental comparison same noise rate boundary-dependent label noise versus uniform or high-margin label flips classification accuracy`
8. `"polynomial margin diminishing" label noise Zhang paper`
9. `"Robustness to Label Noise Depends on the Shape" GapMax Table 1 decision boundary`
10. `label flip high confidence easy examples versus ambiguous boundary examples same corruption rate classification harmful empirical study`
11. `"Evaluating and Enhancing Label-noise Learning" BadLabel authors venue 2023`
12. `"An Instance-Dependent Simulation Framework for Learning with Label Noise" authors venue`

## Opened and retained

- Frénay & Verleysen (IEEE TNNLS 2014), taxonomy: uniform, class-dependent, and feature/instance-dependent noise are distinct.
- Menon et al. (Machine Learning 2018), Definition 4 and Theorem 2: boundary-consistent noise can preserve posterior ordering under restrictive binary assumptions.
- Zhang et al. (ICLR 2021), PMD definition/theory: permits arbitrary noise near the boundary but bounds it away from the boundary.
- Drory et al. (BMVC 2020), Figures 1/4: locally concentrated noise is more damaging than scattered noise in the studied setting.
- Oyen et al. (NeurIPS 2022), Claim 3.7 and Figures 4–6: GapMax high-margin flips can be worst at low rates because they induce a new noisy boundary.
- Gu et al. (Machine Learning 2023), §4.2: boundary-centered instance-dependent noise is worse than random in binary tasks but can be less harmful in multiclass tasks where confusions remain semantically local.
- Zhang et al. (TPAMI 2024), BadLabel: coherent far-boundary clusters can be substantially harder than symmetric or conventional IDN.
- Lim et al. (DeepTest 2025): clustered feature-space noise is worse than PMD in its experiments, but this is provisional workshop evidence.

## Verdict on the premise

The literature does **not** establish a monotone rule based on margin alone:

- boundary noise can be most damaging when those examples determine the separator;
- coherent high-margin/far-boundary flips can create a competing decision region and be worse;
- scattered high-margin contradictions can remain isolated and easy to reject.

The established fact is narrower: harm depends on margin, local concentration, target coherence, class structure, model, and mitigation—not aggregate accuracy alone. This partly pre-empts C2’s broad motivation but not the matched-accuracy PbRL result.

## Limits

Classification margins are not preference-return margins, and classification test error is not downstream policy return. These papers justify controls and cautious wording; they do not establish C2 in Walker.
