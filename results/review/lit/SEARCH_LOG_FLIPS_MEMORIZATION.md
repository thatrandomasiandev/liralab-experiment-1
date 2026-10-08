# Search log — noisy-label memorization

**Read/search date:** 2026-10-07  
**Scope:** C1–C3 in `results/review/NOVELTY_VERDICT_FLIPS.md`.  
**Surfaces:** Google-Scholar-targeted web search, general web search, Exa (until its free endpoint rate-limited), OpenReview, PMLR, NeurIPS proceedings, Springer, IEEE records, and arXiv/ar5iv. A transport or quota failure is not an empty result.

## Queries actually run

1. `site:scholar.google.com noisy label memorization deep networks Zhang Arpit Co-teaching early learning regularization small loss`
2. `site:scholar.google.com "Understanding deep learning requires rethinking generalization" noisy labels memorization Zhang 2017`
3. `site:scholar.google.com Arpit closer look memorization deep networks noisy labels 2017 forgotten examples`
4. `site:scholar.google.com Co-teaching robust training deep neural networks extremely noisy labels small-loss 2018`
5. `site:scholar.google.com Early-Learning Regularization noisy labels Liu 2020 memorization`
6. `site:scholar.google.com noisy labels "fraction" memorized predictions equal noisy label figure`
7. Exa: `Seminal and recent papers on deep neural networks memorizing random or noisy labels, early learning, small-loss selection, and the fraction or timing of corrupted labels fitted`
8. Exa: `primary papers deep neural networks memorization noisy labels fraction noisy labels fitted learned forgotten small-loss selection`
9. `deep learning noisy labels oracle remove exactly corrupted labels oracle clean subset baseline upper bound test accuracy`

## Opened and retained

- Zhang et al. (ICLR 2017), OpenReview abstract and paper record: arbitrary random labels can be fit. This establishes capacity, not the PbRL measurement.
- Arpit et al. (ICML 2017), PMLR abstract and main paper: networks learn simple/shared patterns before memorizing noise.
- Han et al. (NeurIPS 2018), proceedings paper plus the algorithm description in ELR §2: two networks exchange small-loss examples.
- Toneva et al. (ICLR 2019), §§3–4 and Figures 3/5: corrupted examples are disproportionately forgotten; removal order matters.
- Liu et al. (NeurIPS 2020), full main paper, especially Figure 1 and §§3–4: explicitly counts corrupted examples whose predictions equal the wrong labels, and ELR suppresses that memorization.
- Song et al. (IEEE TNNLS 2023), abstract and taxonomy sections: survey of noisy-label methods and noise assumptions.
- Oyen et al. (NeurIPS 2022), full main paper and supplement: matched noise rates can differ sharply by corruption geometry.
- Zhang et al. (TPAMI 2024), BadLabel abstract, Figure 1, and §§3.1–3.4: coherent far-boundary flips can be unusually destructive.

## Exclusions

- Pappu et al. (2024), `Measuring memorization in RLHF for code completion`: policy regurgitation of strings, not a reward model reproducing preference flips.
- Papers that only improve classification accuracy under synthetic label noise, without measuring memorization, filtering, or noise geometry, were not used in the verdict.
- Exa rate-limited after the first broad batches. Later coverage used publisher/proceedings and web surfaces.

## Search-supported limit

The classification literature pre-empts “deep networks can memorize noisy labels” and the idea of counting predictions equal to corrupted labels. It does not establish the C1 rates for a frozen preference reward model, the matched-accuracy C2 teacher contrast, or C3’s downstream oracle intervention.
