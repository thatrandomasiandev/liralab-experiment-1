# D’Amour et al. 2020 — Underspecification

**Citation:** Alexander D’Amour, Katherine Heller, Dan Moldovan, and coauthors. *Underspecification Presents Challenges for Credibility in Modern Machine Learning.* arXiv:2011.03395v2 (24 Nov 2020).  
**PDF:** `pdfs/damour2020.pdf` (main text through the discussion; case-study sections 5–8 read for claim scope, not re-derived).  
**Quality:** trust for the definition and the stress-test design. It is a multi-domain empirical argument, not a theorem. The PDF’s editor field is blank; treat it as the widely cited arXiv paper, not as a venue I have not verified.

## Exact claims

1. “An ML pipeline is underspecified when it can return many predictors with equivalently strong held-out performance in the training domain” (Abstract, p. 2).
2. Formal version: many predictors \(f\) in a set \(F^\star\) achieve similar predictive risk on the training distribution \(P\), so a pipeline that only checks iid risk “will return an arbitrarily chosen predictor from this class” (pp. 3–4).
3. Those predictors “can behave very differently in deployment domains.” The authors insist this “is a distinct failure mode from previously identified issues arising from structural mismatch between training and deployment domains” (Abstract, p. 2; restated in the discussion, p. 29).
4. The practical signature they use is between-seed variation on stress tests (ImageNet corruptions, ObjectNet, medical imaging, NLP, EHR, genomics) while iid accuracy stays tight. Example: ResNet-50 ensemble accuracy 0.759 (0.001) on ImageNet versus 0.259 (0.002) on ObjectNet, with much larger member disagreement on ObjectNet (Tables 1–2, p. 14).
5. “substantively important aspects of the decisions are determined by arbitrary choices such as the random seed used for parameter initialization” (discussion, p. 29).

## Setting and method

Standard supervised pipelines. Same specification and training data; vary seed, initialization, or other underspecified choices; compare iid holdout with a stress test. No preference likelihood, no reward, no policy gradient.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **partial** | They own the sentence “equal held-out performance, arbitrary representative, different deployment behavior,” and they separate that from a pure train/test mismatch story (Abstract, p. 2). They do not derive *which* direction is unidentified. Their deployment gap is a shift in \(P\). Claim A says the progress direction is weakly identified *even when the two policies occupy the same region*, because on-policy pairs cancel the shared component. That mechanism is not in this paper. |
| **B** | **partial as a warning, none as a statistic** | Seed-to-seed stress-test spread is their detector. It needs a stress distribution and, in the vision cases, labels on that distribution. It is not a search inside a likelihood ball, and it is not computed from the training pairs alone. |
| **C** | **none** | No correction. The discussion asks pipelines to “explicitly account for underspecification” (Abstract, p. 2) without specifying a neutral update. |
| **Memorization** | **none** | Seed sensitivity is attributed to underspecified inductive bias, not to memorizing flipped labels. |

## What we must cite / not reinvent

Cite D’Amour for underspecification as a named failure mode, and for the claim that iid equivalence does not control deployment behavior. Do not cite them for common-mode cancellation or for a freeze-time score.
