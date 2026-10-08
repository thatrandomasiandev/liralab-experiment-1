# Search log — noisy and robust preference-based RL

**Read/search date:** 2026-10-07  
**Surfaces:** Scholar-targeted web, general web, Exa, arXiv, OpenReview, PMLR, NeurIPS, ICRA/project pages, and official repositories.

## Queries actually run

1. `site:scholar.google.com preference based reinforcement learning noisy preferences RIME TREND SURF RUNE robust oracle clean labels`
2. `site:scholar.google.com preference-based reinforcement learning noisy preferences robust RIME SURF RUNE TREND`
3. `site:arxiv.org preference-based reinforcement learning noisy labels robust preferences RIME TREND 2024 2025 2026`
4. `site:openreview.net noisy preference reinforcement learning robust RIME SURF RUNE TREND`
5. `site:proceedings.mlr.press preference-based reinforcement learning noisy preferences robust`
6. `"RIME" "filter precision" noisy preferences OR "filter recall" preference reinforcement learning`
7. `"oracle-cleaned" preference-based reinforcement learning noisy labels`
8. `B-Pref Mistake Stoc teacher comparison table accuracy noisy preference Walker`
9. `TREND noisy preferences "clean label ratio" Figure 5 precision recall`
10. Exa: `Preference-based reinforcement learning robust to noisy preferences RIME TREND SURF RUNE label filtering flipped labels oracle clean upper bound`
11. `preference reinforcement learning "oracle" remove noisy preferences upper bound clean labels downstream return`
12. `2025 2026 robust preference-based reinforcement learning noisy preferences TREND SARA R3M feature-dependent noise`

## Opened and retained

- B-Pref, §3.2 and Figure 2: defines Mistake and stochastic Bradley–Terry teachers and compares them at fixed parameters, not matched realized accuracy.
- SURF (ICLR 2022): pseudo-label confidence filtering for feedback efficiency; no known-flip accounting.
- RUNE (ICLR 2022): reward uncertainty drives exploration; not a noisy-label detector.
- RIME (ICML 2024), full paper and official code/spec: KL-based keep/flip decisions and warm start; return curves and component ablations, but no exact-flip reproduction or detection confusion matrix.
- Bukharin et al. R³M (NeurIPS 2024), §5.1 and Figure 1: stochastic near-tie, myopic, and high-margin “irrational” corruption; parameter sweeps are not matched on realized teacher accuracy.
- TREND (ICRA 2025), §§IV–V and Figure 5: selected-set clean-label ratio on Hammer is precision-like, but recall and per-flip identity are absent.
- Li et al. (arXiv 2026), feature-dependent PbRL noise: compares uniform and margin-targeted corruption at nominal rates, not matched realized accuracy.
- SARA (2025 submission), Table 1: random 20% flips and true-reward Oracle IQL; the oracle is not exact-flip removal.
- Mandal et al. (AISTATS 2025) and Xie et al. (ICML 2025): corruption-robust offline methods without C1–C3 measurements.

## Four required checks

1. **Fraction of true flips reproduced by the reward model:** not found.
2. **Filter precision and recall against realized flips:** TREND reports selected-set clean ratio only; no paper reports both.
3. **Teacher/noise types matched on realized accuracy:** not found. B-Pref, R³M, and Li et al. compare types without this match.
4. **Exact-flip-removal downstream upper bound:** not found. “Oracle” usually means true scalar reward, clean teacher labels, or true-reward offline RL.

## Limits

“Not found” is restricted to indexed work discoverable on 2026-10-07 and the terminology above. Unindexed manuscripts or differently named corruption-attribution studies may exist. Exa rate-limited after initial searches; the later pass used primary publisher and proceedings pages.
