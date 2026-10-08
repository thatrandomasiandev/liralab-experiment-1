# Literature notes index (Prompt B)

Full-read notes for null-space drift novelty check. PDFs live in `pdfs/` (not necessarily git-tracked). Extracted text in `txt/` for search.

| Shortname | Paper | C1 | C2 | C3 |
|-----------|-------|----|----|-----|
| [skalse2023](skalse2023.md) | Skalse et al. ICML 2023 | partial | none | none |
| [zhu2023](zhu2023.md) | Zhu–Jordan–Jiao ICML 2023 | full static | partial | partial |
| [wolf2025](wolf2025.md) | Wolf–Kirk–Musolesi 2025 | partial | none | none |
| [fluri2024](fluri2024.md) | Fluri et al. ICML 2025 | partial | none | none |
| [karwowski2023](karwowski2023.md) | Karwowski et al. 2023 | partial | none | none |
| [hu2023_qpa](hu2023_qpa.md) | Hu et al. QPA ICLR 2024 | partial | none | partial |
| [kadokawa2025_dapper](kadokawa2025_dapper.md) | DAPPER | partial | none | partial |
| [cheng2024_rime](cheng2024_rime.md) | RIME ICML 2024 | none | none | none |
| [hatgis2025_pbrr](hatgis2025_pbrr.md) | PBRR | none | none | partial |
| [zhang2026_evalstop](zhang2026_evalstop.md) | EvalStop | none | none | none |
| [zhou2026_preferenceekf](zhou2026_preferenceekf.md) | PreferenceEKF (O30) | none | none | partial |
| [hwang2026_recouple](hwang2026_recouple.md) | ReCouPLe | none | none | none |
| [lee2021_pebble](lee2021_pebble.md) | PEBBLE | substrate | — | baseline |
| [lee2021_bpref](lee2021_bpref.md) | B-Pref | protocol | — | — |
| [xiong2024](xiong2024.md) | Xiong et al. ICML 2024 | partial | none | partial |
| [coverage_improve2026](coverage_improve2026.md) | Kim et al. arXiv 2601.08421 | partial | none | none |
| [ocrm2025](ocrm2025.md) | Ackermann et al. OCRM | partial | none | none |
| [senior2025](senior2025.md) | SENIOR | none | none | partial |

See also: [SEARCH_LOG.md](SEARCH_LOG.md), [../NOVELTY_VERDICT.md](../NOVELTY_VERDICT.md).

## Gauge-neutral pass (2026-10-03)

Claims A/B/C and the memorization question. Search trail: [SEARCH_LOG_GAUGE.md](SEARCH_LOG_GAUGE.md). Verdict: [../NOVELTY_VERDICT_GAUGE.md](../NOVELTY_VERDICT_GAUGE.md).

| Note | Paper | A | B | C | Memorization |
|------|-------|---|---|---|--------------|
| [marx2020](marx2020.md) | Predictive multiplicity | none | partial | none | none |
| [hsu2022_rashomon](hsu2022_rashomon.md) | Rashomon Capacity | none | partial | none | none |
| [damour2020](damour2020.md) | Underspecification | partial | partial | none | none |
| [eisenstein2023](eisenstein2023.md) | Helping or Herding | partial | partial | none | none |
| [skalse2023](skalse2023.md) | Invariance / partial ID | partial | none | partial | none |
| [gleave2021_epic](gleave2021_epic.md) | EPIC | none | none | none | none |
| [advpo2024](advpo2024.md) | AdvPO | none | partial | partial | none |
| [appo2025](appo2025.md) | APPO | none | none | partial | none |
| [headwind2024](headwind2024.md) | Sail into the Headwind | none | none | partial | none |
| [rmcrisis2025](rmcrisis2025.md) | RM selection crisis | partial | none | none | none |
| [zhan2024](zhan2024.md) | Offline PbRL pessimism | partial | none | partial | none |
| [cheng2024_rime](cheng2024_rime.md) | RIME | none | none | none | partial |
| [zhou2026_preferenceekf](zhou2026_preferenceekf.md) | PreferenceEKF | none | partial | none | none |
| [rm_memorize2026](rm_memorize2026.md) | What do RMs memorize? | none | none | none | partial |
| [verma2023_init](verma2023_init.md) | Reward init / seed swing | partial | none | none | partial (seeds) |
| [infrm2024](infrm2024.md) | InfoRM / CSI | none | partial | none | none |
| [pappu2024_rlhf_memorization](pappu2024_rlhf_memorization.md) | RLHF code memorization | none | none | none | none (abstract screen) |
| [rashomon_sequential2025](rashomon_sequential2025.md) | Rashomon → sequential decisions | none | none | none | none (abstract screen) |


## Flipped-preference pass (2026-10-07)

Claims C1–C3 and search trails:

- [SEARCH_LOG_FLIPS_MEMORIZATION.md](SEARCH_LOG_FLIPS_MEMORIZATION.md)
- [SEARCH_LOG_FLIPS_PBRL.md](SEARCH_LOG_FLIPS_PBRL.md)
- [SEARCH_LOG_FLIPS_RLHF_DPO.md](SEARCH_LOG_FLIPS_RLHF_DPO.md)
- [SEARCH_LOG_FLIPS_NOISE_TYPE.md](SEARCH_LOG_FLIPS_NOISE_TYPE.md)

Verdict: [../NOVELTY_VERDICT_FLIPS.md](../NOVELTY_VERDICT_FLIPS.md).

| Note | Paper | C1 | C2 | C3 |
|------|-------|----|----|----|
| [zhang2017_noisy_label_memorization](zhang2017_noisy_label_memorization.md) | Random-label fitting | partial | none | none |
| [arpit2017_memorization](arpit2017_memorization.md) | Learning before memorization | partial | partial | none |
| [han2018_coteaching](han2018_coteaching.md) | Co-teaching | partial | none | partial |
| [liu2020_elr](liu2020_elr.md) | Early-learning regularization | partial | none | partial |
| [toneva2019_forgetting](toneva2019_forgetting.md) | Example forgetting | partial | partial | partial |
| [bukharin2024_r3m](bukharin2024_r3m.md) | R³M | partial | partial | none |
| [huang2025_trend](huang2025_trend.md) | TREND | partial | none | none |
| [li2026_feature_noise_pbrl](li2026_feature_noise_pbrl.md) | Feature-dependent PbRL noise | none | partial | none |
| [park2022_surf](park2022_surf.md) | SURF | none | none | none |
| [liang2022_rune](liang2022_rune.md) | RUNE | none | none | none |
| [raychowdhury2024_rdpo](raychowdhury2024_rdpo.md) | Robust DPO | partial | partial | none |
| [liang2025_ropo](liang2025_ropo.md) | ROPO | partial | partial | none |
| [kong2024_perpcorrect](kong2024_perpcorrect.md) | PerpCorrect | partial | none | partial |
| [wang2024_reward_quality](wang2024_reward_quality.md) | Preference-strength RM treatment | partial | partial | none |
| [patel2024_paradox_preference](patel2024_paradox_preference.md) | Paradox of Preference | partial | partial | partial |
| [frenay2014_label_noise_survey](frenay2014_label_noise_survey.md) | Label-noise taxonomy | none | partial | none |
| [song2023_noisy_label_survey](song2023_noisy_label_survey.md) | Noisy-label survey | partial | partial | none |
| [zhang2021_pmd](zhang2021_pmd.md) | PMD noise | none | partial | none |
| [drory2020_noise_concentration](drory2020_noise_concentration.md) | Noise concentration | none | partial | none |
| [gu2023_instance_noise](gu2023_instance_noise.md) | Instance-noise simulation | none | partial | none |
| [zhang2024_badlabel](zhang2024_badlabel.md) | BadLabel | none | partial | none |
| [lim2025_human_label_noise](lim2025_human_label_noise.md) | Clustered human-like noise | none | partial | none |
| [zhang2025_difficulty_noise](zhang2025_difficulty_noise.md) | Difficulty versus noise | partial | partial | none |
| [natarajan2013_noisy_labels](natarajan2013_noisy_labels.md) | Class-conditional noise | none | partial | none |
| [oyen2022_noise_shape](oyen2022_noise_shape.md) | Noise-shape robustness | none | partial | none |
| [menon2018_instance_noise](menon2018_instance_noise.md) | Boundary-consistent noise | none | partial | none |
