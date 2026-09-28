# Literature search log — null-space drift (Prompt B)

**Agent:** Literature (B)  
**Date:** 2026-09-28  
**Scope:** closed-loop coverage failures; Σ_D^{-1} confidence widths; optimism/pessimism online RLHF; active queries by policy-improvement direction; query coverage / on-policy / policy-to-policy PbRL; info-gain vs direction-targeted selection (O31).

Rule: every query logged with date, tool, and top hits. Full-read close hits get a `results/review/lit/<shortname>.md` note.

---

## Q1 — Skalse invariance / partial identifiability

- **Query:** `Skalse Invariance in Policy Optimisation and Partial Identifiability ICML 2023 arxiv`
- **Tool:** WebSearch
- **Top hits:** PMLR v202/skalse23a; Berkeley PDF; arXiv 2203.07475
- **Action:** Full-read PMLR PDF → `skalse2023.md`

## Q2 — Zhu–Jordan–Jiao principled RLHF

- **Query:** `Zhu Jordan Jiao Principled Reinforcement Learning with Human Feedback ICML 2023 arxiv`
- **Tool:** WebSearch
- **Top hits:** arXiv 2301.11270; PMLR v202/zhu23f
- **Action:** Full-read PMLR PDF (arxiv abstract-only redirect was 2 pages) → `zhu2023.md`

## Q3 — Wolf / Kirk / Musolesi RM overoptimisation

- **Query:** `Wolf Kirk Musolesi reward model overoptimisation iterated RLHF 2025 arxiv`
- **Tool:** WebSearch
- **Top hits:** arXiv 2505.18126 (v1/v2)
- **Action:** Full-read PDF → `wolf2025.md`

## Q4 — Cheng RIME

- **Query:** `Cheng RIME Robust Preference-based Reinforcement Learning with Noisy Preferences arxiv 2024`
- **Tool:** WebSearch
- **Top hits:** arXiv 2402.17257; ICML 2024 PMLR v235/cheng24k
- **Action:** Full-read PDF → `cheng2024_rime.md`

## Q5 — EvalStop

- **Query:** `EvalStop Zhang arxiv 2606.04145 early stopping reward model`
- **Tool:** WebSearch
- **Top hits:** arXiv 2606.04145; Workday PDF mirror
- **Action:** Full-read PDF → `zhang2026_evalstop.md`

## Q6 — Closed-loop coverage / on-policy preference failures

- **Query:** `closed-loop preference queries coverage failure on-policy reward model drift arxiv 2023..2026`
- **Tool:** WebSearch
- **Top hits:**
  1. Coverage Improvement and Fast Convergence of On-policy Preference Learning — arXiv 2601.08421 (**close; full-read**)
  2. Off-Policy Corrected Reward Modeling (OCRM) — arXiv 2507.15507 (**close; full-read**)
  3. DPO survey arXiv 2410.15595 (survey only; not full-read)
  4. Trajectory-mixed supervision arXiv 2602.03073 (tangential; abstract skim)
- **Action:** Full-read 2601.08421 → `coverage_improve2026.md`; full-read 2507.15507 → `ocrm2025.md`

## Q7 — Xiong optimism / pessimism online RLHF

- **Query:** `Xiong online RLHF iterative preference learning optimism pessimism coverage arxiv`
- **Tool:** WebSearch
- **Top hits:**
  1. Xiong et al. Iterative Preference Learning… arXiv 2312.11456 / ICML 2024 (**full-read PDF already downloaded**)
  2. Online Iterative RLHF with General Preference Model arXiv 2402.07314 (related; HTML skim)
- **Action:** Full-read Xiong → `xiong2024.md`

## Q8 — Active queries by policy-improvement direction

- **Query:** `active preference learning query selection policy improvement direction uncertainty PbRL arxiv`
- **Tool:** WebSearch
- **Top hits:**
  1. Hu et al. QPA arXiv 2305.17400 (already on list)
  2. SENIOR arXiv 2506.14648 — motion-distinction + preference-guided exploration (**close; full-read**)
  3. No paper found that scores queries by ⟨Δg, U m⟩ or “uncertainty along policy-improvement direction” as our steer score
- **Action:** Full-read SENIOR → `senior2025.md`

## Q9 — Σ_D^{-1} feature coverage / confidence widths

- **Query:** `feature coverage Sigma_D^{-1} confidence width preference reward learning Bradley-Terry`
- **Tool:** WebSearch
- **Top hits:** Zhu et al. 2023 (canonical); privacy/RLHF notes citing ‖ϕ‖_{Σ_D^{-1}}; RewardUQ / PURM (UQ variants, not closed-loop κ)
- **Action:** Confirms O7: static soft null space ≡ known Σ_D^{-1} width; no κ-style unchecked-gain share found

## Q10 — Direct arXiv PDF fetches (no search)

| arXiv / source | Paper | Status |
|----------------|-------|--------|
| 2406.15753 | Fluri et al. Perils of optimizing learned rewards | full-read |
| 2310.09144 | Karwowski et al. Goodhart’s law in RL | full-read |
| 2305.17400 | Hu et al. QPA | full-read |
| 2505.06357 | Kadokawa et al. DAPPER | full-read |
| 2510.13036 | Hatgis-Kessell et al. PBRR | full-read |
| 2609.04066 | Zhou & Bıyık PreferenceEKF | full-read |
| 2603.04861 | Hwang et al. ReCouPLe | full-read |
| 2106.05091 | Lee et al. PEBBLE | full-read |
| 2111.03026 | Lee et al. B-Pref | full-read |

## Queries that returned **no** full C1–C3 pre-emption

| Phrasing | Result |
|----------|--------|
| “unchecked gain share” preference RM | no hits matching κ |
| “null-space drift” preference RL | no prior paper with this name/mechanism package |
| info-gain vs drift-spanning / cross-time archive queries | QPA/DAPPER/SENIOR/PreferenceEKF use on-policy, policy-to-policy, or InfoGain — none score |⟨Δg, U m⟩| |

---

## Close hits full-read beyond the original list

| Shortname | Why close |
|-----------|-----------|
| `xiong2024` | Online iterative RLHF; optimism/pessimism; coverage |
| `coverage_improve2026` | On-policy coverage *improvement* (opposite framing to our blind-spot claim) |
| `ocrm2025` | Off-policy corrected RM under policy shift |
| `senior2025` | Query selection + preference-guided exploration in PbRL |

---

## Personal literature store

Updated after this pass:
- `literature/topics/nullspace-drift-pbrl.md`
- paper notes under `literature/papers/` for key citations
- `literature/INDEX.md` row for null-space drift topic
