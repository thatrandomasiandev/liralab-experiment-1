# Search log — gauge-neutral proposal

**Date:** 2026-10-03  
**Agent:** literature, gauge-neutral case (`results/GAUGE_NEUTRAL_CASE.md`) plus the memorization reading (`results/GAUGE_MEMORIZATION_RESULTS.md`).  
**Rule:** every query below was actually run. Top hits are titles the tool returned, not a model’s paraphrase of the field. Full-read notes live next to this file. Abstract-only screens are marked.

arXiv API calls used `http://export.arxiv.org/api/query` via `curl -G`. Python `urllib` failed TLS verification against that host, so those eight attempts returned no hits and are logged as transport failures, not as empty literature.

---

## A. Named papers (downloaded and read)

| Query | Tool | Top hit used |
|-------|------|----------------|
| Marx, Calmon, Ustun, Predictive Multiplicity, arXiv:1909.06677 | curl PDF | ICML 2020 PDF, 17 pp. → `marx2020.md` |
| Rashomon Capacity, NeurIPS 2022 | arXiv id 2202.07052 was **wrong** (Tuddenham et al., gradient orthogonalisation). NeurIPS proceedings PDF `ba4caa85ecdcafbf9102ab8ec384182d` | Hsu & Calmon, 14 pp. → `hsu2022_rashomon.md` |
| D’Amour et al., Underspecification, arXiv:2011.03395 | curl PDF | 60 pp. → `damour2020.md` |
| Eisenstein et al., Helping or Herding, arXiv:2312.09244 | curl PDF | COLM 2024, 24 pp. → `eisenstein2023.md` |
| Skalse et al., arXiv:2203.07475 | local PDF already in `pdfs/` | → gauge section added to `skalse2023.md` |
| Gleave et al., EPIC, arXiv:2006.13900 | curl PDF | ICLR 2021 → `gleave2021_epic.md` |
| AdvPO, arXiv:2403.05171 | curl PDF | Zhang, Ton, Shen, Wang, Liu → `advpo2024.md` |
| APPO, arXiv:2503.05306 | curl PDF | Kang & Oh, ICLR 2025 → `appo2025.md` |
| Sail into the Headwind, arXiv:2412.09544 | curl PDF | Rashidinejad & Tian → `headwind2024.md` |
| Reward Model Selection Crisis, arXiv:2512.23067 | curl PDF | Rezk et al. → `rmcrisis2025.md` |
| Zhan et al. offline PbRL, arXiv:2305.14816 | curl PDF | ICLR 2024 FREEHAND → `zhan2024.md` |
| RIME, arXiv:2402.17257 | local PDF | gauge section added to `cheng2024_rime.md` |
| PreferenceEKF, arXiv:2609.04066 | local PDF | gauge section added to `zhou2026_preferenceekf.md` |
| What do Reward Models Memorize?, arXiv:2607.24484 | curl PDF | Verhoeven, Mishra, Shutova → `rm_memorize2026.md` |
| Verma & Kambhampati, arXiv:2302.08733 | curl PDF | AAAI 2023 workshop → `verma2023_init.md` |
| InfoRM, arXiv:2402.09345 | curl PDF after it appeared in the detector query | CSI section read → `infrm2024.md` |

---

## B. Required topic searches

### B1. Rashomon sets or predictive multiplicity on reward models, RLHF, or PbRL

1. **WebSearch** `site:scholar.google.com Rashomon predictive multiplicity reward model RLHF preference-based reinforcement learning`  
   Scholar’s HTML did not return a Rashomon paper. Visible hits were Gao et al. on reward-model overoptimization, Bai et al. RLHF, Lee et al. RLAIF, Casper et al. open problems in RLHF, and unrelated reward-curation pages. No title containing Rashomon or predictive multiplicity.

2. **Exa** “Rashomon set or predictive multiplicity applied to reward models, RLHF, or preference-based reinforcement learning, 2020–2026.”  
   Hits that are actually about multiplicity:
   - Hsu & Calmon, Rashomon Capacity, NeurIPS 2022 (full-read).
   - Chen et al., dropout exploration of Rashomon sets, ICLR 2024 (classification; not full-read).
   - Haghighat, Anahideh & Rudin, *Resolving Predictive Multiplicity for the Rashomon Set*, AAAI 2026 / arXiv:2601.09071 (classification reconciliation; not full-read).
   - Workshop position paper, *Position: Beyond the Single Solution — The Rashomon Effect in Reinforcement Learning*, OpenReview id `O6RkhuyVOI` (2026 AAAI workshop). Defines an RL Rashomon set as policies with similar return and different behavior. Not a reward-model result. Not full-read.
   - The same query also returned unrelated PbRL theory (multi-option preferences, quantile RMs). Those are not multiplicity papers.

3. **arXiv API** `all:Rashomon AND all:reward` → **n=0**.  
4. **arXiv API** `all:Rashomon AND all:RLHF` → **n=0**.  
5. **arXiv API** `all:"predictive multiplicity" AND all:reward` → 5 hits, none about reward models. Top: *Multi-Reward GRPO for Stable and Prosodic Single-Codebook TTS LLMs* (2511.21270); *Neural Keyphrase Generation via Reinforcement Learning* (1906.04106); *Optimizing Safe and Aligned Language Generation: A Multi-Objective GRPO Approach* (2503.21819). False friends of the word “multiplicity” / “reward.”  
6. **arXiv API** `all:"predictive multiplicity" AND all:RLHF` → 1 hit, the same GRPO paper (2503.21819).  
7. **arXiv API** `all:Rashomon AND all:preference` → recent Rashomon-set enumeration papers (PRAXIS 2606.00202, CASHomon 2603.15321, SORTeD 2511.03344, *Amazing Things Come From Having Many Good Models* 2407.04846) plus *Embracing Ambiguity* (2504.15211). None is a preference-based reward model.  
8. **arXiv API** `ti:Rashomon AND all:classification` → *Equally Good, Yet Different: Benchmarking Rashomon sets in AutoML* (2609.36970); *The Impact of Stochasticity on the Rashomon Effect* (2609.32934); *Translating the Rashomon Effect to Sequential Decision-Making Tasks* (2512.17470). The last is abstract-screened in `rashomon_sequential2025.md`.

**Reading of this block:** I found no paper that applies predictive multiplicity or Rashomon capacity to a reward model, to RLHF, or to preference-based RL. The sequential and “Rashomon in RL” hits are about policies, not about rewards consistent with one preference set.

### B2. Adversarial rewards constrained by preference likelihood

1. **WebSearch** `site:arxiv.org adversarial reward preference likelihood constrained RLHF`  
   Returned PDFs/pages for: *Provably Mitigating Overoptimization in RLHF* (2405.16436, RPO: SFT loss as an adversarial regularizer; authors not taken from this fetch); *Adversarial Preference Optimization* (2311.08045, APO, RM–LLM game with KL on the preference model); APPO (2503.05306, full-read); a 2026 offline constrained-RLHF dual method (2604.00200); GANPO latent regularization (2601.22083).

2. **arXiv API** `all:adversarial AND all:reward AND all:preference AND all:likelihood` → EnergyFlow (2605.00623), RPO (2405.16436), a DDC/IRL survey (2608.24362), *Reinforcement Learning from User Feedback* (2505.14946).

3. **arXiv API** `all:adversarial AND all:"Bradley-Terry" AND all:reward` → *Differentially Private Reward Estimation with Preference Feedback* (2310.19733); *Finding the Signal in the Spam* (2608.10045); an unrelated video benchmark (2605.03475).

Full-read of the two the proposal names: AdvPO and APPO. Zhan’s FREEHAND is the explicit likelihood confidence set. RPO and APO were abstract/page-screened: both are minimax or KL-regularized alignment objectives, not a neutral constraint on one unidentified direction.

### B3. Invariance or neutrality constraints on policy updates

1. **Exa** “invariance or neutrality constraint on policy updates with respect to unidentified reward directions.”  
   Top substantive hits: Hejna & Sadigh, Inverse Preference Learning (NeurIPS 2023; regularizes the implicit reward because Bradley–Terry is shift-invariant); Skalse et al. (full-read); the rest of the page was Skalse’s invariance lattice, which we already cover.

2. **arXiv API** `all:"policy optimization" AND all:reward AND all:invariance AND all:preference` → Pairwise PPO (2310.00212); EPIC (2006.13900, full-read); MAPL multi-objective preference locomotion (2606.25398); meta-learned reward shaping for RLHF (2607.26094).

No hit described a dual constraint that holds the policy’s value fixed along the worst unidentified reward direction and free elsewhere. IPL’s regularizer picks one representative of the shift invariance. EPIC removes shaping for comparison. Skalse characterizes tolerance. None of these is Claim C.

### B4. Detecting whether a learned reward is safe to freeze or optimize

1. **Exa** “detecting whether a learned reward model is safe to freeze or optimize.”  
   Hits: *Reward Auditor* (suitability under input perturbations; arXiv record via Exa, not full-read); EvalStop (2606.04145, needs downstream eval scores; already in the earlier null-space review); Fluri et al. on error–regret mismatch (already full-read as `fluri2024.md` in the prior pass).

2. **arXiv API** `all:"reward model" AND all:freeze AND all:preference` → Tiny Reward Models (2507.09973); token-level inference-time alignment (2510.21794); *Pretrain Value, Not Reward* (2502.16944); an audit residualization paper (2609.24194); small-LM agent robustness (2607.25091). None is a freeze-safety test for a PbRL reward.

3. **arXiv API** `ti:"reward" AND all:overoptimization AND all:detect` → EvalStop (2606.04145); **InfoRM (2402.09345)**, full-read of the CSI section → `infrm2024.md`; a quality-estimation-as-reward MT paper (2401.12873).

CSI is the closest detector I found. It is not χ. See the note.

### B5. Memorization of noisy preference labels and downstream RL

1. **WebSearch** `memorization noisy preference labels reward model downstream reinforcement learning`  
   Hits that were then opened: *What do Reward Models Memorize?* (2607.24484, full-read); PRISM, shortcut mitigation in preference reward learning (NeurIPS 2025, not full-read); Eisenstein (full-read); RIME (full-read); PrefMoE (2605.00384, MoE under noisy heterogeneous preferences, abstract-level).

2. **arXiv API** `all:memorization AND all:"reward model"` → Verhoeven et al. (2607.24484); **Pappu, Porter, Shumailov & Hayes, *Measuring memorization in RLHF for code completion* (2406.11715)**, abstract screen → `pappu2024_rlhf_memorization.md`; the other hits (T1, RPO retrieval, PrivMedChat, manifolds) do not study preference-label memorization.

3. **arXiv API** `ti:memorization AND all:RLHF` → only 2406.11715.

4. **arXiv API** `all:"noisy preferences" AND all:"preference-based"` → RIME (2402.17257); **TREND (2505.06079)**; Pareto rewards from noisy preferences (2505.11864); a contextual-bandit paper; *Provably Robust DPO* (2403.00409); two others. TREND’s abstract: tri-teaching among three reward models plus 1–3 demonstrations, aimed at filtering noise up to 40% on manipulation tasks. Abstract only. It is another denoising method, not a measurement of where memorized flips sit.

5. **arXiv API** `all:"flipped" AND all:preference AND all:"reward model"` → residualization audit (2609.24194); meta-reweighted DPO under noisy labels (2607.09796); DynaCF shortcut counterfactuals (2606.09043); *The Flip Side of RLHF* (2605.30888, SAVE: on-policy value-anchored labels to keep training the RM; abstract only); two unrelated “flip” papers. SAVE adds on-policy labels. It is not a study of memorizing the flips one already has.

6. **arXiv API** `all:"mistake" AND all:teacher AND all:PEBBLE` → **n=0**.

### B6. Run-to-run variability of failure in preference-based RL

1. **Exa** “seed-to-seed or run-to-run variability of failure in preference-based reinforcement learning PEBBLE.”  
   Hit: Verma & Kambhampati, arXiv:2302.08733 (full-read). The page was otherwise general PbRL.

2. **arXiv API** `all:"preference-based reinforcement learning" AND all:variance AND all:seed` → **n=0**.  
3. **arXiv API** `all:PEBBLE AND all:seed AND all:Walker` → HTTP 429, no parse. Not evidence of absence.

Verma is the only paper in this log that states seed-level swing of a PEBBLE reward fit as the object of study. Gridworld, initialization, not a Mistake-teacher collapse and not a numerics replica.

---

## C. Transport failures (not empty searches)

Eight `urllib` requests to `export.arxiv.org` failed with `CERTIFICATE_VERIFY_FAILED` before any XML was returned. The same strings were retried with curl where they mattered; those retries are the rows above. Later curl calls to the API returned HTTP 429 on:

- `all:"reward" AND all:"null space" AND all:preference`
- `ti:"canonical" AND all:"reward function" AND all:preference`
- `all:underspecification AND all:"reward model"`
- `all:PEBBLE AND all:seed AND all:Walker`
- `ti:"Rashomon Capacity"` (the NeurIPS PDF had already been downloaded)

I did not invent hits for the 429s.

---

## D. What this log does not contain

No CARC, no run logs, no checkpoints. PDFs and extracted text are under `pdfs/` and `txt/`, gitignored.
