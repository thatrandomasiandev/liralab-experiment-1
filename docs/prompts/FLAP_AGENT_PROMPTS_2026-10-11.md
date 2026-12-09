# FLAP agent prompts — 2026-10-11

This file supersedes `docs/prompts/POLAR_AGENT_PROMPTS_2026-10-10.md`. POLAR is retired as the method. Its blind-spot analysis lives on as diagnosis in phase-2 Amendment 2.

Each prompt is self-contained. Paste one prompt into one fresh session opened at the repo root. Every session must follow `.cursor/rules/`.

## The method in one paragraph (shared reference for every prompt)

FLAP (Flip-Aware Pessimism) wraps any reward model trained with a Bradley–Terry loss on pairwise preferences. It returns a corrected reward that the policy (or a best-of-n selector) uses everywhere, including after the label budget runs out.

**Inputs.** Let g(x) = ∂r̂(x)/∂θ_last be the gradient of the reward at a step x with respect to the reward model's last-layer parameters. It is taken through any output nonlinearity, for example the tanh in BPref.

**Per-label quantities.** For label i:
- Δ_i = Σ_{x∈σ_i^1} g(x) − Σ_{x∈σ_i^0} g(x), with the sign oriented by the stored label.
- H = Σ_j q_j(1−q_j) Δ_j Δ_jᵀ + λI is the Gauss–Newton Hessian of the BT loss on the last layer. The damping λ follows a rule fixed in the spec.
- d_i(x) = g(x)ᵀ H⁻¹ Δ_i (with the sign fixed by the derivation) is the one-step Newton change in r̂(x) if label i were reversed.
- p_i is the probability that label i is flipped. It is computed out of sample: a K-fold model that never trained on label i, plus one noise rate ε̂ fit by EM.

**Corrected reward.** Precompute:
- v = H⁻¹ Σ_i p_i s_i Δ_i
- M = H⁻¹ (Σ_i p_i(1−p_i) Δ_i Δ_iᵀ) H⁻¹

Then:

r_FLAP(x) = r̂(x) + g(x)ᵀ v − z · sqrt(g(x)ᵀ M g(x)), with z = 1.64 fixed.

Scoring a step costs O(d²) however many labels there are.

**The three comparators that make the novelty testable.** Each uses the same g, H and z:
- ZHU: r̂ − z·sqrt(gᵀ H⁻¹ g). Statistical-noise pessimism that does not model flips.
- SANDWICH: Huber–White, with M replaced by H⁻¹(Σ (q̂_i − y_i)² Δ_iΔ_iᵀ)H⁻¹ using in-sample residuals. This is the blind-spot comparator.
- ENSLCB: ensemble mean − z·ensemble std.

## Order and gates

| # | Prompt | Starts | Gate |
|---|--------|--------|------|
| P0 | Determinism copy bookkeeping | Only if determinism files are copied before Stage B | — |
| P1 | Full-text novelty check for FLAP | Now | Kill rule inside |
| P2 | Amendment 2 addendum (age strata, run-to-run spread) | **Now, before `tools/phase2_stage_a_copy.sh` runs** | — |
| P3 | FLAP theory note and toy check | Now | — |
| P4 | FLAP implementation in BPref | Now (no runs) | — |
| P5 | Offline replay on existing runs (exploratory) | After P4's core module exists | **Gates all new compute (P8–P10)** |
| P6 | Tier 1 baselines and environments | Now (no runs) | — |
| P7 | Tier 2 offline PbRL with real human labels | Now (setup); runs after P5 passes | — |
| P8 | Tier 3 LLM best-of-n overoptimization | Now (setup); runs after P5 passes | — |
| P9 | Phase-3 pre-registration (all tiers) | After P1, P3, P5, P6 report | Locks after the Amendment 2 verdict |

## GPU assignment (CARC Discovery unless stated)

- **Tier 1, walker_walk: P100 only.** The phase-2 arms ran on P100, and reusing them as baselines depends on matching hardware.
- **Tier 1, other tasks:** one GPU type per task, shared by every arm of that task. P9 picks the type from measured throughput and SU cost.
- **Tier 2:** A40 or L40S (`--gpus-per-task=a40:1` or `l40s:1`).
- **Tier 3:** A100 80 GB (`--gpus-per-task=a100:1 --constraint=a100-80gb`). Colab Pro is the backup. A run on Colab or on different hardware forms its own stratum and is never pooled silently.
- **P5:** CPU only.
- **Limits:** at most 36 GPUs per user at once. Every job writes its GPU type into `versions.json`.

## Rules for every prompt

- No agent runs `ssh`, `sbatch`, `scp` or Colab jobs. Scripts are written for Josh to run.
- No agent opens a phase-2 `train.csv`, `eval.csv`, `causal_window.csv` or `reward_update_metrics.csv` for any arm.
- No agent reads a reward or return field from a phase-2 file unless an amendment explicitly permits it.
- Archive reward fields (`r_flat`) may be used only to score results, never as inputs to training or to the method.

---

## P0 — Determinism copy bookkeeping (only if copying before Stage B)

```
Read results/PHASE2_PREREG.md §3 and §5, results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md, results/review/PHASE2_BLINDING_LOG.md and tools/phase2_determinism_copy.sh.

Josh ran `bash tools/phase2_determinism_copy.sh` before Stage B. It copied 16 files into BPref/exp/. The train.csv files among them are opened only in the last Stage B slot.

1. Add a dated entry to results/review/PHASE2_BLINDING_LOG.md. It lists the 16 paths exactly as the script printed them (Josh pastes the listing) and states that they were copied and not opened.
2. List every file and line in tools/, nsd/ and tests/ that Stage A or Stage B will run and that globs train.csv or *.csv under BPref/exp without filtering by experiment tag. Change nothing; report the list to Josh.
3. Commit with a one-sentence message.

Do not open, read, hash or print any determinism train.csv.
```

---

## P1 — Full-text novelty check for FLAP

Run this in a session with web and paper access.

```
Check whether FLAP is novel enough to claim at NeurIPS, ICML or ICLR. Read full texts and quote the section behind every verdict. FLAP is defined in docs/prompts/FLAP_AGENT_PROMPTS_2026-10-11.md ("The method in one paragraph"). Read that first.

CLAIMS UNDER TEST
N1. A pessimistic reward lower bound whose uncertainty comes from per-label flip probabilities, through the flip influence d_i(x) = g(x)ᵀH⁻¹Δ_i, rather than from statistical noise in the reward parameters.
N2. Using out-of-sample flip probabilities in place of in-sample residuals inside a sandwich-type uncertainty. The claim is that residual-weighted (Huber–White) uncertainty is blind to memorized flips.
N3. Applying that bound to every state the policy or selector queries, after the label budget is spent, as a drop-in wrapper for any BT-trained reward model, at O(d²) per query independent of label count.
N4. Evidence that ensemble disagreement fails under memorized flips because every member fits the same flipped label.

MUST READ IN FULL
- Mandal, Nika, Kamalaruban, Singla, Radanovic, Corruption Robust Offline RL with Human Feedback (arXiv 2402.06734, AISTATS 2025). Closest theory. What is the uncertainty set, and is it per-label?
- Nika et al., Corruption-robust Offline Multi-agent RLHF (PMLR v300, AISTATS 2026).
- Zhu, Jordan, Jiao 2023, Principled RLHF with pairwise or K-wise comparisons; Zhan et al. 2023, Provable offline PbRL. Confirm their penalty is a Fisher/elliptical bonus with no flip model.
- Coste et al. 2024, reward model ensembles against overoptimization; Eisenstein et al. 2023, reward model ensembles and underspecification ("herding"); RUNE (Liang et al. 2022).
- Min et al. 2025, Understanding Impact of Human Feedback via Influence Functions (arXiv 2501.05790). Influence on LLM reward models. Detection only, or also used in optimization?
- Gao, Schulman, Hilton 2023, Scaling laws for reward model overoptimization; any 2024–2026 overoptimization paper that uses influence functions, Laplace or last-layer uncertainty, or label-noise-aware pessimism.
- Last-layer Laplace or neural-linear reward uncertainty in RLHF (for example "Bayesian reward models" papers, 2024–2026).
- Certified robustness to label flipping in supervised learning (Rosenfeld et al. 2020 and follow-ups). Same idea, different use?
- Huber–White sandwich estimators under label noise; any statistics paper that replaces residual weights with flip posteriors.
- RIME (2402.17257), MCP, R3M, TREND (2505.06079), SARA (2506.12529), TriTrust-PBRL (2601.18751), QPA (2305.17400), Tien et al. (2204.06601).
- Forward citations of Mandal 2024, Zhu 2023 and Coste 2024, 2024–2026.

FOR EVERY PAPER, ANSWER
(a) Does the uncertainty model label flips per label?
(b) Out-of-sample or in-sample weights?
(c) Is it applied as a reward penalty at policy or selector query time?
(d) Setting: online PbRL, offline PbRL, LLM RLHF, or theory only.
(e) Experiments: yes or no.

KILL RULE
If any paper does (a)+(b)+(c) together, stop and report it first.

OUTPUT
Write results/review/lit/FLAP_NOVELTY_2026-10.md with:
- one row per paper, with its quote;
- a verdict per claim: OPEN, PARTIAL (who did which part) or DONE (who);
- the exact positioning sentence the paper can safely make;
- the five citations a reviewer will most likely raise, with a one-sentence answer to each.
Mark any paper read without full text as ABSTRACT-ONLY. Commit with a one-sentence message.
```

---

## P2 — Amendment 2 addendum: age strata and run-to-run spread (before the copy)

```
Phase-2 Amendment 2 (results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md, commit 7f68de6) is locked. tools/phase2_stage_a_copy.sh has not run. Write a dated addendum before that copy. The addendum adds report-only items and changes nothing locked: not the GO rule, the 0.55 bar, W, k, the embedding, the tolerance, n, or the Stage B order.

Read the amendment, results/PHASE2_PREREG.md §5, results/PLANB_RIME_AMENDMENT2_DATA_PRESENT_2026-10-07.md (format), tools/check_prereg.py, nsd/flip_audit.py, nsd/polar_density.py and results/phase2/phase2_power.json.

Stop if any phase-2 Stage A input exists locally, or if PHASE2_BLINDING_LOG.md records an opened phase-2 file.

ADD, REPORT-ONLY:
1. Age strata. A pair's collection update is the earliest snapshot that contains it, as already defined in the amendment.
   - Per run, compute the MISSED-vs-CAUGHT AUROC of rho_hat within each stratum of (collection update, scoring update). Report the stratum-size-weighted mean of those within-stratum AUROCs.
   - Across runs, apply the same Wilcoxon procedure, report-only.
   - Also report a per-run logistic regression of MISSED on standardized rho_hat with the collection update as a categorical covariate. Give the rho coefficient and its sign.
   - Purpose, stated in the addendum: distinguish "missed flips sit where the policy goes" from "missed flips are just older or newer".
   - Interpretation rule, stated now: if GO holds but the age-adjusted direction reverses or the age-adjusted Wilcoxon fails, the paper reports the blind spot as confounded by label age.
2. Run-to-run spread in power. Re-run the design simulation with per-run AUROC drawn from a distribution with mean 0.60 and SD in {0.05, 0.10}, at missed fractions 1/2 and the eligibility floor. Report GO power for each cell. This is a design calculation only and changes nothing.
3. Sizes. After Josh pastes the output of `bash tools/phase2_audit_listing.sh`, append it under "Artifact listing" as the amendment specifies. Report the total bytes the copy script will transfer, and flag the total if it exceeds 15 GB.

Register the addendum in PREREG_SCOPE.yaml as an addendum to Amendment 2. tools/check_prereg.py must pass. Commit before any copy. One-sentence commit messages.
```

---

## P3 — FLAP theory note and toy verification

```
Write paper/theory/flap_theory.tex with a toy simulation that checks every result numerically. Compile it, check every page visually, and leave zero overlapping text, equations or figures. Label every result NEW, KNOWN (cite) or CONJECTURE. Put every assumption in the statement.

Read docs/prompts/FLAP_AGENT_PROMPTS_2026-10-11.md (method paragraph), results/theory/gauge.tex (notation and house style), nsd/toy/ and results/review/lit/FLAP_NOVELTY_2026-10.md if it exists.

SETTING
A discounted MDP. Reward model r̂ is linear in fixed features at the last layer: r̂(x) = θᵀφ(x), or the last-layer linearization of a network. The BT logistic loss is trained on n labelled segment pairs. Label i is flipped independently with probability π_i (Mistake: π_i = ε). The policy (or best-of-n selector) optimizes r_FLAP.

RESULTS
R1 (flip influence, NEW in this use). Derive d_i(x) exactly as the one-step Newton change in r̂(x) when y_i is reversed, including its sign and the factor from the BT gradient. Bound the linearization error. Check it against brute-force refits in the toy.
R2 (validity of the bound, NEW). Model the true-label reward as r̂ plus the sum over flipped labels of their d_i. Assume p_i = π_i and that flips are independent. Prove that r_FLAP(x) ≤ r̄(x) with probability ≥ 1 − α for each x, where r̄ is the reward refit on true labels (first order). Use Bernstein or Lyapunov CLT conditions on max_i |d_i(x)|. Say exactly when the normal quantile z = 1.64 is justified and when a Bernstein constant replaces it.
R3 (return guarantee). Using the standard pessimism argument (cite Jin, Yang, Wang 2021 and Zhu et al. 2023), bound the suboptimality of the policy that optimizes r_FLAP in terms of the penalty along the comparator policy's occupancy. Mark the argument KNOWN and the uncertainty set NEW.
R4 (sandwich blind spot, NEW in this setting). In-sample residuals of memorized flips shrink by (1 − h_i), where h_i is the leverage (Pregibon 1981). So the residual-weighted sandwich variance underweights exactly the high-leverage flips. Out-of-sample p_i removes the shrinkage up to an O(1/K) term for K folds. Derive both.
R5 (ensembles herd, NEW as a statement). Ensemble members trained on the same flipped label from different initializations agree on that label's direction to first order. So ensemble standard deviation does not grow with flip influence. Give the linear-model version and its limits.
R6 (Zhu is a special case). With p_i = q_i and no mean correction, and under stated conditions, FLAP's M reduces to a constant times the Fisher-based elliptical bonus. Show exactly when FLAP and ZHU coincide and when they diverge: the divergence comes from heterogeneous p_i and concentrated d_i.
R7 (cost). The O(d²) query cost and the O(n d² + d³) precompute.
R8 (step versus segment). FLAP penalizes per step, while labels constrain segment sums. State what the per-step penalty does and does not bound at segment level.

TOY (nsd/toy/flap_toy.py, tests in tests/test_flap_toy.py)
- Linear features. Buffer drawn from p_D. Policy distribution shifted into a low-density region. Mistake flips at ε = 0.2, plus one heterogeneous-π setting.
- Fit BT. Compute d_i by formula and by refit (R1). Check the empirical coverage of r_FLAP ≤ r̄ against 1 − α (R2).
- Compare FLAP, ZHU, SANDWICH and ENSLCB on: coverage, penalty-versus-true-error correlation on the shifted distribution, and the best-response policy's true return.
- Fixed seeds. Every figure comes from the script.

Add a section titled "What fails" listing anything not provable as stated, with the closest provable version. Commit by logical step.
```

---

## P4 — FLAP implementation in BPref (no CARC runs)

```
Implement FLAP as a reward wrapper behind a flag that defaults to off. With the flag off, the output must be byte-identical to the parent commit: train.csv excluding `duration`, using the same tool and short CPU pair as the oracle_filter check.

Read docs/ENGINEERING.md, docs/RIME_SPEC.md, docs/TEST_INVENTORY.md, BPref/reward_model.py (ensemble construction, r_hat, r_hat_batch, train_reward, _train_reward_rime, save and dump paths), BPref/train_PEBBLE.py (where r_hat is called for new transitions, relabel_with_predictor, learn_reward, the save and dump block), BPref/config/train_PEBBLE.yaml, nsd/rime.py, nsd/polar_density.py, and paper/theory/flap_theory.tex if it exists.

STEP 1: Write docs/FLAP_SPEC.md first, on the pattern of RIME_SPEC.md, and commit it. It covers:
- every equation, with the sign of d_i derived from the code's actual loss and label convention;
- the damping rule for λ;
- how per-member last-layer gradients combine for the ensemble mean;
- every config key and its default;
- every logged field;
- every invariant.

STEP 2: Core module nsd/flap.py. It is framework-light (PyTorch plus NumPy) and has no BPref imports, so P5, P7 and P8 import it unchanged.
- last_layer_grad(model, x): g(x) through the output nonlinearity.
- precompute(pairs, labels, p, model, damping) returns H, v, M.
- flap_reward(model, x, v, M, z), plus zhu_reward, sandwich_reward and enslcb_reward as comparators sharing the same code path.
- kfold_flip_posterior(...): deterministic seeded fold assignment by buffer index; one held-out member per fold; EM for ε̂ clamped to [0, 0.49]; p_i = ε̂(1−q_i) / (ε̂(1−q_i) + (1−ε̂) q_i).
  - Mode "full": K full reward models.
  - Mode "last_layer": K-fold refits of the last layer on frozen features, for large models.
  - Optional per-annotator prior.

STEP 3: BPref integration.
- Config keys: flap=false, flap_z=1.64, flap_folds=5, flap_mode=full, flap_damping_rule, flap_comparator=none|zhu|sandwich|enslcb.
- At each reward update, after training, recompute p, H, v and M.
- Wrap every r_hat call used for SAC rewards, both relabeling and new transitions, so post-freeze transitions get r_FLAP from the final precompute.
- The policy's reward ensemble is the existing PEBBLE ensemble. The K fold models are separate and are used only for p_i.

LOGGING
- flap_update_metrics.csv per update: ε̂; p quantiles; trace and condition number of H; penalty quantiles on the current replay sample; the fraction of transitions whose penalty exceeds |r̂|.
- Add p_i and fold_i to prefbuf_*.npz when flap=true.
- Never feed true labels into training. Diagnostic agreement with r_seg goes in a clearly named diagnostic column only.

TESTS (add each to docs/TEST_INVENTORY.md)
- d_i formula versus brute-force refit on a tiny linear model.
- Precomputed v and M give the same result as the explicit per-label sum.
- With p = 0, FLAP equals r̂.
- ZHU equals FLAP under the R6 conditions.
- Fold determinism and coverage.
- EM recovers ε on synthetic data.
- hypothesis property tests: penalty ≥ 0; M is PSD.
- A CPU smoke run with flap=true.
- Flag-off byte-identity.
- tools/check_unseeded_draws.py and tools/check_seeds.py pass.

Do not touch any phase-2 job, spec or shipped path. Commit by logical step.
```

---

## P5 — Offline replay on existing runs (exploratory, CPU, gates new compute)

```
Test FLAP on runs whose outcomes are already open, without new RL. Every output is labeled EXPLORATORY. Nothing here may change a locked phase-2 choice or read any phase-2 file.

DATA (local, under BPref/exp)
- PEBBLE_nullspace_stoc_mistake_m0.2_fb1000: 10 runs. Per-update prefbuf and reward_model files from 10000 to 190000; archives every 20000 up to 490000. Seeds 21053 and 21055 collapsed under E2 (results/STOC_TEACHER_RESULTS.md).
- PEBBLE_nullspace_stoc_btmatched_acc0.8_fb1000 and PEBBLE_nullspace_stoc_beta0.25_fb1000: 10 runs each. Negative controls.
- PEBBLE_nullspace_phase1_m0.2: seeds 12348, 20011, 20012, archives to 250000. Read results/NULLSPACE_PHASE1_RESULTS.md and ledger M2 first: use each run's own opened outcome and do not assume 12348 collapsed in this rerun.
- PEBBLE_planb_control_m0.2_fb1000 and PEBBLE_rime_walker_m0.2_fb1000: 50 runs each, step-190000 files only.
- PEBBLE_nullspace_oracle_m0.0: ε = 0 control.
Opened outcomes: train.csv, results/stoc_teacher_measured.json, results/planb/*.json, results/multiseed_summary.json.

METHOD (import nsd/flap.py unchanged; no new FLAP code here)
For each run, at the freeze (step 190000):
- Load the saved reward ensemble. It provides r̂ and g.
- Compute p_i with kfold_flip_posterior in mode "full" on prefbuf_190000 (CPU training of the K fold models).
- Precompute H, v and M.
For each post-freeze archive (210000 onward), using sa_flat only as input:
- Compute r̂, FLAP, ZHU, SANDWICH and ENSLCB per step.
- Use r_flat (true reward) only to score.

QUESTIONS (pre-state each answer rule in results/flap_replay/PLAN.md and commit it before computing anything)
Q1. Tracking. For each run and archive, the Spearman correlation between true segment return and each method's predicted segment return over 50-step segments. FLAP should be ≥ r̂ and ≥ every comparator, on average and on the collapsed runs.
Q2. Collapse warning. On 21053 and 21055, does FLAP's mean episode reward fall when true return falls, while r̂ rises? Plot all five methods against the step, with a single shared style.
Q3. Penalty as a predictor. Across the Stoc Mistake runs and Plan B (freeze archive only), report the Spearman correlation between the mean FLAP penalty on the policy's freeze-time states and final true return. Repeat for ZHU, SANDWICH and ENSLCB.
Q4. Negative control. On the btmatched, beta0.25 and ε = 0 runs, FLAP's mean correction and penalty should be small next to the Mistake runs. Report the ratios.
Q5. Post-freeze re-audit check. FLAP's precompute depends only on labels, so it does not change after the freeze. Confirm the penalty is evaluated on new states automatically. Report penalty quantiles per archive step.

PASS RULE FOR SPENDING NEW COMPUTE (state it in PLAN.md before computing)
FLAP beats r̂ and ZHU on Q1 averaged over the Stoc Mistake runs, AND Q2 shows the predicted pattern on at least one of 21053 or 21055.
If the rule fails, write results/flap_replay/REPORT.md with the failure and stop. P7, P8 and P10 compute does not start.

OUTPUT
results/flap_replay/ containing PLAN.md, REPORT.md, a JSON file per question, and figures. Every number goes through the registry pattern in tools/export_macros.py. Commit by step.
```

---

## P6 — Tier 1 baselines and environments (no CARC runs)

```
Prepare online PbRL baselines and tasks for the FLAP study in BPref. Every new method sits behind a default-off flag, with flag-off byte-identity as in P4.

BASELINES
1. QPA (Hu et al., ICLR 2024; github.com/AIR-DI/QPA): policy-aligned query selection and hybrid replay. Use the paper's defaults (quote them), record the upstream commit hash, and exclude temporal augmentation unless the paper shows it is required.
2. QPA + RIME, composed; test the composition.
3. FLAP on PEBBLE, FLAP on QPA, and RIME + FLAP (RIME filters during learning, FLAP wraps the reward).
4. ENSLCB on PEBBLE: reward = ensemble mean − z·std. The ensemble-pessimism baseline (RUNE-style or Coste-style). Quote the closest published form.
5. ZHU and SANDWICH as reward wrappers, through flap_comparator.
6. MCP, only if official code exists. Otherwise list it as not run, with the reason.

For each baseline, add one fidelity test of a published mechanism detail. Do not reproduce published returns.

TASKS
DMC walker_walk, cheetah_run and quadruped_walk; MetaWorld button-press, sweep-into and door-open, in the versions RIME used (quote them).
- 2,000-step CPU smoke for each.
- Record: env id, episode length, reward scale, and RIME's per-task feedback budget, segment length and unsupervised steps.
- Measure CPU per-step wall-clock.
- Write a GPU throughput script for Josh to run once per GPU type (P100, A40, L40S) per task, so P9 can choose types.

NOISE (config only): Mistake ε ∈ {0, 0.1, 0.2, 0.3}; the stochastic BT teacher with the BPref paper's beta (quote it).

OUTPUT
docs/BASELINES.md, flagged code, tests, and results/review/PHASE3_ENV_READINESS.md. Commit by step.
```

---

## P7 — Tier 2: offline PbRL with real human labels (setup now, runs after P5 passes)

```
Build the offline-PbRL tier: real crowdsourced preference labels, offline RL with IQL, FLAP applied at reward relabeling.

1. Locate Uni-RLHF (Yuan et al., ICLR 2024) and its D4RL crowdsourced label sets. Record the license, the download source, the tasks covered, the labels per task, and whether annotator IDs exist (needed for the per-annotator prior).
2. Choose 4–6 tasks that Uni-RLHF covers. Prefer locomotion medium-replay and medium-expert, plus one AntMaze or Kitchen if labels exist. Justify the choice.
3. Pipeline under tier2/, importing nsd/flap.py unchanged:
   - train an MLP BT reward model ensemble on the labels;
   - compute p_i (mode "full");
   - relabel the D4RL transitions with r̂, FLAP, ZHU, SANDWICH, ENSLCB, and RIME-offline (filter during reward training, then plain r̂);
   - train IQL with the published hyperparameters (quote the source);
   - report the D4RL normalized score.
4. Noise conditions: the natural crowd labels (primary), plus crowd labels with extra synthetic flips at +0.1 and +0.2 (secondary), matching PrefMoE's protocol (arXiv 2605.00384) so the numbers are comparable.
5. Slurm job specs for CARC A40 or L40S, through tools/make_job.py, plus a throughput measurement script for Josh.
6. Tests: the relabeling path equals r̂ when flap is off; a small-subset IQL smoke on CPU.

Pre-register nothing yet; P9 does that. Do not submit jobs. Commit by step.
```

---

## P8 — Tier 3: LLM reward overoptimization with best-of-n (setup now, runs after P5 passes)

```
Build the LLM tier on CARC A100 80 GB. Colab Pro is the backup only. Use best-of-n only: no PPO and no RL training.

DESIGN
- Policy: a small open instruction model (0.5–1B). Gold reward model: an open reward model, used only as ground truth. Proxy reward model: a backbone of similar size to the policy, with a scalar head. Choose all three, and record licenses, sizes and exact revisions.
- Prompts: an open instruction set (for example AlpacaFarm-style). Fix the train/eval prompt split.
- Proxy training labels: sample response pairs from the policy and label them with the gold model's BT probability. Then apply noise:
  - ε = 0;
  - Mistake ε = 0.2;
  - hard-pair BT temperature noise matched to 80% accuracy.
  These mirror Tier 1.
- Flip posteriors: kfold_flip_posterior in mode "last_layer" (frozen backbone). Report the full-versus-last-layer gap on a small subset.
- Methods: proxy r̂, ZHU, SANDWICH, ENSLCB (Coste et al. 2024 style; quote it), RIME-filtered proxy, FLAP.
- Evaluation:
  - generate N samples per eval prompt once and score them with the gold model once;
  - for n in {1, 2, 4, ..., 256}, select by each method's score and report the gold score of the selection against KL_bon = log n − (n−1)/n (Gao et al. 2023);
  - 3 seeds per condition (proxy training seed).
- Success shape: FLAP's gold curve keeps rising, or degrades less, where the proxy's peaks and falls.

ENGINEERING
- Generate with vLLM if it supports the chosen model. Otherwise batch with HF.
- Every stage checkpoints and resumes: generation shards, gold scoring shards, proxy training, fold refits.
- Pin every package version in tier3/requirements.lock. Log the GPU type, CUDA version and seeds into each run's versions.json.
- Slurm specs through tools/make_job.py with `--gpus-per-task=a100:1 --constraint=a100-80gb`.
- A Colab notebook variant that writes to Google Drive and records the hardware stratum.
- Before any full run, write a cost estimate in A100-hours per stage, measured on a 1% subset that Josh runs.

TESTS
Selection is identical with flap off; the KL_bon formula; resume after a simulated interruption gives identical shards.

Do not submit jobs. Commit by step.
```

---

## P9 — Phase-3 pre-registration (all tiers)

```
Draft results/PHASE3_PREREG_DRAFT.md for the FLAP study across all three tiers. It is a draft until Josh says lock. It locks only after the Amendment 2 Stage A verdict and after the P5 pass rule is met, and before any phase-3 job ships. Do not read any phase-2 outcome or any phase-2 Stage A output. Variance inputs come only from opened Plan B, Stoc and P5 records.

READ
results/PHASE2_PREREG.md (structure to copy), Amendment 2 and its addendum, docs/FLAP_SPEC.md, paper/theory/flap_theory.tex, results/review/lit/FLAP_NOVELTY_2026-10.md, results/flap_replay/REPORT.md, docs/BASELINES.md, results/review/PHASE3_ENV_READINESS.md, tier2/ and tier3/ cost estimates, results/planb/planb_rime_power.json and results/seed_registry.yaml.

CONTENT
- Two branches, both written now:
  - GO: the blind-spot motivation is confirmed and the paper uses it.
  - NO-GO: FLAP is motivated by herding and post-freeze exploitation alone, and the blind spot is reported as not confirmed.
- Hypotheses, each with its test, alpha and multiplicity correction:
  - H1: FLAP improves on its base algorithm (PEBBLE and QPA) on IQM normalized return, across Tier 1 tasks at Mistake 0.2.
  - H2: FLAP beats RIME and ENSLCB.
  - H3: FLAP improves CVaR20, the worst-run outcome that matches the original collapse problem.
  - H4: FLAP beats ZHU and SANDWICH. This is the novelty test: flip-aware uncertainty against statistical and residual uncertainty.
  - H5: Tier 2 normalized score on natural crowd labels.
  - H6: the Tier 3 best-of-n gold curve, as area under the curve over KL_bon.
  - H7 (non-inferiority at ε = 0), with the margin stated now.
- Reuse of phase-2 Walker arms. Allowed only if all three hold, and each condition is written into the document:
  (i) the determinism rerun reproduced under the Amendment 1 table;
  (ii) the FLAP flag-off byte-identity test passes;
  (iii) the new Walker arms run on P100 with the phase-2 protocol.
  If any fails, Walker baselines are rerun concurrently.
- Arms and seeds per tier.
  - Walker: 36 seeds, matching phase 2.
  - Other Tier 1 tasks: about 10 seeds, set by power.
  - Tier 2: 5–10 seeds.
  - Tier 3: 3 proxy seeds.
  - If the budget binds, cut in this order: extra noise levels, then MCP, then ablation tasks. Never cut ZHU, SANDWICH, ENSLCB or QPA + RIME.
- GPU type per task from the throughput table, with SU and GPU-hour budgets (median and limit), computed as in Amendment 1.
- Waves under the cap of 36 running GPUs and the queue cap of 100. Every arm appears in every wave.
- Seed blocks verified free; the empty-check rule.
- Blinding: Stage A and Stage B per tier; an independent replica for confirmatory clauses only; SHIPPED_COMMIT provenance.
- A section titled "What would make us drop FLAP", with concrete outcomes and the action each one triggers.

At the end, list every number that still depends on an unfinished prompt.
Commit the draft with a one-sentence message.
```
