> **SUPERSEDED 2026-10-11** by `FLAP_AGENT_PROMPTS_2026-10-11.md`. POLAR is retired as the method. Do not start new sessions from this file.

# POLAR agent prompts — 2026-10-10

Each prompt is self-contained. Paste one prompt into one fresh session opened at the repo root. Every session must also follow `.cursor/rules/`.

## Order

| # | Prompt | Starts when | Blocks |
|---|--------|-------------|--------|
| P0 | Determinism copy bookkeeping | Only if Josh copies the determinism files before Stage B | nothing |
| P1 | Full-text novelty check | Now | P6 framing |
| P2 | Phase-2 Amendment 2 (blind-spot test and flip audit) | **Now. Must lock before any phase-2 Stage A file is copied.** | P6 go/no-go |
| P3 | Theory note and toy check | Now | P4 spec, P6 hypotheses |
| P4 | POLAR implementation | Now (no runs) | P6 |
| P5 | Baselines and environments | Now (no runs) | P6 |
| P6 | Phase-3 pre-registration draft | After P1, P3, P4 and P5 report; locks only after the P2 Stage A verdict | phase-3 submission |

The rules below apply to every prompt.
- No agent runs `ssh`, `sbatch` or `scp`. When CARC data is needed, the agent writes a script and Josh runs it.
- No agent opens a phase-2 `train.csv`, `eval.csv`, `causal_window.csv` or `reward_update_metrics.csv` for any arm.
- No agent reads a reward or return field from any phase-2 file unless an amendment explicitly allows it.

---

## P0 — Determinism copy bookkeeping (only if copying before Stage B)

```
Read results/PHASE2_PREREG.md §3 and §5, results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md, results/review/PHASE2_BLINDING_LOG.md, and tools/phase2_determinism_copy.sh.

Josh ran `bash tools/phase2_determinism_copy.sh` before Stage B. It copied 16 files into BPref/exp/: train.csv and versions.json for tags PEBBLE_phase2_determinism_histenv_m0.2_fb1000 and PEBBLE_phase2_determinism_m0.2_fb1000, seeds 21051, 21052, 21053 and 21055. Under §5 those train.csv files are opened only in the last Stage B slot.

Do only the following:
1. Add a dated entry to results/review/PHASE2_BLINDING_LOG.md. It states that the 16 paths were copied and not opened, and lists each path exactly as printed by the script. Josh will paste that listing to you. Do not reconstruct the paths yourself.
2. Search tools/, nsd/ and tests/ for any code that Stage A or Stage B will run that globs BPref/exp/**/train.csv or **/*.csv without filtering by experiment tag. List every hit with file and line. Do not change any of them in this commit. Report them to Josh.
3. Commit with a one-sentence message in the repo's style.

Do not open, read, hash, stat-by-content, or print any determinism train.csv. Do not touch any phase-2 arm path.
```

---

## P1 — Full-text novelty check for POLAR

Run this in a session with web and paper access (alphaXiv, Semantic Scholar or arXiv).

```
You are checking whether a proposed method is novel enough to claim at NeurIPS, ICML or ICLR. Read every paper's full text, not just the abstract. Quote the section that supports each verdict.

THE CLAIMS UNDER TEST
C1. In online preference-based RL (PbRL), the harm of a flipped preference label scales with how much the current policy visits the region of that pair. The relevant measure is the ratio rho_i of policy occupancy to preference-buffer coverage near pair i.
C2. Filters that score a label with a model trained on that same label (RIME's KL filter, small-loss and co-teaching style selection) have a blind spot. A flip in a sparse region is memorized, gets low in-sample loss, and passes the filter. Under a linear Bradley–Terry model this is leverage shrinkage: the in-sample residual is about (1 − h_i) times the leave-one-out residual.
C3 (the coupling). In PbRL the policy keeps moving into regions where labels are sparse. So the flips that in-sample filters miss (C2) are the same flips that do the most harm (C1).
M (the method, "POLAR"). At each reward update:
  (a) kNN density-ratio weights rho_i between recent policy states and buffer states, clipped and mixed as w_i = 0.5 + 0.5 * clip(rho_i);
  (b) out-of-sample flip posteriors p_i from a K-fold reward ensemble, with each label scored only by the member that never trained on it, plus a single noise rate fit by EM;
  (c) training on soft corrected targets (1 − p_i) y_i + p_i (1 − y_i), weighted by w_i.

ALREADY CHECKED, NOT YET FULL TEXT FOR ALL (re-verify each):
- RIME (arXiv 2402.17257, ICML 2024): uniform KL thresholds, in-sample scores.
- QPA, Query-Policy Misalignment (arXiv 2305.17400, ICLR 2024): picks queries from the recent-policy buffer and uses hybrid replay for the Q-function. It does not model label noise and does not reweight labels. This is the main threat to C1 and M(a).
- Tien et al., Causal Confusion and Reward Misidentification (arXiv 2204.06601, ICLR 2023): shows noisy-label rewards are worse on the RL distribution. Diagnosis only, no method.
- TriTrust-PBRL (arXiv 2601.18751): learns per-annotator trust. Its future work names context-dependent trust.
- PrefMoE (arXiv 2605.00384): offline. Reports that RIME drops clean near-boundary pairs.
- Fang et al. 2020, Rethinking Importance Weighting under Distribution Shift (NeurIPS 2020, DIW): importance weighting combined with label noise, in supervised learning.
- Northcutt et al., Confident Learning (arXiv 1911.00068): out-of-sample noise detection, in supervised learning.

MUST READ IN FULL
1. MCP (mixing corrupted preferences, PbRL). Find the exact paper and code.
2. R3M (robust reward modeling with sparse outliers), HSBC, SARA (arXiv 2506.12529), TREND (arXiv 2505.06079).
3. Any PbRL or RLHF paper modeling instance-dependent preference noise. TriTrust cites this line of work, so start from its related-work section.
4. LLM reward-model noise papers: Optimal Transport for LLM Reward Modeling from Noisy Preference (2605.06036), PLC-DPO (2608.30597), Unbiased Alignment with Noisy Preferences (2607.03248), Symmetric losses for noisy preferences (2505.24709). Check whether any of them weight by the policy's distribution or use out-of-sample scores.
5. Any use of cross-validated, out-of-bag or leave-one-out scores for label-noise detection in PbRL or RLHF reward models.
6. Any reward-model training that importance-weights toward the current policy's distribution (off-policy correction for reward models), in robotics PbRL or RLHF.
7. Supervised-learning work showing that loss-based filters fail on rare or high-leverage examples: Feldman 2020 on memorization of the long tail, Pregibon 1981 on logistic regression diagnostics, and any noisy-label paper that ties filter failure to local density.
8. Run forward-citation searches on RIME, QPA and Tien et al. for 2024–2026.

FOR EVERY PAPER, ANSWER
(a) Does it weight or filter preference labels by the policy's occupancy or by relevance to the current policy?
(b) Does it detect flips with out-of-sample scores?
(c) Does it argue that the detection blind spot and the harm coincide?
(d) Setting: online PbRL, offline PbRL, RLHF for LLMs, or supervised learning.

KILL RULE
If any paper does (a) and (b) together in PbRL or RLHF, stop and report it first.

OUTPUT
Write results/review/lit/POLAR_NOVELTY_2026-10.md with:
- one row per paper: citation, setting, (a), (b), (c), and the quoted section;
- for each of C1, C2, C3 and M: OPEN, PARTIAL (name who did which part), or DONE (name who);
- the exact positioning sentence the paper can safely make;
- the three citations a reviewer is most likely to raise against us, with our one-sentence answer to each.

Do not speculate. If you cannot access a full text, mark the row ABSTRACT-ONLY.
Commit with a one-sentence message.
```

---

## P2 — Phase-2 Amendment 2: blind-spot test and flip audit (URGENT, before Stage A)

```
Goal: pre-register a second phase-2 amendment before any phase-2 Stage A input is copied or read. It adds three things:
(A) a Stage A blind-spot test that serves as the go/no-go gate for a later method study;
(B) report-only Stage B clauses that break down the RIME-versus-oracle gap and test policy-weighted flip mass;
(C) a report-only clause on when flips get memorized.
It must not move, loosen or reorder any existing clause.

READ FIRST
results/PHASE2_PREREG.md (all of it, especially §3, §5, §7 and the Stage B order); results/PHASE2_PREREG_AMENDMENT1_HISTENV_2026-10-08.md; results/PLANB_RIME_AMENDMENT1_REPLICATION_2026-10-07.md; results/PLANB_RIME_AMENDMENT2_DATA_PRESENT_2026-10-07.md (format); results/review/PHASE2_BLINDING_LOG.md; results/review/PREREG_SCOPE.yaml; tools/check_prereg.py; docs/ENGINEERING.md §10; docs/RIME_SPEC.md; nsd/rime.py; nsd/memorization.py; nsd/permitted_loader.py; nsd/stage_a.py; BPref/reward_model.py (_train_reward_rime, dump_preference_buffer_npz, dump_episode_archive_npz); BPref/train_PEBBLE.py (learn_reward, _append_rime_update_row, the save_rm_every_update and dump_nullspace block); carc/jobs/specs/phase2_rime_walker.yaml and phase2_control_walker.yaml.

STEP 0 — Stop conditions
Stop and report to Josh if any of these hold:
- results/phase2/phase2_stage_a.json exists;
- results/PHASE2_RESULTS.md exists;
- PHASE2_BLINDING_LOG.md records any opened phase-2 outcome file.

STEP 1 — Artifact listing (names and sizes only)
Write tools/phase2_audit_listing.sh on the pattern of tools/planb_stage_a_copy.sh. Josh runs it on CARC through `ssh discovery`. It prints names and byte sizes only and never cats, hashes or copies anything. It covers arm A (tag PEBBLE_phase2_control_m0.2_fb1000, seeds 21204–21239) and arm B (tag PEBBLE_phase2_rime_m0.2_fb1000, seeds 21240–21275). For each run it prints counts of prefbuf_*.npz, archive_*.npz, reward_model_*_{0,1,2}.pt, rime_update_metrics.csv and versions.json, plus the list of steps present for each kind. Josh pastes the output to you, and you record it in the amendment.

STEP 2 — Code facts (quote file:line for each)
Establish each of the following from the code. If the code disagrees with this prompt, the code wins; rewrite the reconstruction rule to match it.
- For update k: is prefbuf_{step_k}.npz the buffer that update k trained on, including the labels added at k?
- Is reward_model_{step_{k-1}}_* exactly the weights entering update k? (No reward training happens between updates.)
- In _train_reward_rime, which prediction (ensemble mean or per member) produces `scores`? Which logged fields (tau_lower, tau_upper, rho_max, kl_var, beta) fully determine the masks for reward epoch 0 of update k?
- Which rows of rime_update_metrics.csv are epoch 0 (reward_epoch == 0)?
- Which keys of archive_*.npz hold states and actions, and which hold rewards?

STEP 3 — Write results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_<commit date>.md
Use the header format of Amendment 1: Date, Parent (locked, not edited), Scope, Lock statement.

(A) STAGE A ADDITION: blind-spot test (gate for phase 3, no outcome file read)
- Inputs, arm B only, and permitted only for this clause:
  - prefbuf_*.npz: segments, stored labels, r_seg1 and r_seg2;
  - reward_model_*_*.pt;
  - rime_update_metrics.csv, every column (it holds no return field; say so explicitly);
  - archive_*.npz, state and action keys only. Extend nsd/permitted_loader.py with an allow-list for the archive kind. Archive reward keys are forbidden and the loader must refuse them.
- Reconstruction: for each update k, apply the RIME epoch-0 selection to prefbuf_k using the weights from update k−1 and the logged epoch-0 thresholds. This yields kept, flip and excluded masks.
- Integrity gate: the reconstructed n_kept, n_flipped, n_excluded, precision and recall must equal the logged epoch-0 row. Integers must match exactly; for floats, pre-register a tolerance and justify it from float32 arithmetic. A run that fails the gate is excluded and reported. It is never repaired.
- Truth:
  - true flip = stored label ≠ rational label (0 if r_seg1 > r_seg2, else 1); ties are excluded and counted separately;
  - MISSED = true flip and kept under its stored label;
  - CAUGHT = true flip and (flipped or excluded);
  - COLLATERAL = clean and (flipped or excluded).
- Covariates per pair at update k, fixed now and never tuned:
  - rho_hat, a kNN density ratio. Define the state embedding of a segment, the policy reference set (states from the last W archived episodes before update k), the buffer reference set (states of all buffer segments at k), k, the distance and the standardization. Choose W, k and the embedding before any phase-2 file is read. Put the estimator in one module, nsd/polar_density.py, which P4's method will import unchanged.
  - sparsity, the distance from the pair to its k-th nearest other buffer pair in the same embedding.
- Primary statistic: per run, the AUROC of rho_hat separating MISSED from CAUGHT, pooled over updates. A run with fewer than 5 MISSED or fewer than 5 CAUGHT is ineligible and reported.
- Test: one-sided Wilcoxon signed-rank on (AUROC − 0.5) across eligible runs, alpha 0.05.
- GO requires both: rejection in the favorable direction, and median AUROC ≥ 0.55. Pre-register the 0.55 bar here with its justification.
- Secondary, report-only:
  - the same test for sparsity;
  - AUROC of rho_hat for COLLATERAL versus correctly kept clean labels.
- Consequences, stated in the amendment:
  - GO lets the phase-3 method study use the blind-spot motivation.
  - NO-GO removes that motivation, and the phase-3 draft switches to its pre-written alternative branch.
  - Neither outcome changes any phase-2 clause.
- Power: simulate under assumed per-run AUROC 0.60 with n = 36 runs. Derive the expected flip counts from max_feedback = 1000 and ε = 0.2, and consider the eligibility loss. Report the power. If power is below 0.8, say so. Do not change n.

(B) STAGE B ADDITIONS (report-only, appended after the determinism report, no earlier clause moves)
- B1, gap breakdown: in arm B, report the per-run Spearman correlation of final true return (§3 definition) with the MISSED count and with the COLLATERAL count. At arm level, report mean return C − mean return B next to the mean MISSED and mean COLLATERAL in B. No test.
- B2, policy-weighted flip mass, for arms A and B at the Stage A freeze step:
  - M_raw = the count of memorized flips, using the same definition as nsd.memorization.flipped_label_reproduction;
  - M_pol = the sum of rho_hat over memorized flips.
  - Both are computed in Stage A from permitted inputs.
  - In Stage B, report Spearman(M_raw, return) and Spearman(M_pol, return), with a paired bootstrap CI on the difference (10,000 resamples, seed fixed now).
  - Report-only, with no pass rule.
- C, memorization timing: in arm A, the fraction of flips memorized at the freeze step, split by the update at which the flip was collected (early, middle or late thirds). Report-only.

(C) REPLICATION AND SCOPE
- Add the new clauses to the replicator's clause list, after the determinism report.
- The replicator receives this amendment.
- Add a PREREG_SCOPE.yaml entry.
- tools/check_prereg.py must pass.

STEP 4 — Lock
Commit the amendment, the listing script and the permitted_loader allow-list (with tests) before Stage A copies anything. Add a test, on the pattern of tests/test_gauge_test1p_blinding.py, that fails if results/phase2/phase2_stage_a.json is committed in a commit that does not have the Amendment 2 commit as an ancestor.

STEP 5 — Code after lock, before Stage A runs
- Write the reconstruction and covariates in nsd/flip_audit.py and nsd/polar_density.py.
- Test on synthetic fixtures under tests/fixtures/.
- Optional pilot: if Plan B RIME runs (seeds 21154–21203) have the same artifacts, run the locked code on them, label the result EXPLORATORY PILOT, and use it only to report realized power. It must not change any locked choice.
- Write the Stage A copy script on the pattern of tools/planb_stage_a_copy.sh. It allow-lists exactly the permitted inputs above, and Josh runs it.

Commit each step separately with one-sentence messages. Do not open any phase-2 outcome file.
```

---

## P3 — Theory note and toy verification

```
Write the theory for a PbRL robustness method (POLAR) as a LaTeX note at paper/theory/polar_theory.tex, plus a toy simulation that checks every proposition numerically. The note must compile with zero overlapping text, figures or equations: check every page of the PDF visually and fix any overflow. Label every result NEW, KNOWN (with citation) or CONJECTURE. Do not overclaim. If a proof needs an assumption, state it in the statement, not in a footnote.

SETTING
A discounted MDP. Reward model r_hat is trained by the Bradley–Terry logistic loss on a preference buffer D of segment pairs. A fraction of the labels is flipped (set F). The policy pi_hat is (approximately) optimal for r_hat. d^pi is the discounted occupancy. rho_i is the ratio of policy occupancy to buffer coverage at pair i.

RESULTS TO ESTABLISH (or refute)
T1 (harm lives on the policy's occupancy).
  (i) The return gap J(pi*) − J(pi_hat) is bounded by reward error in L1(d^{pi*}) plus L1(d^{pi_hat}). This is a known simulation-lemma argument; cite it.
  (ii) NEW: under a linear reward model r_hat = phi^T theta, use a first-order influence expansion (Koh & Liang 2017; Pregibon 1981) to bound the part of the d^{pi_hat}-weighted reward error caused by flips by a sum over i in F of an influence term. Show when that term is proportional to rho_i, and give a counterexample showing when it is not.
P2 (blind spot).
  NEW in this setting, known in regression: in weighted logistic regression, the in-sample margin residual of pair i is approximately (1 − h_i) times its leave-one-out residual, where h_i is the leverage. A fixed in-sample threshold therefore has lower detection power at high h_i, and out-of-sample (K-fold) scores remove the shrinkage up to an O(1/K) term. Derive the K-fold version.
P2' (coupling).
  Give conditions under which E[h_i | rho_i] increases in rho_i. Example: queries are drawn partly from recent policy segments while the buffer is dominated by older data. State the conditions explicitly. This is the link from P2 to T1.
L1 (decision invariance).
  If keeping a flipped label and corrupting a clean label both cost in proportion to rho_i, the Bayes keep/flip/drop action does not depend on rho_i. Conclude that relevance belongs in the loss weight, not in the filter threshold.
P3 (soft correction).
  With the true posterior p_i = P(flip | pair, observed label), the soft-target cross-entropy equals the conditional expectation of the clean loss, because cross-entropy is linear in the target. State the condition precisely. Say how errors in p_i propagate, and contrast with Natarajan et al. 2013, which uses noise rates rather than per-sample posteriors.
W (weighting).
  Weights w_i = (1 − a) + a * clip(rho_i, 1/c, c) minimize a mixture-occupancy objective. Give the bias/variance trade-off of clipping, citing the importance-weighting literature.

TOY VERIFICATION (code in nsd/toy/polar_toy.py, tests in tests/test_polar_toy.py)
- Linear features in R^d. Buffer drawn from p_D. Policy distribution p_pi shifted into a low-density region of p_D. Rational labels from a true theta*, then Mistake flips at ε = 0.2.
- Fit logistic BT. Compute h_i, in-sample residuals, 5-fold out-of-sample residuals and rho_i (the true ratio, since the toy knows both densities).
- Check numerically:
  - P2 shrinkage, by plotting in-sample against LOO residuals with the (1 − h) line;
  - that in-sample-missed flips have higher rho than caught flips (P2');
  - that out-of-sample scoring raises recall at high rho;
  - the T1 influence bound against the actual d^pi reward error;
  - L1 by brute force over actions.
- Fix seeds. Make every figure in the note come from this script.

OUTPUT
The .tex, the compiled PDF, figures under paper/theory/figs/, the toy code and its tests. Add a section titled "What fails": list every result you could not prove as stated, with the closest provable version.
Commit by logical step.
```

---

## P4 — POLAR implementation (no runs on CARC)

```
Implement POLAR in BPref behind a config flag that defaults to off. Turning the flag off must leave behavior byte-identical to the parent commit. Read first: docs/ENGINEERING.md, docs/RIME_SPEC.md, docs/TEST_INVENTORY.md, nsd/rime.py, BPref/reward_model.py (train_reward, _train_reward_rime, the ensemble and its optimizer, dump_preference_buffer_npz, dump_episode_archive_npz), BPref/train_PEBBLE.py (learn_reward and the save/dump block), BPref/config/train_PEBBLE.yaml, and the flag-off byte-identity check used for the oracle_filter flag (results/PHASE2_PREREG.md §2; find its tool and test). If paper/theory/polar_theory.tex exists, read it.

STEP 1 — Spec first
Write docs/POLAR_SPEC.md on the pattern of docs/RIME_SPEC.md. Cover every equation, every config key with its default, every logged field and every invariant. Commit it before writing any code.

METHOD (one reward update)
(a) Relevance weights. Import the kNN estimator from nsd/polar_density.py, which Amendment 2 creates (P2). If it does not exist yet, create it with the exact signature P2 needs and tell Josh, because P2 must lock the same definition. Inputs are states from the last W archived policy episodes and the states of all buffer segments. Compute rho_i per pair, then w_i = (1 − a) + a * clip(rho_i, 1/c, c), self-normalized to mean 1 over the buffer.
(b) Out-of-sample flip posteriors.
  - Assign each pair to one of K folds with a deterministic, seeded hash of its buffer index. Fold membership never changes once assigned.
  - Train K ensemble members; member e skips fold e.
  - For pair i, q_i is the BT probability of the stored label from the member that held out i's fold.
  - Estimate a single noise rate eps_hat by EM over all q_i, clamped to [0, 0.49].
  - p_i = eps_hat (1 − q_i) / (eps_hat (1 − q_i) + (1 − eps_hat) q_i).
(c) Loss: sum_i w_i * CE(P_psi(pair_i), y_soft_i), where y_soft_i = (1 − p_i) y_i + p_i (1 − y_i).
(d) The reward handed to SAC is the mean over all K members, as in PEBBLE. Note in the spec that K = 5 changes the ensemble size from PEBBLE's 3. This means phase 3 needs a "PEBBLE with K = 5" control, so flag it for P6.

CONFIG KEYS (defaults)
polar=false, polar_alpha=0.5, polar_clip=10, polar_folds=5, polar_window_episodes, polar_knn_k (the last two take the same values P2 locks), polar_em_iters=50.
Each key must appear in the Hydra run directory name only if the RIME keys do; follow the existing convention.

LOGGING
- polar_update_metrics.csv, one row per reward epoch: step, epoch, eps_hat, mean/median/max p, rho quantiles, effective sample size of w, and the fraction of pairs with p > 0.5.
- Add per-pair arrays p_i, rho_i, w_i and fold_i to prefbuf_*.npz when polar=true, so later audits never need reconstruction.
- Never log true-label agreement on the training path. Diagnostic precision and recall against r_seg may go in a separate, clearly named diagnostic column, as RIME does, and must never feed back into training.

TESTS (add each to docs/TEST_INVENTORY.md)
- Unit:
  - the density ratio on two known Gaussians;
  - EM recovers eps within tolerance on synthetic BT data;
  - soft CE equals the expectation of hard CE;
  - fold assignment is deterministic and covers every pair exactly once;
  - weights have mean 1 and respect the clip.
- Property tests with hypothesis:
  - p_i lies in [0, 1];
  - with p_i = 0 and w_i = 1, the loss equals the standard BT loss.
- Integration: a short CPU smoke run with polar=true that writes all logs.
- Byte-identity: polar=false gives a byte-identical train.csv (excluding `duration`) against the parent commit on the short CPU pair, using the same tool as oracle_filter.
- Seeding: tools/check_unseeded_draws.py and tools/check_seeds.py pass.

Do not run anything on CARC. Do not modify any phase-2 job, spec or shipped path. Commit by logical step with one-sentence messages.
```

---

## P5 — Baselines and environments (no runs on CARC)

```
Prepare the comparison methods and environments for a phase-3 study of POLAR in BPref. Every new method sits behind a flag that defaults to off. Flag-off behavior is byte-identical to the parent commit, using the same check as oracle_filter.

BASELINES
1. QPA, Query-Policy Misalignment (Hu et al., ICLR 2024; code github.com/AIR-DI/QPA).
   - Port two mechanisms: policy-aligned query selection from a FIFO buffer of the N most recent trajectories, and hybrid experience replay with mixing ratio omega.
   - Record the upstream commit hash in docs/BASELINES.md.
   - Match the paper's defaults (N = 10, omega = 0.5) unless the paper says otherwise for DMC or MetaWorld. Quote the source.
   - Leave out QPA's temporal data augmentation, unless the authors' own ablation shows it is required for the result we compare against. If you include it, document why.
2. MCP (mixing corrupted preferences, robust PbRL). Locate the exact paper and the official code. If no code exists, implement from the paper and list every deviation in docs/BASELINES.md.
3. QPA + RIME. QPA's query selection and replay combined with RIME's filter. Check that the two flags compose with no shared-state conflict, and test it.
4. PEBBLE with ensemble size 5. This is the control for POLAR's larger ensemble. Check whether ensemble_size is already a config key and only needs a value.

For each baseline, add a fidelity test that checks one concrete published mechanism detail, such as the buffer size or the replay mix. Do not try to reproduce published returns.

ENVIRONMENTS
- Check that each of these runs for 2,000 steps on CPU with the existing PEBBLE config: DMC walker_walk, cheetah_run and quadruped_walk; MetaWorld button-press, sweep-into and door-open. Use the versions RIME and TriTrust used; quote their papers.
- Record, for each env: the env id, the episode length, the reward scale, and the RIME paper's hyperparameters for that env (feedback budget, segment length, unsupervised steps).
- Measure per-step wall-clock on CPU for each env, so P6 can scale the phase-2 GPU median.

NOISE MODELS
- Mistake: teacher_eps_mistake ∈ {0.1, 0.2, 0.3}.
- Hard-pair (stochastic BT teacher): teacher_beta > 0. Pick the beta from the BPref paper's stochastic teacher and quote the source.
- Confirm both are reachable through config only.

OUTPUT
docs/BASELINES.md, the flagged code, the tests, and an environment table at results/review/PHASE3_ENV_READINESS.md.
Do not run anything on CARC. Commit by logical step.
```

---

## P6 — Phase-3 pre-registration draft

```
Draft the pre-registration for the phase-3 method study of POLAR. Write it as results/PHASE3_PREREG_DRAFT.md.
- It is a draft. It does not lock and it does not enter PREREG_SCOPE.yaml until Josh says so.
- It locks only after the phase-2 Amendment 2 Stage A blind-spot verdict, and before any phase-3 job is shipped.
- Do not read any phase-2 outcome file or any phase-2 Stage A output. Variance inputs come only from already-opened Plan B and Stoc records.

READ
results/PHASE2_PREREG.md (structure to copy: hypotheses, arms, seed blocks, endpoints, power, waves, empty-check, Stage A/B, replication, provenance, ship controls); results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_*.md; docs/POLAR_SPEC.md; paper/theory/polar_theory.tex; results/review/lit/POLAR_NOVELTY_2026-10.md; docs/BASELINES.md; results/review/PHASE3_ENV_READINESS.md; results/planb/planb_rime_power.json; results/seed_registry.yaml.

CONTENT
- Two branches, both written now:
  - Branch GO (blind spot confirmed): the full POLAR claim.
  - Branch NO-GO: POLAR presented as occupancy-weighted correction without the blind-spot motivation, with its out-of-sample component tested only as an ablation.
- Hypotheses. Each one gets its test, its alpha and its multiplicity correction across tasks.
  - H1: POLAR beats RIME on IQM of normalized final true return across the six tasks at Mistake ε = 0.2.
  - H2: POLAR closes at least a pre-stated share of the RIME-to-oracle-discard gap. Fix that share now from the theory and the pilot, not from phase-2 outcomes.
  - H3 (mechanism): POLAR's policy-weighted memorized-flip mass M_pol at freeze is lower than RIME's.
  - H4: POLAR is not worse than PEBBLE at ε = 0, with a non-inferiority margin stated now.
- Arms.
  - Main grid, all six tasks: PEBBLE, PEBBLE-K5, RIME, MCP, QPA, QPA+RIME, POLAR, oracle discard.
  - Ablation grid, walker_walk and one MetaWorld task: POLAR without weights; POLAR with in-sample scores; POLAR with shuffled rho; POLAR with true rho and true p (ceilings).
- Noise:
  - primary: Mistake 0.2;
  - secondary, on the ablation tasks only: Mistake 0.1 and 0.3, and the stochastic teacher;
  - plus ε = 0 for H4.
- Endpoints:
  - final true return (§3 definition) normalized per task;
  - IQM with stratified bootstrap CIs (Agarwal et al. 2021, rliable);
  - performance profiles;
  - mechanism metrics: detection precision and recall split by rho tercile, and M_pol.
- Sample size: power per hypothesis, using Plan B and Stoc variance scaled per env from P5's wall-clock table. If the full grid does not fit the budget, cut tasks before you cut seeds, and say which tasks.
- Budget: GPU-hours and SU, median and limit, computed as in Amendment 1. Plan waves under the queue cap of 100 so that every arm appears in every wave.
- Seeds: fresh blocks, verified free in results/seed_registry.yaml. Add the empty-check rule.
- Blinding:
  - Stage A: freeze-time quantities only;
  - Stage B: one opening for all arms;
  - an independent replica, as in phase 2;
  - provenance via SHIPPED_COMMIT.
- A paragraph titled "What would make us drop POLAR", with concrete outcomes and the action each one triggers.

At the end, list every number in the draft that still depends on an unfinished prompt (P1, P3, P4 or P5).
Commit the draft with a one-sentence message.
```
