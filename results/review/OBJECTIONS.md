# Objection register — null-space drift paper

**Role:** three hostile but fair reviewers (NeurIPS/ICLR learning-track empiricist; RLHF theorist; CoRL robotics).  
**Created:** 2026-09-28 (Prompt A), before Phase 1 GPU analysis.  
**Rule:** an objection is **closed** only with a linked artifact (commit hash, file path, figure, or quote with page/section). Otherwise it stays **open**.

Status legend: `open` | `partial` | `closed` | `wontfix` (limitation, stated as such).

---

## Table

| ID | Objection (as the reviewer would write it) | Severity | Closing evidence required | Owner | Gate/phase | Status | Link |
|----|--------------------------------------------|----------|---------------------------|-------|------------|--------|------|
| O1 | n=3 seeds, 1 failure, 1 task (Walker), 1 teacher (Mistake): this is an anecdote, not a phenomenon. | fatal | Held-out H2 (n≥8) ε=0.2; ≥1 second task; failure rate with CI; prereg PASS/FAIL on held-out. | E | Phase 3 / E4 | open | `results/HELD_OUT_FREEZE_RM_GRID_PLAN.md`; `results/multiseed_summary.json` (dev n=3 only) |
| O2 | Seed 12348 collapse may not reproduce under `dump_nullspace` / 260k re-run; Phase 1 sanity can VOID. | high | Phase 1 train.csv roll20 collapse on 12348; non-collapse on 20011/20012; commit of RESULTS. | E/F | Phase 1 | open | VOID, not closed: 12348 does not collapse, 20011 does at train step 194000, 20012 does not. `results/NULLSPACE_PHASE1_RESULTS.md` |
| O3 | Alternatives explain fail/ok without null-space: SAC instability; label corruption (would RIME fix it?); d^π shift after freeze. | high | Ablations: ε=0 oracle κ baseline; planted-drift; RIME/steer bake-off; visitation / on-policy vs fixed-ref. | E/M | Phase 1–4 | open | `results/CHECKPOINT_TIMING_READOUT.md` (log vs offline gap); lit: RIME deferred to B |
| O4 | κ depends on arbitrary τ; with ~1000 pairs in 256-d, F is near full rank so “soft null space” is a regularizer artifact. | high | EB-τ; κ-vs-τ curve; curvature-weighted F; null directions / label-shuffle percentiles (Prompt D). Theory: κ as confidence-width ratio (T4). | D/C | Phase 0 fix + D | partial | Sustained, not closed. Phase 1 sensitivity: Δ=20000 would flip descriptive condition 1; τ scale 0.01 reverses the freeze inequality. τ_EB sits on the grid ceiling at 100 while primary τ on member 0 at freeze is 1210.838305515402, 1132.303776786331, and 1395.485729939459. Null percentiles at freeze run from 24.5 to 42.5. `results/NULLSPACE_PHASE1_RESULTS.md` |
| O5 | Last-layer linearization is wrong: features φ drift; first-order Δr̂≈wᵀm may not match actual Δ mean episode r̂. | high | Full-network grad features (torch.func); predicted vs actual Δr̂; subspace angles of F over RM steps. | D | Prompt D | partial | Phase 1 reported. Predicted vs actual Δr̂ Pearson is 0.9935893652159128, 0.9915500438848663, and 0.9687720699005117. Full-net vs last-layer Pearson is 0.29635463831445163, 0.11057516518619899, and −0.2754136321667869, so the last-layer worry stands. Full-net τ is the low-rank spectrum (dense 50k Fisher not formed). `results/NULLSPACE_PHASE1_RESULTS.md` |
| O6 | T2 (dynamic separation: high pairwise acc, high policy regret under windowed queries) is unproven; “partial identifiability + active learning” is a slogan. | fatal (theory claim) | Closed-loop dynamic theorem + multi-round sim (not post-drift static only); or retract. | C | Prompt C | partial | Old T2→Prop. post-drift. T2-dyn BR+rate **proven**; soft entry **UNVERIFIED**. H4 basin: drift↑ with init β̂ and ↓ with teacher β (`c3_h4_entry_basin.png`). H1: needs soft BT (Mistake≈0). |
| O7 | Static math is known: BT MLE error along v bounded by ‖v‖_{Σ_D⁻¹} (Zhu–Jordan–Jiao 2023); soft U is posterior variance, not a new lemma. | high | Novelty rewrite: cite Zhu et al. for T1; claim only T2/T3/diagnostic/method. Lit full-read + NOVELTY_VERDICT. | B/C/G | Prompt B/C | closed | T1 = cited Zhu Lemma 3.1 only (`theory.tex`). **T1 under Mistake (deterministic+ε flips) = UNVERIFIED** as Zhu instance; toy Mistake sims show direction recovery (acc=Bayes) but no windowed drift. Lit: `zhu2023.md`, `NOVELTY_VERDICT.md` |
| O8 | Novelty vs Skalse 2023, Wolf/Kirk/Musolesi 2025, Fluri 2024, Karwowski 2023, QPA, DAPPER, RIME, PBRR, EvalStop, PreferenceEKF, ReCouPLe. | fatal (if pre-empted) | Full-read notes + explicit delta table; if any paper fully owns C1–C3, kill or reframe. | B | Prompt B | closed | `results/review/NOVELTY_VERDICT.md` — **no full C1–C3 pre-emption**; notes in `results/review/lit/` |
| O9 | Any method gain is “more / better-placed feedback,” not the mechanism; cross_random / audit confounds vs steer. | high | Pilot PASS: steer LQ > cross_random at equal budget; log steered-pair share; κ trajectories. | M/F | Method pilot | open | **Theory high-d equal-composition: steer≁≻cross_random** (d=8/32/128; q∈{0.1,0.3}×N∈{30,60}; multi-drift; n=40; all CIs include 0; NO_SEPARATION). C3→reframe as cross-time unless Walker pilot separates. `results/theory/SUMMARY.md` §Item3 |
| O10 | Failures rare (1/3 at ε=0.2) → stress setting is artificial; paper overfits a fluke seed. | high | Base-rate ≥10 seeds; choose pilot setting with ≥30% fail rate per METHOD_PILOT_PREREG; report CVaR. | E/M | Pilot | open | `multiseed_summary.json` fail@0.2: 1/3 |
| O11 | Baseline tuning unfair; your hyperparameter budget exceeds QPA/RIME/PrefPPO paper defaults. | med | FULL_EVAL_PREREG: paper-recommended HPs; equal tune budget documented. | M/E | E4 | open | not written yet |
| O12 | Statistics: seeds/arm, CIs, multiple comparisons, CVaR estimation underspecified. | high | Prereg: bootstrap CIs; Holm; stated CVaR-10% estimator; n per arm. | F/G | Pilot / E4 | open | Phase 1 PASS has no CI (dev only) |
| O13 | Scripted teachers only; no human feedback — robotics/LLM reviewers will reject transfer claims. | med | Honest Limitations; optional small human study or “scripted-only” scope lock in SCOPE. | G | Writing | open | B-Pref teachers in plan |
| O14 | Generality: one task, one teacher type, one algo (PEBBLE/SAC). PrefPPO / Stoc/Skip/Myopic / Meta-World missing. | high | E4 second task + teacher panel + PrefPPO arm; or Scope: Walker Mistake only. | E | E4 | open | `RESEARCH_NEXT.md` fork C |
| O15 | Offline vs online κ / alignment disagree (checkpoint-timing readout): training-stream κ may not match eval-mean-action reality. | high | Prompt D policy-mean check; report both; do not claim offline = online. | D/F | Phase 1 secondary | partial | Not closed. Phase 1 actor checkpoints were not copied, so policy-mean κ was not computed. `results/NULLSPACE_PHASE1_RESULTS.md` S8 |
| O16 | Archive + steering: compute / memory / wall-clock overhead not measured; may be impractical. | med | Log selection time + RSS; GPU-hour estimate in RUNLOG; overhead table in paper. | M/E | Method | open | hooks exist; no timing yet |
| O17 | Reproducibility / prereg integrity: hooks and prereg landed in **one** commit `4c851ca` after hooks were written; risk of peeking; smoke κ existed before lock. | high | Amendment dated before Phase 1 data; declare smoke≠evidence; never edit committed prereg; commit timeline in paper appendix. | 0/G | Phase 0 | partial | `4c851ca`; amendment `NULLSPACE_PHASE1_PREREG_AMENDMENT_2026-09-28.md`; CARC empty 2026-09-28; **prior held-out runs discovered, disclosed in AMENDMENT2, seeds moved** — `results/NULLSPACE_HELDOUT_AMENDMENT2_2026-09-28.md`, `results/SEED_REGISTRY.md` |
| O18 | κ high under benign exploration (false positives) → detector useless / harmful if used to steer. | high | ε=0 oracle κ distribution; planted-drift bias=0 vs >0; null-direction percentiles. | D/E | Phase 1 controls | partial | Not closed. Oracle window κ (n=15) min −0.0217264863897286, median 0.0043711128917464, max 0.0480506940939238, below the three ε=0.2 window maxima, but freeze-row null percentiles sit between 24.5 and 42.5, and planted bias 1 raises κ and lowers final roll-20 on 1 of 3 seeds. `results/NULLSPACE_PHASE1_RESULTS.md` |
| O19 | Probe uses training-stream episodes with exploration noise, not policy mean actions — κ may be noise-dominated. | med | Policy-mean rollouts at agent checkpoints (Prompt D §8); compare to train-stream κ. | D | Prompt D | partial | Same as O15. Actor checkpoints absent; policy-mean κ not run. `results/NULLSPACE_PHASE1_RESULTS.md` S8 |
| O20 | PASS rule has no effect-size / CI: “κ_fail > κ_ok” can be ε-noise on 3 points. | high | Treat Phase 1 as kill-test only; prediction claim only on held-out Spearman with bootstrap. | F | F1/F2 | open | Still open. The phase is VOID, so no noisy pass was claimed. The rule still has no effect size. `results/NULLSPACE_PHASE1_RESULTS.md` |
| O21 | Archive dump cadence may desync from RM updates / freeze (interact_count reset), so m is garbage. | high | Code audit + smoke step lists proving archives every `num_interact` before and after freeze. | 0 | Phase 0 | closed | Twelve in-scope runs share RM/prefbuf steps through 190000 and archives through 250000, including 210000, 230000, 250000 after the last RM update. Primary rows: 10, each at lag 40000. `results/phase1/INTEGRITY.md` |
| O22 | Preference buffer after freeze is stale; κ post-190k mixes frozen RM with new m — interpretation unclear. | med | Prereg: primary windows [100k,190k] and freeze≤190k; post-freeze κ secondary only. | F | Phase 1 | open | parent prereg PASS intervals |
| O23 | Ensemble spread of wᵀm already tried and failed as separator; κ may fail the same way. | med | Phase 1 FAIL → redesign (plan §9); do not retrofit. | F | Phase 1 | open | plan §3.4 ensemble note |
| O24 | Planted nuisance obs changes MDP / action dim — not the same Walker claim. | med | Label planted as mechanism test, not main result; keep Phase 1 on stock Walker. | E/G | D/E1 | open | Prompt D planted design |
| O25 | Query steering uses U m which needs the online archive; eval on other codebases (PrefPPO) needs a port. | med | Shared module + PrefPPO port tests; or limit method claim to PEBBLE. | M | E4 | open | not started |
| O26 | “Null-space drift” name overclaims linear-algebraic nullity; soft U confuses readers / reviewers. | low | Rename in paper to “unchecked-gain share” / “preference-coverage gap”; keep κ definition. | G | Writing | open | plan branding |
| O27 | SAC temperature / entropy bonus could look like unchecked reward gain. | med | Report α trajectory; κ on reward head only; ablate entropy in secondary. | D/F | Secondary | partial | α is reported beside κ (freeze values near 0.006 on all three seeds; correlations 0.39, −0.56, 0.45). κ is the reward head only. Entropy was not ablated, so this stays partial. `results/NULLSPACE_PHASE1_RESULTS.md` S9 |
| O28 | Multiseed finals already conditioned on selecting the interesting fail seed — selection bias for the paper story. | high | Held-out seeds chosen before κ; development autopsy quarantined (grid plan §0). | E/F | H1/H2 | open | `HELD_OUT_FREEZE_RM_GRID_PLAN.md` §0 |
| O29 | True return / collapse uses env GT reward — narrative must not imply learner trained on it. | med | Methods wording audit; GT eval-only. | G | Writing | open | Exp1 vocabulary rules |
| O30 | Concurrent PreferenceEKF / subspace inference (Zhou & Bıyık 2026) may own soft uncheckedness framing inside the same lab. | high | Full-read; cite; carve delta (closed-loop PbRL diagnostic + steer) or collaborate/merge claims. | B/G | Prompt B | closed | `results/review/lit/zhou2026_preferenceekf.md`; verdict **complement** (not conflict); cite U, own C1/κ/steer — `NOVELTY_VERDICT.md` §4 |
| O31 | Active preference learning already maximizes information along uncertain directions — steer may be a rebrand. | high | Lit: contrast info-gain / disagreement sampling vs drift-spanning |⟨Δg, U m⟩|; equal-budget bake-off vs feed_type=1. | B/M | B + pilot | partial | Lit: steer **distinct in objective** (`NOVELTY_VERDICT.md` §5; vs PEBBLE/PreferenceEKF/QPA/SENIOR); empiric bake-off still open (Owner M) |
| O32 | Phase 0 probe bugs (cross-member F; archive collapse window) show analysis fragility; other silent bugs likely. | high | Fixes + unit tests + amendment before Phase 1; A-loop after each milestone. | 0/D | Phase 0 | partial | this Prompt 0; tests `results/tests/test_nullspace_*.py` |
| O33 | No human baseline for “how often do roboticists already notice collapse from return plots?” — κ must beat trivial monitors. | med | Compare κ lead-time vs roll20-true and EvalStop-style k-drop on same runs. | F/E | E4 | partial | Not closed. On 12348, κ never exceeds both survivors’ window maxima. Roll-20 drop and the three-decline proxy rule fire at steps 26000 and 21000, during the initial climb, and 12348 does not collapse, so κ did not beat those monitors. Anti-alignment onset is 135000. `results/NULLSPACE_PHASE1_RESULTS.md` S10 |
| O34 | Walker-walk dense GT makes collapse obvious; claim may vanish on sparse / visual rewards. | med | Second task or Limitations: dense locomotion only. | E/G | E4 / writing | open | — |
| O35 | Determinism: MuJoCo / CUDA non-determinism → seed ≠ reproducible trajectory. | low | Report torch/cudnn deterministic flags; accept seed as trial id. | E | Ops | partial | All `nullspace_*.job` set CUBLAS + `deterministic=true`; `versions.json` at run start; Exp1 was **not** deterministic |
| O36 | The mechanism doesn’t occur under the scripted Mistake teacher in the toy. | high (scope) | H1 + Q7 + Q11. | C | C3–C5 | partial | **C6:** 2d linear soft-BT drift was warm-start artifact (H1 CHANGED→0). High-d soft BT still drifts. MLP+Mistake drift SURVIVES (Q7). Q11 angles ≈0 SURVIVES. |
| O37 | κ gives no lead time under abrupt (or gradual) policy updates. | high (diagnostic) | Q6 + Q10 lead if specificity PASSes. | C | C4/C5 | open | Q6 FAIL. **C6:** Q10 specificity now PASS (κ_abs/κ_gated) but **lead not re-run**. |
| O38 | κ_pred / look-ahead uncheckedness may not beat realized κ as an early warning. | high | Q6. | C | C4 | open | Q6 FAIL. |
| O39 | The H3 test setting in C3 was invalid (β=0.25; fixed_cross also fails; κ* never crossed). | high (methods) | C4 Q5 selection. | C | C4 | closed (as objection) | Confirmed. C6 Q5 still no eligible setting (SURVIVES). |
| O40 | No fix works in the toy closed loop (cross-time / pessimism / κ-trigger). | fatal (method) | C5 Q8–Q10 PASS any fix. | C | C5 | open | **C6/C8:** Q8/Q9 still FAIL under corrected metric. C7 soft-only ceiling **withdrawn** (C8: nuisance-zeroing cuts ≥50%). |
| O41 | κ ratio is non-specific (no-drift p95=1.0; cannot separate drift). | high (diagnostic) | Q10 AUROC ≥0.8 with CI excluding 0.5 for κ_abs or κ_gated. | C | C5 | open | **C6 κ_gated 0.945 INVALID** (no midranks + nan→0 ties; `C8_RESULTS.md`). Within-teacher still FAIL (C7/C8). **C9:** valid pre-update window, AUROC ≈ 0.5, still FAIL (`C9_RESULTS.md`). |
| O42 | Toy soft-BT drift / “no fix works” / κ FAIL may be optimization artifacts (under-converged SGD, MAX_FIT truncation, mean+ridge). | fatal (methods) | C6_AUDIT_PLAN: `fit_bt_exact`; re-run R1–R7. | C | C6 | partial | **2d soft drift = artifact.** **C8:** high-d soft-BT **regret** drift was also **scale-confounded** (reversed under unit-norm policy). |
| O43 | Even privileged oracles cannot cut high-d soft-BT regret → “null-space fix” may be impossible under soft teachers. | fatal (method) | C7 ceiling: zero-nuisance / θ★ / budget×K / pessimism / sharp teacher; prereg reading rules. | C | C7 | partial | C8 reading `nuisance_cause_fix_possible` was under drift_frac 0. **C9:** the one ceiling cell with primary drift ≥ 0.5 reads `generic_soft_teacher_estimation`, price 10× (`C9_RESULTS.md`). |
| O44 | Toy performance metric does not reward knowing the answer (softmax scale confound). | fatal (methods) | C8_PLAN: unit-norm policy; regret vs π★; oracle sanity suite that fails legacy. | C | C8 | closed | Guards in `tests/test_oracle_env_sanity.py`; legacy aliases retained. |
| O45 | C8 “drift_frac = 0” is mostly absolute fire 0.15 on a regret whose maximum is ≈0.157, and that unit-norm policy was also generating the data. | fatal (methods) | C9: regret thresholds as fractions of R_max; greedy label primary; concentration axis separate from evaluation; a cut counts only where primary drift ≥ 0.5. | C | C9 | partial | Guards G1–G5 pass. Linear toy has 0 C4-eligible cells. Q8/Q9 FAIL. One ceiling cell reads generic estimation, price 10×. Q2 FAIL with a valid window. `C9_RESULTS.md`. |
| O46 | Once the buffer pools many windows, cross-window structure identifies \(\hat m\) whenever the within-window covariances differ, so common-mode cancellation does not survive. | high (theory) | Linear buffer theorem: an iff, plus a counterexample in which the covariances differ and \(\hat m\) stays unidentified. | C | gauge note | closed (linear i.i.d.) | `results/theory/gauge.tex` Lemma on the pooled Gram and the diag(1,0) vs diag(2,0) counterexample. Neural features remain UNVERIFIED. |
| O47 | Memorizing flipped labels is direction-neutral, or else the weak coefficient grows with \(\varepsilon\) for every interpolating fit and every seed collapses. | fatal (theory) | Separate an amplified column from a unit-scale null; oracle regret 0; state what is not proved. | C | gauge note | partial | Exact kernel is \(\varepsilon\)-blind. Clamped ridgeless least squares is proved and the sim separates the null (ratio 13.089 at \(\varepsilon=0.2\); collapse 12/40 vs 0/40 at threshold 0.15). Walker conjecture UNVERIFIED. Small-prior BT median \(\lvert b\rvert\) falls, 2.426 to 0.662. `gauge.tex`, `gauge_noise_summary.json`. |
| O48 | Neutralizing \(k\) directions when the gauge kernel is larger leaves a whack-a-mole residual, so the neutrality proposition overclaims. | high (theory) | Either a vanishing remainder for \(k<\dim K\), or a sharp bound that says the residual stays. | C | gauge note | open | The bound is the attack: residual \(\rho\lVert P_{K\ominus N}\theta^\star\rVert\), attained in the leftover kernel. Full-kernel neutrality with slack 0 has remainder 0. Likelihood-ball extension UNVERIFIED. `gauge.tex` neutrality section. |
| O49 | \(\chi_\tau\) and \(\chi_{\mathrm{mag}}\) are Rashomon discrepancy, Rashomon capacity, or the Zhu width under new names. | high (theory) | A formal comparison that says which piece is which. | C | gauge note | partial | Level set = Marx–Calmon–Ustun with BT loss. \(\chi_\tau=1\) with unchanged training margins. Ellipsoid support function = Zhu width. \(\chi\) is not that width and not training-label multiplicity. `gauge.tex` Result 4. |

---

## Five most dangerous objections (and cheapest evidence)

1. **O8 (pre-emption)** — cheapest: Prompt B full reads + one-page NOVELTY_VERDICT; if pre-empted, stop method work.  
2. **O6 (T2 unproven)** — cheapest: linear MDP separation sim (Prompt C `sim_separation.py`) before a full proof.  
3. **O1 (n=3 anecdote)** — cheapest: H1 three held-out seeds with prereg M=κ; directional only.  
4. **O4/O5 (κ arbitrary / linearization)** — cheapest: Prompt D EB-τ + predicted-vs-actual Δr̂ on smoke/Phase 1.  
5. **O2 (12348 non-reproduce)** — cheapest: Phase 1 sanity on train.csv roll20 before any κ storytelling.

## Objections with **no** planned work currently

| ID | Gap |
|----|-----|
| O26 | Naming — writing only; easy but not scheduled until G. |

(O13 human feedback is scoped as Limitations rather than a planned study — treat as accepted `wontfix` unless a human pilot is added.)

O27 / O33 / O35 now have D secondary hooks / jobs (Phase 1 data still **not run**).

---

## Reviewer one-liners (current)

- **PbRL empiricist:** Kill-test on 3 seeds is fine as Phase 1; do not write an abstract until H2 and a second task exist (O1, O10, O14).  
- **RLHF theorist:** Static U is Zhu-style confidence width (O7); without T2 you have a diagnostic paper at best (O6). Watch same-lab PreferenceEKF (O30).  
- **CoRL robotics:** Scripted Mistake on Walker is not a robot preference system (O13, O34); show overhead and a non-locomotion task or own the limitation (O16, O14).

---

## Changelog

| Date | Event |
|------|-------|
| 2026-09-28 | Initial register (Prompt A). O17/O21/O32 marked partial after Phase 0 audit (no Phase 1 data). |
| 2026-09-28 | Prompt B lit: O7/O8/O30 → closed; O31 → partial (objective distinct; bake-off pending). Links: `results/review/NOVELTY_VERDICT.md`, `results/review/lit/`. |
| 2026-09-28 | Prompt C theory: O6 → closed (linear T2 + sim n=40, regret=c=0.300); O4 → partial (exact-null κ≡1 proven; neural EB-τ still D); O7 link += `results/theory/theory.tex` T1 cite; O9 theory note on \(\mathbb{E}[\Sigma_{22}]\) (sim low-N CIs overlap; Walker pilot still open). |
| 2026-09-28 | Prompt D secondary: O4/O5/O15/O18/O19/O27/O33/O35 → partial (secondary prereg `8a5ddc1`; probe secondary + oracle/planted jobs + determinism; Phase 1 GPU **not run**). |
| 2026-09-28 | Theory fix: O6 → **partial** (static T2 demoted to post-drift Prop.; closed-loop T2-dyn + high-d equal-composition steer pending/landed in same commit). |
| 2026-09-28 | Theory fix commit: O6 remains partial (T2-dyn partial); O9 theory note = steer≁≻cross in high-d equal-q sim; C3 reframe. |
| 2026-09-28 | Theory gaps filled: Mistake ε=0.1; q×N sweep + multi-drift O9 still NO_SEPARATION; steer 10× pool; T1-Mistake UNVERIFIED wording tightened (no unread cite). |
| 2026-09-28 | C3 prereg `f1bbfee` (`C3_PLAN.md`); runs: H1 **PASS** (BT mono), H2 **FAIL** (lead=0), H3 **FAIL** (≠beat random), H4 deliverable PASS. Added O36/O37. |
| 2026-09-28 | C4 prereg `949fddb`; Q5 **FAIL** (no eligible setting, 2 iters); Q6 **FAIL** (κ_pred lead≤0); Q7 **PASS** descriptive (MLP⇒Mistake drift). O38/O39 added; O36→partial. |
| 2026-09-28 | C5 prereg `be78bfc`; Q8/Q9/Q10 **FAIL**; Q11 descriptive PASS; **no fix for Walker**; O40/O41 added. C4 fixed_cross recommendation withdrawn. |
| 2026-09-28 | O17: prior held-out runs (job 12258788, seeds 21021–21023) discovered; disclosed in `NULLSPACE_HELDOUT_AMENDMENT2_2026-09-28.md`; H1 moved to 21081–21083 (`SEED_REGISTRY.md`). |
| 2026-09-28 | **C6 numerics audit:** O42 added. 2d soft-BT drift CHANGED→0 (warm-start artifact). Q5/Q8/Q9 SURVIVE FAIL. Q7/Q11 SURVIVE. **Q10 REVERSED** (κ_abs/κ_gated PASS). O36/O37/O40/O41 re-evaluated. `C6_AUDIT.md`. |
| 2026-09-28 | Foundation `nsd` + guards (`f71c24f`). Independent replication `6d0eca1`: Q10 PASS **CIRCULAR / NOT ESTABLISHED**; O41 reopened. HANDOFF_2026-09-28. |
| 2026-09-29 | C9 (`C9_PLAN.md`, `C9_RESULTS.md`). O45 added. Absolute 0.15 is 0.96·R_max at temp 0.2. Primary greedy drift does not clear the ≥0.5 bar (0 eligible cells). Q8/Q9 unchanged FAIL. Q2 FAIL with a valid pre-event window (AUROC ≈ 0.5). |
| 2026-10-03 | Gauge note (`results/theory/gauge.tex`). O46 closed for the linear buffer. O47 partial (squared-loss amplification proved; Walker conjecture UNVERIFIED). O48 open (whack-a-mole bound does not vanish). O49 partial ($\chi$ separated from training-label multiplicity; linearized exposure is the Zhu width). |
| 2026-10-06 | Test 1P Stage B. O50 added. Locked ten-run verdict is FAIL on both sealed sets; the sets agree, so the label is reportable. S1 was not opened. `results/GAUGE_TEST1P_RESULTS.md`. |
| 2026-10-06 | F-STOC. O51 added. A80 0/10 versus Mistake 3/10, accuracy gap 0.0092, verdict FAIL. `results/STOC_TEACHER_RESULTS.md`. |

---

## Appended 2026-10-06

| ID | Objection (as the reviewer would write it) | Severity | Closing evidence required | Owner | Gate/phase | Status | Link |
|----|--------------------------------------------|----------|---------------------------|-------|------------|--------|------|
| O50 | The freeze gauge does not separate persistent Walker collapse: with two E2 events in ten Mistake runs, neither co-primary clears the locked AUROC and Holm rule, planted χ_τ reverses on one seed, and mean oracle χ_τ sits above the collapsed runs. | fatal (empirical claim) | A later pre-registered pool that passes the same clauses on both implementations, or an explicit retraction of this Walker gauge claim. | E | Test 1P | open | `results/GAUGE_TEST1P_RESULTS.md` verdict FAIL. n = 10, one task, scripted Mistake teacher. |
| O51 | At matched label accuracy, a soft BT teacher should collapse Walker more often than Mistake ε=0.2. The F-STOC test does the opposite: A80 collapses 0/10 and Mistake 3/10, one-sided Fisher p = 1, and the logged accuracy gap is 0.0092. | fatal (for that transfer claim) | A later pre-registered contrast, on more than one task, in which the soft arm's collapse rate is higher and the one-sided test passes with the accuracy gap still ≤ 0.02. | E | F-STOC | open | `results/STOC_TEACHER_RESULTS.md` verdict FAIL. S1 was not pooled. |
