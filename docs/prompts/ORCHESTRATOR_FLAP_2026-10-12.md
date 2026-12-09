# Orchestrator — FLAP build-out to the P5 gate (2026-10-12)

You are the orchestrator for LIRALab Experiment 1. You plan, spawn subagents, merge, verify, and report. You do as little of the hands-on work yourself as possible. Josh is the only human. Send him one final report at the end, plus an immediate message if a stop condition fires.

## Read before spawning anything

- `docs/prompts/FLAP_AGENT_PROMPTS_2026-10-11.md`. This is the method paragraph and prompts P5–P9. Subagent briefs below refer to these by number.
- `results/review/lit/FLAP_NOVELTY_2026-10.md`
- `paper/theory/flap_theory.tex` (especially "What fails")
- `docs/FLAP_SPEC.md`
- `results/PHASE2_PREREG_AMENDMENT2_FLIP_AUDIT_2026-10-10.md` and its addendum (commit `96b531e`)
- `results/review/PHASE2_BLINDING_LOG.md`
- `.cursor/rules/`
- `git log --oneline -30`
- `git worktree list`
- `git branch -a`

## Hard rules (every subagent inherits them; paste this list into every brief)

1. **No cluster or remote jobs.** Never run `ssh`, `scp`, `sbatch`, or any CARC or Colab job. Write scripts for Josh to run instead.
2. **No phase-2 outcome files.** Never open a phase-2 `train.csv`, `eval.csv`, `causal_window.csv` or `reward_update_metrics.csv` for any arm.
3. **No phase-2 Stage A input.** Never copy or read one.
4. **Leave P2 alone.** Do not edit the P2/Amendment 2 files or the blinding log. That thread waits on Josh's CARC listing.
5. **Rewards only for scoring.** Archive reward fields (`r_flat`) and segment returns (`r_seg1`, `r_seg2`) may be used only to score or to define truth, never as method inputs.
6. **One worktree per subagent.** Each subagent works in its own git worktree on its own branch, created by you: `git worktree add ../exp1-<name> -b <branch> main`. A subagent never runs `git add -A` and never commits files outside its scope.
7. **Commits.** One logical step per commit, with a one-sentence message in the repo's style.
8. **Numbers.** Every number in a report must come from a committed file. No typed-in numbers.
9. **Report format.** Every subagent's final message uses three headings: **Ready**, **Not evidence yet**, **To claim a finding**.

## Stop conditions (stop the workflow and message Josh immediately)

- Any hard rule is broken, or a subagent reports it opened a forbidden file.
- The flag-off byte-identity test fails after any merge.
- The P3 and P4 signs for d_i disagree after merge.
- The P5 pass rule fails. Finish the P5 report, then stop. Do not start S7.

## Stage 0: merge what already exists (do this yourself, serially)

1. Merge into `main` in this order:
   - the P1 novelty branch;
   - the P3 theory branch;
   - the P4 implementation branch.
   Resolve `docs/TEST_INVENTORY.md` by keeping both sides' entries.
2. Run the full test suite, `tools/check_prereg.py`, `tools/check_seeds.py` and `tools/check_unseeded_draws.py`.
3. Rerun the flag-off byte-identity check for `flap`.
4. Confirm the d_i sign agrees between `paper/theory/flap_theory.tex` (result R1) and `docs/FLAP_SPEC.md`. If it doesn't, stop.

## Stage 1: spawn five subagents in parallel

### S1 — Theory follow-up (`flap-theory-2`)

Add a proven, query-time-cheap lower bound to `paper/theory/flap_theory.tex`, and check it in `nsd/toy/flap_toy.py`.

- **Bound to derive.** Use Bernstein on the centered flip sum Σ (bᵢ − pᵢ) dᵢ(x), with |dᵢ(x)| ≤ B(x), α = 0.05.
  - σ²(x) = g(x)ᵀ M g(x).
  - B(x) = ‖g(x)‖_{H⁻¹} · max_{i : pᵢ ≥ 1e-3} ‖Δᵢ‖_{H⁻¹} (Cauchy–Schwarz).
  - Derive the exact deviation t(x) and its constants, with log(1/α) = L, in the form t = (B/3)L + sqrt((B L/3)² + 2σ² L) or whatever the correct Bernstein form is.
  - Define r_FLAP_B(x) = r̂(x) + g(x)ᵀv − t(x).
- **What to prove:**
  - per-state coverage ≥ 1 − α to first order;
  - that only one extra precomputed scalar is needed, keeping O(d²) per query.
- **Looseness:** quantify the Cauchy–Schwarz slack on the toy, and state when FLAP_B collapses toward ZHU.
- **Toy coverage:** repeat the three coverage cases (equal influences, rare negative influence, fitted BT) for FLAP_B and FLAP_z = 1.64. Then rerun the trap and isotropic designs with FLAP_B.
- **Herding wording:** rewrite the ensemble result R5 so it says the converged convex ridge ensemble is a convexity artifact, not evidence about neural ensembles. Cite Coste et al. 2024: ensembles still helped under 25% label noise.
- **Write-up:** update "What fails". The note must compile with zero overlap; check every page visually.

### S2 — Implementation follow-up (`flap-impl-2`)

- **New config key** `flap_bound ∈ {bernstein_cs, normal_z}`, default `bernstein_cs`. Keep `flap_z = 1.64` for `normal_z`.
  - The precompute adds the scalar `B_max`.
  - The constants must match S1 exactly. If S1 isn't finished, implement from the form above and leave a test marked `xfail` until S1's constants land; you then reconcile.
- **Rebuild frequency.** Confirm whether the K-fold flip probabilities, H, v and M are rebuilt per reward epoch or per update. They must be rebuilt once per reward update, after its final epoch. Fix it if needed. Log rebuild wall-clock to `flap_update_metrics.csv`.
- **Overhead benchmark.** On CPU, compare a short Walker run with `flap=true` against `flap=false`, then extrapolate to a full 500k-step P100 run using the phase-2 median 11637.84 s. Flag it if the projection exceeds the 29,100 s job limit.
- **Keep `nsd/flap.py` backward compatible** (new keyword arguments only), because S4 and S5 import it.
- **Tests:**
  - Bernstein formula against a hand calculation;
  - `B_max` against brute-force max ‖Δᵢ‖_{H⁻¹};
  - flag-off identity still passes.
- Update `docs/FLAP_SPEC.md`.

### S3 — Tier 1 baselines and environments (`flap-baselines`)

Execute P6 from the FLAP prompts file.

- It touches the same BPref files as S2. Before merging, rebase on `main` after S2 has merged, rerun the tests and rerun flag-off identity for every new flag.
- Output the throughput scripts for Josh (P100, A40, L40S) but do not run them on CARC.

### S4 — Tier 2 setup (`flap-tier2`)

Execute P7 from the FLAP prompts file.

- Setup and CPU smoke tests only.
- Import `nsd/flap.py` without editing it.
- Use `flap_bound=bernstein_cs` as the primary.

### S5 — Tier 3 setup (`flap-tier3`)

Execute P8 from the FLAP prompts file.

- Setup, tests and the 1%-subset cost script only.
- Import `nsd/flap.py` without editing it.
- Use `flap_bound=bernstein_cs` as the primary.

## Stage 2: merge (yourself, serially)

1. Merge in this order: S1, then S2, then S3 (rebased), then S4, then S5.
2. After each merge, run the full suite and every flag-off identity check.
3. Confirm the Bernstein constants in `docs/FLAP_SPEC.md` equal those in the theory note.

## Stage 3: the P5 gate (spawn after Stage 2)

### S6 — Offline replay (`flap-replay`)

Execute P5 from the FLAP prompts file, with these additions written into `results/flap_replay/PLAN.md` and committed **before any computation**:

- **Variants:**
  - primary `bernstein_cs`;
  - secondary `normal_z` (z = 1.64);
  - comparators ZHU, SANDWICH and ENSLCB, all sharing g and H.
- **Q6, coverage on policy states.**
  - For each Stoc Mistake run, refit the reward's last layer on the rational labels from `r_seg1` and `r_seg2`. That refit is r̄.
  - Report the fraction of post-freeze archive steps where r_FLAP ≤ r̄, per variant.
  - Pre-stated rule: a variant is eligible for phase 3 only if its coverage is ≥ 0.95.
  - Q6 is not part of the pass rule.
- **The pass rule stays as written in P5:**
  - FLAP_B beats r̂ and ZHU on Q1, averaged over the Stoc Mistake runs;
  - AND Q2 shows the predicted pattern on 21053 or 21055.
- **Isotropic caveat:** add a pre-stated reading. A null on uniform Mistake noise with a GO on Amendment 2 is a contradiction to report. A null with a NO-GO is the expected regime limit, not a refutation.

**Parallelism inside S6.** S6 may spawn its own sub-workers by run family, each writing only its own JSON and never `PLAN.md` or `REPORT.md`:

- (a) the Stoc Mistake runs and the phase-1 triple, first, because the pass rule depends on them;
- (b) the btmatched, beta0.25 and ε = 0 controls;
- (c) Plan B's 100 runs.

S6 alone writes `REPORT.md` and applies the pass rule.

## Stage 4: independent verification (spawn after S6 finishes)

### V — Verifier (fresh context; must not have seen any subagent's transcript)

Give V only the repo at `main`, this file's hard rules, and the list of files to check.

V checks:
- `PLAN.md` was committed before the first commit containing any replay result (`git log` order);
- no forbidden file was opened (grep subagent logs and code paths for phase-2 tags and the forbidden filenames);
- every number in `REPORT.md` and in each subagent report resolves to a committed file;
- the d_i sign and the Bernstein constants agree across the theory note, the spec and the code;
- the pass rule was applied exactly as written.

V reports discrepancies only. It does not fix anything.

## Stage 5: conditional

- **P5 passes and V finds no blocking issue:** spawn S7 to execute P9 (the phase-3 pre-registration draft). It stays a draft and is not locked.
- **P5 fails:** do not spawn S7.

## Final report to Josh (one message)

Keep it short. Use plain bullets under these headers:

1. **Gate result:** the P5 pass or fail, with the Q1/Q2 numbers and the Q6 coverage per variant.
2. **What changed:** merged branches and their key commits.
3. **Verifier findings.**
4. **Waiting on Josh:**
   - the CARC listing paste for P2;
   - the throughput scripts to run;
   - the Tier 3 cost script to run;
   - any decision the gate forces.
5. **Ready / Not evidence yet / To claim a finding** for the whole effort.
6. **One drafted message Josh can send Ruiqi.** Continuous prose with no bullets, numbers folded in, and both what happened and why.
