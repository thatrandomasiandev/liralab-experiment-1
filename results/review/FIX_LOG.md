# FIX_LOG — theory toy development loop

**Rules:** failure → diagnosed cause → targeted fix → test vs simplest alternative.  
≤2 fix iterations per question. Never loosen a pass criterion.  
Do not edit committed `*PREREG*` / `*AMENDMENT*` / `C3_PLAN.md` criteria.

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F1 | steer ≈ cross_random (O9 / C3) | Cross-time Δφ already spans the drift direction by construction; scoring \|⟨Δφ,Um⟩\| adds little vs uniform archive–current pairs | Reframe C3 method to cross-time (not steer); Q5 tests *when* to spend cross budget (κ trigger), not steer scoring | Prior: NO_SEPARATION at d=8/32/128 | closed (reframed) |
| F2 | no κ lead (H2 FAIL) | Abrupt + gradual η-blend: κ and regret cross thresholds in the same round (harm and null growth coupled) | Q6: (a) κ_pred on next-step feature change; (b) delayed-harm variant (L from Exp1 106k anti-align gap) | Q6 FAIL after 2 iters | closed |
| F3 | no drift under Mistake/Equal (H1; O36) | Hard labels stay informative on residual clean–quirk pairs; BT soft labels are near coin-flips on small margins | Q7: Walker-like ingredients (MLP features, PEBBLE relabel, off-policy replay) under Mistake | MLP restores Mistake drift | closed |
| F4 | H3 invalid (O39) | Chosen β=0.25 so noisy that fixed_cross also fails (regret≈0.22≈windowed); κ*=0.5 never crossed in high-d | Q5: select β where windowed drifts AND fixed_cross cuts regret ≥50%; calibrate κ* from β=∞ percentiles | Q5 FAIL: no eligible (β,d) | closed |
| F5 | no fix: cross-time cuts ≤11% where windowed drifts | Equal-q random/archive cross pairs do not span enough corrective signal under soft BT + gradual η in high-d (C4 Q5 table) | C5 Q8: oldest_cross / contrast_cross; Q9: checked_reward / ensemble_LCB pessimism | Q8/Q9 FAIL (cuts still ~0.88–1.0) | closed |
| F6 | κ non-specific: no-drift p95 = 1.0 | κ is a ratio; when wᵀm≈0 under no-drift (or exact-null), κ→1 regardless of true drift risk | C5 Q10: κ_abs (scale-normalized) and κ_gated (require wᵀm > 2 SE) | C5: FAIL (AUROC 0.75). **C6 exact MLE: κ_abs/κ_gated PASS (REVERSED)** | closed (C5); reopened diagnostic under C6 |

## C6 numerics audit — 2026-09-28

**Diagnosed:** under-converged SGD (40–60 steps), C5 MAX_FIT=400 truncation, mean-NLL + fixed ridge.  
**Fix:** `fit_bt_exact` (SUM NLL + ½π₀‖θ‖², π₀=1, ‖∇‖<1e-8, all pairs). Legacy = `fit_bt_mle_truncated_legacy`.  
**Result:** 2d soft-BT drift CHANGED→0 (artifact); Q5/Q8/Q9 SURVIVE as FAIL; Q7/Q11 SURVIVE; Q10 REVERSED FAIL→PASS for κ_abs/κ_gated. See `C6_AUDIT.md`.

### C6 Q10 circularity — 2026-09-28
| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| O41/Q10 | Independent replication cannot establish κ_gated PASS; κ_abs≈1 under cell protocol | Q10 positives/negatives confound soft vs hard teacher cells; strict pre-event scores → chance; audit JSON lacks per-seed traj | Export trajectories; circularity variants mandatory before citing Q10 PASS; do not cite 0.999 without check | CIRCULAR / NOT ESTABLISHED (`6d0eca1`) | open |

## C7 ceiling + within-teacher — 2026-09-29

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| O40/C7-Q1 | No closed-loop soft-BT fix halves regret | Soft labels keep quirk actions competitive under softmax temp 0.2; unused dims / budget / SD-pessimism do not remove that | Ceiling oracles (C7_PLAN): zero-nuisance, θ★, budget×K, sharp teacher, pessimism z∈{1,2,3} | Only `teacher_sharp` PASS cut≥50%; price of blind spot **>30×**; reading=`soft_teacher_bottleneck` all cells | closed (diagnosed) |
| O41/C7-Q2 | Within-teacher κ_abs AUROC cannot be computed | Init θ₁=0.8 → true regret ≥0.15 at round 0 for all immediate seeds; delayed-harm still fires at round 0 for 159/160 | Delayed-harm L=0.5 (prereg); strict pre-event scoring | UNDERPOWERED / FAIL PASS rule; replication OK | open (protocol gap) |

Artifacts: `C7_PLAN.md`, `C7_RESULTS.md`, `sim_c7_summary.json`, `results/runs/c7_*`, `results/replication/c7/`.

## C8 scale-invariant metric — 2026-09-29

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| C7-metric / O43 | Ceiling said only sharp teacher helps; θ★ oracle left large regret | HD softmax used raw θ̂/temp — sharpness tracked ‖θ̂‖ not direction (**environment whose metric does not reward knowing the answer**) | Unit-normalize θ̂ before softmax; regret vs π★=softmax(θ★_dir); legacy aliases kept | Sanity S1–S3 PASS corrected / FAIL legacy; C8 ceiling → **nuisance_cause**; C4 regret-drift **reversed** to 0 | closed |
| C6-κ_gated-0.945 | Audit AUROC 0.945 unreproducible (~0.53 midrank) | `sim_c5.auroc_scores` sequential ranks **without midranks** + `use_nan_as_zero` → mass ties at 0 inflate AUROC | Document difference; guard `tests/test_auroc_midranks_guard.py`; use `nsd.stats.auroc` only | Demo broken≈0.96 vs midrank≈0.69; Q8/Q9 cuts unaffected | closed |

Artifacts: `C8_PLAN.md`, `C8_RESULTS.md`, `sim_c8_summary.json`, `results/runs/c8_*`, `results/replication/c8/`.

## Iteration log (C5)

### C5 runtime iter0 — 2026-09-28
Killed first sim_c5.py after ~28min wall / 300min CPU with zero flushed output: full-buffer BT-MLE + 5× ensemble every round at T=48 was intractable.
**Fix (not criterion):** truncate fit to last MAX_FIT=400 pairs; skip ensemble unless needed; flush prints. Re-run.

### C5 Q10 iter1–2 — 2026-09-28
| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F6/Q10 | κ_gated AUROC nan; κ_abs 0.75 | SE=0 / all-undefined gated; signed score <0.8 bar | SE floor; gated non-alert=0; try \|κ_abs\| scoring | \|κ_abs\| worse (0.32); still FAIL | closed (2/2) |

### C4 history (abridged)
See prior commits for Q5–Q7 iters.

## Ops — CARC startup hang (2026-09-29)

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| OPS-e21-16 | Phase 1 array tasks 0–1 (job 12454997, seeds 12348 / 20011) **TIMEOUT after 10h** on node **e21-16** with **completely empty** stdout/stderr; task 2 (seed 20012) **COMPLETED in 1h37m** on a different node. Same script/wave as oracle/planted/heldout/stoc (12454998–12455001), which all completed on P100/10h. | **Node-level GPU hang during startup** — unbounded `nvidia-smi \|\| true` (and/or CUDA init) can block before any training print, burning the full walltime with empty logs. Not seed-specific (same job; only node differs). | **Guard:** job-generator startup watchdog — timestamped heartbeat (hostname) as first action after `set -euo`; `timeout 60 nvidia-smi` → exit **91**; `timeout 120` Python CUDA alloc+matmul → exit **92**; export `NSD_HOSTNAME` / `NSD_GPU_NAME` into `versions.json` via `nsd.versions`. Regenerated all `nullspace_*.job` from specs (P100 / 10h + watchdog). | Template render asserts watchdog lines (`tests/test_job_startup_watchdog.py`); `nsd.versions` unit test. Phase 1 tasks 0–1 resubmitted with `--exclude=e21-16`, 5h, P100 (job id PENDING). | closed (guard landed; retry in flight) |

**Symptom:** ten-hour timeouts with empty logs on one node.  
**Root cause:** node-level GPU hang during startup.  
**Guard:** startup watchdog in `tools/make_job.py` / regenerated null-space jobs.  
**Regression test:** `tests/test_job_startup_watchdog.py`.  
**Ops trail:** `results/runs/RUNLOG.md`, `results/seed_registry.yaml`.

## C9 threshold scale and pre-event window — 2026-09-29

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| C8-fire-0.15 | Windowed drift_frac = 0 in all four C4 cells under the corrected metric | **A threshold calibrated on a different scale than the quantity it thresholds.** `REGRET_FIRE = 0.15` was half of α=0.3 when max regret was α. After C8, R_max(temp=0.2)=0.1569, so 0.15 is 0.96·R_max | Every regret threshold is a fraction of R_max. Secondary fire is r̃>0.5. Primary label is greedy nuisance (θ̂_j > α θ̂_0), temperature-free. Both labels reported | G1–G5 PASS. G4: 40° tilt regret 0.128, r̃=0.816, absolute rule silent. Sweep: secondary label 0.57 at temp 0.2, d=32, β=0.5. Primary greedy stays under a stable 0.5 bar (0 eligible cells) | closed (class guarded) |
| C9-Q2-empty-window | Strict-before κ_abs was NaN for 396/480 seeds after the clean-lean init gate had passed | Rounds were logged after the MLE update, so the verified round-zero state was never scored. First learning round already tripped the greedy label | Pre-update snapshot on a separate RNG (learning draws unchanged). Guard `test_preupdate_round_keeps_a_finite_preevent_score` | Gate 12/12 cells at fraction 1.0. 480/480 scores finite. AUROC ≈ 0.5 in every powered cell. Q2 FAIL | closed (window valid; test fails) |

Artifacts: `C9_PLAN.md`, `C9_RESULTS.md`, `sim_c9_summary.json`, `c9_tables.json`, `results/runs/c9_*`, `results/replication/c9/`.

## Prereg linter assumed runs would never be local — 2026-09-30

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| LINT-local-runs | `make check` failed for every agent: `tools/check_prereg.py` listed every non-smoke `versions.json` under `BPref/exp` as `unexpected non-smoke run versions.json present` | **A timing check that assumed data would never be local.** The ban was written when no real null-space run was supposed to be on the Mac. Since 2026-09-29 the 45 runs are a legitimate copy. Deleting the check would drop the guarantee that a prereg precedes its data | Per-document clock in `results/review/PREREG_SCOPE.yaml`. First commit time versus the earliest in-scope run start (`versions.json` `start`, else `train.csv` modification time; file contents are not read). A document committed after that start passes only with a section titled `Data-present declaration` and a manifest of SHA-256 over the raw bytes of every in-scope input. `GAUGE_TEST1_PREREG.md` (first commit 2026-09-30T10:57:17-07:00, earliest in-scope `train.csv` 2026-09-28T19:06:23-07:00) is covered by `GAUGE_TEST1_AMENDMENT_2026-09-30.md` and `GAUGE_TEST1_MANIFEST.sha256` (72 checkpoint files). `NULLSPACE_PHASE1_PREDICTION_2026-09-28.md` (first commit 2026-09-28T21:26:51-07:00) is after the same Phase 1 clock; it is covered by `NULLSPACE_PHASE1_PREDICTION_AMENDMENT_2026-09-30.md` and `PHASE1_PREDICTION_PRESENCE.sha256` (45 `train.csv` files). Neither committed document was edited | `tests/test_prereg_linter.py`: pre-data passes; post-data without a declaration fails; post-data with a declaration and a matching manifest passes; a changed file fails the recorded hash | closed (class guarded) |

## A test whose pass depends on an unseeded draw — 2026-10-01

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| LOWRANK-flake | `tests/test_fullnet_lowrank.py::test_lowrank_matches_dense_probe` failed once and passed on rerun | **A test whose pass depends on an unseeded draw.** `tiny()` builds `nn.Linear` from the process-global torch generator, which is not seeded. Some of those draws make the fixed atol/rtol (`1e-6` / `1e-7` / `1e-5`) smaller than the float32 gap between `np.outer` on the dense probe's float32 gradients and the float64 Gram. Seeds 8, 28, and 33 of 80 failed that way (kappa or Woodbury). | Seed `torch.manual_seed(0)` before the draw. Replace the absolute tolerances with the stated bound: `‖F−AAᵀ‖_F ≤ ε₃₂ ‖A‖_F²` (ε₃₂=2⁻²³), Weyl plus eigensolver backward error, and `‖Uy−Uz‖ ≤ ‖δ‖₂/σ_min(H)·‖z‖` plus `n² ε₆₄ κ(H) ‖y‖`. κ and ρ gaps are that vector error propagated. Guard: `tools/check_unseeded_draws.py`, run from `tools/check_seeds.py`, flags a test path that reaches numpy, torch, or random without a fixed seed. | Bound held on 200 weight seeds (max Gram ratio 0.36, max Woodbury ratio 0.64). Pytest of this test, 200 process seeds (`PYTHONHASHSEED` 0–199): FAILS 0 | closed (class guarded) |

## A default-off flag that was not proven inert — 2026-10-02

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| RIME-inert | `rime=false` was claimed not to change PEBBLE because a 6,000-step probe did not match `cf3115da…`, and that mismatch was then blamed on the flag. The smoke used `reward_batch=128` and left the reward model on MPS. | **A default-off flag that was not proven inert.** The committed Walker golden is a probe of a non-deterministic run (`deterministic` was false; the reward model selects MPS when that backend exists). MPS is not a bit-stable device. The golden row is also aligned at reward-model step 4000, which the fixture README's recipe does not produce: the yaml default `reward_batch` is 128, already above `max_feedback=40`, so the only query session is step 2000. | No training-path edit. The diff `4d5ba58..HEAD` that the default reaches is the `if self.rime` branches, and those branches are skipped when the flag is false. Guard: `tools/rime_false_differential.py` plus `tests/test_rime_false_inert.py`. Both processes force `reward_model.device = cpu` after import, one thread, `deterministic=true`. The pytest is the same pair with the step counts cut down. `train.csv` column `duration` is wall-clock and is the only field excluded. | Full smoke, Walker, seed 99999, 6000 steps, `reward_batch=10`, `rime=false` on HEAD vs `4d5ba58`: 24 artifacts, final actor/critic/critic-target and all three reward models, every prefbuf and archive, and `reward_update_metrics.csv` are byte-identical. `train.csv` differs only in `duration` (four rows, e.g. row 0 `88.629…` vs `82.951…`). Short pytest: identical. Golden recipe on CPU at both commits: probe SHA-256 `b1d2e5e212655351b5160d9ea45fc664ec391756910cfc8cfdbdc3e4d35f37d7`, not `cf3115da…`. Swapping the tag to `smoke_delta2k` still does not match. The stored golden is not reproducible. The parent-vs-HEAD differential is the guard. | closed (class guarded) |

## A constrained search that never lands in its feasible set — 2026-10-03

No outcome file was opened for this diagnosis. The counts below come only from
the 42 committed blind Stage A records in `c1ae188`; the aggregate containing
them is `90da4e7`.

| Gauge | Objective | Feasible / restarts | Median final likelihood drop | Median allowed drop | Median excess | Median final surrogate penalty |
|---|---|---:|---:|---:|---:|---:|
| Primary ensemble | χ_tau | 1,305 / 1,344 | 10.642 | 11.674 | -0.696 | 0.000 |
| Primary ensemble | χ_mag | 0 / 1,344 | 124.427 | 11.674 | 108.000 | 1.822 |
| Secondary h, width 32 | χ_tau | 169 / 1,344 | 35.366 | 11.674 | 20.804 | 0.068 |
| Secondary h, width 32 | χ_mag | 168 / 1,344 | 290.765 | 11.674 | 274.898 | 11.808 |
| Secondary h, width 64 | χ_tau | 405 / 1,344 | 16.238 | 11.674 | 2.077 | 0.001 |
| Secondary h, width 64 | χ_mag | 168 / 1,344 | 423.493 | 11.674 | 409.458 | 26.196 |
| Secondary h, width 128 | χ_tau | 892 / 1,344 | 11.132 | 11.674 | -0.046 | 0.000 |
| Secondary h, width 128 | χ_mag | 168 / 1,344 | 612.309 | 11.674 | 599.215 | 56.103 |

Each row pools all 42 runs, four epsilon multiples, and eight restarts. Every
record has `n_valid_pairs = 800`. “Allowed drop” is epsilon times that
restart's multiple. The final penalty is
`100 * (max(0, likelihood_drop - allowed_drop) / 800)^2`; it is diagnostic
only and is not the hard feasibility rule.

At the primary gauge, χ_mag was infeasible at every multiple: 0/336 at 0.5,
1, 2, and 4 times epsilon. At 1×epsilon, its median final drop was 118.588
nats against a median allowance of 8.513, and its median penalty was only
1.905. In contrast, primary χ_tau was feasible for 315/336, 321/336, 333/336,
and 336/336 restarts at the four multiples. All 42 Stage A records therefore
ended INCOMPLETE because primary χ_mag was undefined. All 42 independently
implemented replica records also ended with `chi_mag_undefined`. This is a
failure of the locked constrained-search procedure, not evidence of an
implementation-specific failure.

| ID | Failure | Cause | Fix | Dev result | Status |
|---|---|---|---|---|---|
| TEST1P-feasible-set | **A constrained search that never lands in its feasible set.** The objective-only χ_mag gradient drove all 1,344 primary final iterates outside the hard likelihood constraint. | The locked surrogate divides the violation by 800 before squaring and multiplies by only 100. At the observed primary overshoot, its median contribution was about 1.8, too small relative to the scale-seeking objective. Feasibility was checked only after Adam step 400, so there was no mechanism that returned an infeasible trajectory to the constraint boundary. | Amendment 6 projects each infeasible final iterate back along the ray from the frozen reference to the final iterate, using a 40-step largest-feasible-alpha bisection. **Guard 1:** before an array can be generated, a full local real-run procedure must finish with defined χ_tau and χ_mag; generation refuses otherwise. **Guard 2:** a real-scale fixture must fail if any objective has no feasible restart. Boundary-projection and feasible-final-iterate tests separately guard the repair. | Pre-fix committed records: primary χ_mag 0/1,344 feasible; primary χ_tau 1,305/1,344 feasible. The independent replica failed identically at the record level. The local timing run would have tripped Guard 1 before array generation. | closed for generation: Amendment 6 is in both implementations, and the oracle-12345 CPU smoke defined both co-primaries |

2026-10-04: the repaired oracle seed 12345 CPU smoke finished in 10993.607 s with `incomplete` false. Both co-primaries are finite at 0.5, 1, 2, and 4 ×ε. Every primary and secondary restart in that record is feasible after the ray. Primary χ_mag was projected on 8/8 restarts at each multiple; primary χ_τ was already feasible on 8/8, so none of those were projected. This is the generation gate, not a Test 1P verdict.

## Replica reads outside its allowlist — 2026-10-06

The F-STOC replica's returned file-access log includes the analysis script, the results file, the measured JSON, and the Stage B scorer. The Test 1P sigma subagent's grep was the earlier breach of the same class. Both allowlists were sentences in the launch instruction.

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| REPLICA-ALLOWLIST | replica reads outside its allowlist | Allowlists were enforced only by instruction. | Guard: replicas run inside a sandbox that contains only allowlisted files (`tools/replica_sandbox.py`). Mandatory for future replica launches (`docs/ENGINEERING.md` §10). | `tests/test_replica_sandbox.py`: a forbidden file is absent from the sandbox; a destination inside the repo is refused before any copy. | closed (class guarded) |

The sandbox removes forbidden files from the replica's working tree but does not confine a subagent, whose tools can still read the rest of the disk (shown by the F-STOC rerun, e01ad86). For any replica whose blindness a verdict depends on, the replicator must be a separate top-level session whose workspace root is the sandbox directory, launched by Josh rather than spawned by the analysis agent. Its returned object is committed before comparison, as now.

## Plan B H2 submission-state erratum — 2026-10-06

The facts below come from Josh's CARC commands on 2026-10-06 and are recorded in `results/PLANB_RIME_ERRATUM_H2_2026-10-06.md`. No H2 outcome file was opened for this fix log entry.

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| JOB-STATE-DIVERGENCE | repo record of a job's submission state diverges from CARC | The Plan B prereg copied the repo state at `bfa60bd` ("empty-check pending") without a dated CARC check; the H2 submission itself was never recorded the same day. | Guard: any prereg that names a reserved or unsubmitted block must include Josh's dated `sacct` output for that block's job name. | Erratum records that H2 job `12616246` completed on 2026-10-03, then excludes H2 from Plan B H_H rather than retrofitting it into the pool. | closed |
| CARC-BLINDING-ATIME | blinding of CARC outputs cannot be verified after the fact | Access times on `/project2` are not recorded for reads: Josh's positive control read an already-opened Stoc Mistake `eval.csv`, and its access time still equaled modification time. | Guard: every CARC submission is recorded in the repo the same day, with the job id and the statement "outputs not opened"; any later opening is recorded when it happens. | H2 is marked possibly seen and excluded from Plan B H_H; future confirmatory reuse requires a new pre-registration that treats it as possibly seen. | closed |

Plan B runtime-check deviation: `results/review/PLANB_BLINDING_LOG.md` records Josh's 2026-10-06 `tail -3` view of `carc/logs/planb-rime-12747853_0.out`; future runtime checks must filter to step and duration only, e.g. `grep -o "S: [0-9]*\|D: [0-9.]* s"`.

## Archive ships with a null git hash — 2026-10-07

Plan B `versions.json` records `git_hash` null (`results/PLANB_RIME_RESULTS.md`). `_write_versions_json` asked `git rev-parse HEAD`, and a git archive has no `.git`, so the call failed. Those Plan B hashes are not rewritten.

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| ARCHIVE-GIT-HASH | a shipped run cannot name its commit | `versions.json` took `git_hash` only from `git rev-parse`, which fails inside a git archive. | The ship writes `SHIPPED_COMMIT` (one line, forty lowercase hex digits) into the archive root. `_resolve_git_hash` copies that line into `git_hash` when it is present, and still falls back to `git rev-parse` on a checkout. Neither present stores null. | `tests/test_shipped_commit.py`: a tree with `SHIPPED_COMMIT` and no `.git` records that hash in `versions.json`; a tree with neither records null; a tree with both records the file, not `rev-parse`. | closed (class guarded) |
