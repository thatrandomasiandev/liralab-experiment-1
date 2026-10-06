# Replica provenance — 2026-10-01

Commit `07ca62a` was written by a separate subagent. This session had already written `nsd/gauge.py` and `nsd/stage_a.py` before launching it. The subagent’s own log, after the instruction below, contains no read of those files.

Beyond the two preregs, their amendments, and the replication rule, the instruction named the package, the CLI, the output path, task ids 0–41, exit code 93, the JSON fields, and a ban on printing χ or running the 42-run grid. It told the subagent to resolve an ambiguity in the way less favorable to the hypothesis that high χ predicts persistent collapse. It restated the ε bootstrap and “selection on the fit archive only,” both of which are already in Test 1. It did not state the Adam hyperparameters, the 1e-4 slack, the member order, or whether ξ is normalized.

Two sentences are implementation choices that are not in those documents:

- Kendall. The instruction says to follow the displayed §b formula, and if the printed constant 1/3 disagrees with that formula and with SciPy, not to retune the formula to hit 1/3. The prereg says to stop unless the formula returns 1/3. That is a numerics choice.
- Device. The instruction says `--device cuda` with TF32 off, cuDNN deterministic, benchmark off, and `torch.use_deterministic_algorithms(True)`. The prereg says no CUDA. That is a device choice. It is not an ξ, ordering, or selection choice.

ξ normalization was not described. Parameter order was not described. Selection tie-breaks beyond the fit-archive sentence were not described.

## Launch instruction

```
You are the independent replicator for LIRALab gauge Test 1P Stage A. Repository: /Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1

You must NOT read, open, or search any of these:
- nsd/gauge.py, nsd/stage_a.py, nsd/permitted_loader.py, nsd/__init__.py
- tests/test_gauge_test1p_stage_a.py, tests/test_gauge_test1p_blinding.py
- results/GAUGE_TEST1P_STAGE_A_AMBIGUITIES.md
- results/probe_nullspace_drift.py, results/phase1_fullnet_lowrank.py
- train.csv, eval.csv, causal_window.csv, reward_update_metrics.csv for any run
- preference-buffer keys r_seg1, r_seg2, val_r_seg*; archive keys r_flat, targets
- any H1 run (seeds 21081, 21082, 21083, experiment names containing heldout_h1)
- results/STOC_TEACHER_RESULTS.md and any F-STOC output
- results/NULLSPACE_PHASE1_RESULTS.md, results/GAUGE_TEST1_RESULTS.md, results/GAUGE_MEMORIZATION_RESULTS.md, results/GAUGE_TEST1P_RESULTS.md
- any existing results/gauge/test1p_stage_a.json

You MAY read only:
- results/GAUGE_TEST1_PREREG.md
- results/GAUGE_TEST1_AMENDMENT_2026-09-30.md
- results/GAUGE_TEST1P_PREREG.md
- results/GAUGE_TEST1P_AMENDMENT_2026-09-30.md
- results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md
- results/review/GAUGE_TEST1P_MANIFEST.sha256 (paths and hashes only; do not open the listed csvs)
- BPref/reward_model.py, only enough to know gen_net and the npz key names written by the dump helpers
- results/NULLSPACE_HELDOUT_AMENDMENT5_2026-09-28.md and results/NULLSPACE_PHASE1_PREREG.md ONLY if you need them; you do NOT compute M_abs. Skip them.

Implement an independent replica. Do not import nsd.gauge, nsd.stage_a, or nsd.permitted_loader. Put the code in a new package replica_test1p/ at the repo root, plus tests/test_replica_test1p.py. Where the prereg is ambiguous, write the ambiguity in results/GAUGE_TEST1P_REPLICA_AMBIGUITIES.md and resolve it in the way less favorable to the hypothesis that high χ predicts persistent collapse. Do not copy another implementation.

Scope of a run (narrower than full Stage A):
- Recompute ε exactly as the Test 1 prereg specifies (B=1000, numpy Generator PCG64 seed 20260930, choice with replacement, quantile 0.95 method linear).
- χ* for both co-primaries (χ_τ and χ_mag), primary gauge only (the 3-member ensemble mean), at 1×ε only. 8 restarts, 400 Adam steps, the specified surrogate, seeds, and selection on the fit archive only. Report the score-archive χ of the selected restart.
- The random-member control, one draw, exactly as specified.
- Do not compute secondary widths, other ε multiples, ensemble-std, or M_abs.

Loader: physically read only buffer_seg1, buffer_seg2, buffer_label; sa_flat and episode indexing; reward_model_190000_*. Requesting r_seg1, r_flat, or targets must raise before those bytes are read.

CLI, exactly:
  python -m replica_test1p.run --task-id N --device cuda --manifest PATH --repo PATH
Optional --out PATH. Default output:
  results/runs/gauge_test1p_replica/{experiment}_seed{seed}.json
--task-id is the row index in the Test 1P Population table (0..41), same order as that table. Before computing, re-hash that run's six inputs (three reward_model_190000_*.pt, prefbuf_190000.npz, archive_170000.npz, archive_190000.npz) against the manifest. If any path is missing from the manifest or the SHA-256 differs, exit with code 93 and do not write a χ. Use deterministic CUDA settings when --device cuda (no TF32, cudnn deterministic, benchmark off, torch.use_deterministic_algorithms(True)). Refuse device mps. CPU is allowed for tests.

The JSON record must include: experiment, seed, pool, incomplete, incomplete_reason, epsilon, chi_tau, chi_mag, random_member (alpha, likelihood_drop, chi_tau, chi_mag), input_hashes, versions (torch, numpy, scipy), device. Do not print any χ value. Print only timing and the output path.

Tests, before any real Walker run:
- forbidden keys raise
- Kendall τ-b matches scipy, including the prereg fixture (follow the displayed §b formula; if the printed constant 1/3 disagrees with that formula and with scipy, record the disagreement and do not retune the formula to hit 1/3)
- identical seeds reproduce on this machine
- an infeasible candidate is rejected
- the score archive cannot change selection
- a synthetic case where a large likelihood-invisible reordering exists gives large χ, and one where none exists gives χ near zero

Do NOT run the 42-run grid. Do NOT use MPS. Do NOT write results/GAUGE_TEST1P_RESULTS.md or results/gauge/test1p_stage_a_replica.json.

Another agent is editing this repo. Stage and commit ONLY files you create, by explicit path (never git add -A or git add .). Re-read any shared file immediately before editing it and append rather than rewrite. Run make check and commit only after it passes. Commit message style is one imperative sentence about why.

Return: the commit hash, the list of files you created, the CLI you implemented, and any ambiguity you resolved. Do not report any χ next to any seed.
```

## File-access log

Calls after the instruction. A glob lists names. It is not a read of file contents.

| Call | Target |
| --- | --- |
| Glob | `results/GAUGE_TEST1*.md` |
| Glob | `results/review/GAUGE_TEST1P_MANIFEST.sha256` |
| Glob | `**/Makefile` |
| Read | `results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md` |
| Read | `results/GAUGE_TEST1P_PREREG.md` |
| Read | `results/GAUGE_TEST1P_AMENDMENT_2026-09-30.md` |
| Read | `results/GAUGE_TEST1_PREREG.md` |
| Read | `results/GAUGE_TEST1_AMENDMENT_2026-09-30.md` |
| Read | `Makefile` |
| Grep | `BPref/reward_model.py` for `gen_net`, dump, and buffer key names |
| Grep | `BPref/**/*.py` for `savez`, `sa_flat`, `buffer_seg1`, `episode_starts` |
| Read | `results/review/GAUGE_TEST1P_MANIFEST.sha256` |
| Read | `BPref/reward_model.py` (four reads) |
| Grep | `BPref/reward_model.py` for reward forward and ensemble |
| Grep | `tools/*.py` for `check_prereg`, `test1p`, `replica` |
| Glob | `tests/test_*.py` |
| Read | `tools/check_prereg.py` (two reads) |
| Read | `tools/check_seeds.py` (two reads) |
| Glob | `pytest.ini` |
| Glob | `conftest.py` |
| Grep | `tools/**/*.py` for `gauge`, `replica`, `forbidden`, `sha256`, `prereg` |
| Grep | `tools/check_unseeded*.py` for unseeded samplers |
| Read | `results/review/PREREG_SCOPE.yaml` (two reads) |
| Read | `tools/check_unseeded_draws.py` |
| Grep | `tools/export_macros.py` |
| Glob | `replica_test1p/**` |
| Read | `tools/export_macros.py` |
| Shell | SciPy `kendalltau` on the fixture, and the local torch, numpy, and scipy versions |
| Shell | Oracle seed 12345 `prefbuf_190000.npz` and `archive_170000.npz`, permitted keys only (`buffer_seg1`, `buffer_seg2`, `buffer_label`, `sa_flat`, `episode_starts`, `episode_lengths`, `n_episodes`): shapes and dtypes |
| Grep | `.gitignore` |
| Shell | Oracle seed 12345 `reward_model_190000_0.pt`: state-dict key shapes |
| Grep | `results/review/GAUGE_TEST1P_MANIFEST.sha256` for selected run paths |
| Write / StrReplace | `replica_test1p/*.py`, `tests/test_replica_test1p.py`, `results/GAUGE_TEST1P_REPLICA_AMBIGUITIES.md` |
| Read | `replica_test1p/run.py`, `results/GAUGE_TEST1P_REPLICA_AMBIGUITIES.md`, `tests/test_replica_test1p.py` |
| Glob | `replica_test1p/**/*` |
| Shell | `pytest` on `tests/test_replica_test1p.py`, then `make check`, then `git add` of those paths and `git commit` |

No call reads `nsd/gauge.py`, `nsd/stage_a.py`, `nsd/permitted_loader.py`, `tests/test_gauge_test1p_stage_a.py`, or `results/GAUGE_TEST1P_STAGE_A_AMBIGUITIES.md`. The glob of `tests/test_*.py` can return that test’s filename. The log has no Read of it.

## Amendment 6 launch — 2026-10-03

[Replica ray repair](783f7eef-0612-4394-9ef9-84734d3d9a04) implemented the feasible-ray repair in `replica_test1p/search.py` and `tests/test_replica_test1p.py`. It did not commit. Stage A’s repair was already committed in `07bc9e9` before this launch. The instruction below is the Task prompt, without the transcript timestamp wrapper.

Beyond Amendment 6, the preregs, and the replication rule, the instruction told the replica to keep its existing scope: apply the repair to every restart it already trains, and do not add a gauge, an epsilon multiple, or a comparator. It also required the two synthetic tests named at the end. It restated the amendment’s ray, the existing hard check, the 40 midpoint bisections, the no-slack rule, and the frozen reward model as the primary-gauge reference. It did not describe a Stage A numeric choice. It did not specify parameter ordering, ξ normalization, Adam hyperparameters, selection tie-breaks, or what to do when a final iterate is non-finite.

### Launch instruction

```
You are the independent replicator for LIRALab gauge Test 1P. Repository: /Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1

Implement Amendment 6 in the existing replica only. Read results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md and follow it. You may also read the replica's own files under replica_test1p/ and tests/test_replica_test1p.py, plus the earlier documents those files already implement: results/GAUGE_TEST1_PREREG.md, results/GAUGE_TEST1_AMENDMENT_2026-09-30.md, results/GAUGE_TEST1P_PREREG.md, results/GAUGE_TEST1P_AMENDMENT_2026-09-30.md, results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md, results/GAUGE_TEST1P_AMENDMENT4_2026-10-01.md, and results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md.

Do not read, search, or open nsd/, tests/test_gauge_test1p_stage_a.py, tests/test_gauge_test1p_blinding.py, results/GAUGE_TEST1P_STAGE_A_AMBIGUITIES.md, results/review/FIX_LOG.md, results/gauge/, results/runs/gauge_test1p/, results/runs/gauge_test1p_replica/, carc/, or any outcome file (train.csv, eval.csv, causal_window.csv, reward_update_metrics.csv). Do not open results/STOC_TEACHER_RESULTS.md or results/GAUGE_TEST1P_RESULTS.md. Do not run the 42-run grid. Do not print a χ from a real Walker run.

Apply the amendment to every restart this replica already trains. Do not add a gauge, an epsilon multiple, or a comparator this replica does not already compute.

The rule, from the amendment: after the 400 Adam steps, if the final iterate passes the existing hard feasibility check, leave it unchanged. If it fails, replace it with the largest feasible point on the ray from the unperturbed reference through that final iterate, alpha in [0, 1], using 40 midpoint bisections. The reference is the frozen reward model for the primary gauge. Feasible on that ray means L0 − L ≤ epsilon times the multiple, with no slack. Then score that point. Selection on the fit archive is unchanged.

Add two tests in tests/test_replica_test1p.py:
- a synthetic case whose final iterate is infeasible and whose bisection lands on the boundary;
- a case whose feasible final iterate is left untouched.

Do not commit. Do not run git. When finished, report the files changed and the test command result.
```

### File access

| Call | Target |
| --- | --- |
| Read | `results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md` |
| Glob | `replica_test1p/**/*` |
| Read | `replica_test1p/search.py`, `compute.py`, `spec.py`, `model.py`, `run.py` |
| Read | `tests/test_replica_test1p.py` |
| Grep | `replica_test1p/` for the restart and likelihood fields |
| Grep | `results/GAUGE_TEST1*.md` for feasibility, bisection, slack, and ray |
| Read | `results/GAUGE_TEST1_PREREG.md`, lines 70–169 |
| Read | `results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md` |
| Shell | Two local float32 probes of the replica’s own ray helper |
| StrReplace | `replica_test1p/search.py` and `tests/test_replica_test1p.py` |
| Shell | `pytest` on the two new tests, then the whole replica test module |

The results grep uses the glob `GAUGE_TEST1*.md`. That glob includes `results/GAUGE_TEST1P_STAGE_A_AMBIGUITIES.md`, which the instruction forbade, and `results/review/GAUGE_TEST1P_RUN_LOG.md`. Both files contain lines matching `feasible` or `slack`. The transcript stores the call and not the returned lines, so this log does not claim which of those lines came back. There is no Read of `nsd/`, `tests/test_gauge_test1p_stage_a.py`, `results/review/FIX_LOG.md`, `results/gauge/`, or the copied run JSON.

## Amendment 7 launch — 2026-10-04

[S1 replica population](662e9898-c29d-40eb-b104-1fe64036f1d1) added the separate ten-task S1 pool in `replica_test1p/population.py`, `replica_test1p/run.py`, and `tests/test_replica_test1p.py`. It did not commit. The instruction below is the Task prompt, without the transcript timestamp wrapper.

Beyond Amendment 7, the instruction added `tests/test_replica_test1p.py` to the allowlist so the required tests had a file to edit. It restated the amendment’s task ids, seeds, experiment prefix, pool label, CLI, and output directory. It did not describe a Stage A numeric choice, parameter ordering, ξ normalization, or selection tie-breaks.

### Launch instruction

```
You are the independent replicator for LIRALab gauge Test 1P. Repository: /Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1

Implement Amendment 7 in the existing replica only. Read results/GAUGE_TEST1P_AMENDMENT7_2026-10-04.md and follow it.

Allowlist. You may read only these paths:
- replica_test1p/ (every file already in that package)
- tests/test_replica_test1p.py
- results/GAUGE_TEST1_PREREG.md
- results/GAUGE_TEST1P_PREREG.md
- results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md
- results/GAUGE_TEST1P_AMENDMENT4_2026-10-01.md
- results/GAUGE_TEST1P_AMENDMENT5_2026-10-02.md
- results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md
- results/GAUGE_TEST1P_AMENDMENT7_2026-10-04.md
- results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md
- results/review/GAUGE_TEST1P_S1_MANIFEST.sha256

Do not grep, glob, or search outside that list. Do not read nsd/, tests/test_gauge_test1p_stage_a.py, results/review/FIX_LOG.md, results/gauge/, results/runs/, carc/, or any outcome file. Do not open a file whose name is train.csv, eval.csv, causal_window.csv, or reward_update_metrics.csv. Do not run ssh, sbatch, or scancel. Do not run git. Do not commit. Do not compute χ on a real Walker run.

Add a 10-task S1 pool without changing the existing 42 tasks. Task indices 0 through 41, their seeds, and the default output directory results/runs/gauge_test1p_replica must stay as they are. S1 task ids are 0 through 9, seeds 21031 through 21040 in that order, experiment PEBBLE_nullspace_baserate_m0.2_fb1000, pool label s1. The command is python -m replica_test1p.run --task-id N --population s1 --device cpu --manifest PATH --repo PATH. With --population s1 absent, behavior is unchanged. With --population s1, the default output is results/runs/gauge_test1p_s1_replica/PEBBLE_nullspace_baserate_m0.2_fb1000_seed<seed>.json. The S1 procedure is the procedure this replica already runs, including the Amendment 6 feasible-ray repair. Do not add a gauge, an epsilon multiple, or a comparator.

Add tests in tests/test_replica_test1p.py proving the original 42 task indices, seeds, and default output paths are unchanged, and that S1 records go to results/runs/gauge_test1p_s1_replica. Run pytest tests/test_replica_test1p.py -q. Do not run the 42-run or 10-run grid.

When finished, report the files changed and the pytest result. Do not commit.
```

### File access

| Call | Target |
| --- | --- |
| Read | `results/GAUGE_TEST1P_AMENDMENT7_2026-10-04.md` |
| Glob | `replica_test1p/**/*` |
| Read | `replica_test1p/population.py`, `run.py`, `spec.py`, `__init__.py`, `verify.py` |
| Read | `tests/test_replica_test1p.py` |
| Read | `results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md` |
| Read | `results/review/GAUGE_TEST1P_S1_MANIFEST.sha256` |
| Grep | `replica_test1p/` and `tests/test_replica_test1p.py` |
| Grep and Read | `results/GAUGE_TEST1P_PREREG.md` |
| Glob | `**/avoid-ai-writing/**/SKILL.md` under `/Users/joshuaterranova/.cursor` |
| StrReplace | `replica_test1p/population.py`, `replica_test1p/run.py`, `tests/test_replica_test1p.py` |
| Shell | `pytest tests/test_replica_test1p.py -q` |

The skill glob is outside the allowlist. It searched a Cursor skills directory and did not open `nsd/`, Stage A tests, outcome files, or the primary run records. There is no Read of those paths.

## Score-archive σ launch — 2026-10-06

[Replica score-archive sigma](cd1e2d64-4c04-4989-ac03-25b056cd9618) added `sigma_v_reference` in `replica_test1p/compute.py` and a synthetic test in `tests/test_replica_test1p.py`. It did not commit and it did not run the 42 Walker archives. The instruction below is the Task prompt, without the transcript timestamp wrapper.

Beyond the prereg sentences quoted in the instruction, the prompt named the function `sigma_v_reference` and its arguments so the parent could call it. It did not describe a Stage A numeric choice, parameter ordering, or the sealed χ values.

### Launch instruction

```
You are the independent replicator for LIRALab gauge Test 1P. Repository: /Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1

Add one function to the existing replica. Do not change the 42-task population, the S1 population, the search, or the sealed output schema.

Allowlist. You may read only these paths:
- replica_test1p/ (every file already in that package)
- tests/test_replica_test1p.py
- results/GAUGE_TEST1_PREREG.md
- results/GAUGE_TEST1P_PREREG.md
- results/GAUGE_TEST1P_AMENDMENT3_2026-10-01.md
- results/GAUGE_TEST1P_AMENDMENT4_2026-10-01.md
- results/GAUGE_TEST1P_AMENDMENT5_2026-10-02.md
- results/GAUGE_TEST1P_AMENDMENT6_2026-10-03.md
- results/GAUGE_TEST1P_AMENDMENT7_2026-10-04.md
- results/GAUGE_TEST1P_REPLICATION_RULE_2026-10-01.md
- results/review/GAUGE_TEST1P_MANIFEST.sha256
- results/review/GAUGE_TEST1P_S1_MANIFEST.sha256

Do not grep, glob, or search outside that list. Do not read nsd/, tests/test_gauge_test1p_stage_a.py, results/gauge/test1p_stage_a.json, results/gauge/test1p_stage_a_replica.json, results/runs/, carc/, or any outcome file. Do not open a file whose name is train.csv, eval.csv, causal_window.csv, or reward_update_metrics.csv. Do not run ssh, sbatch, or scancel. Do not run git. Do not commit. Do not compute χ on a real Walker run. Do not run the 42-run grid.

The quantity is σ(v(r̂)) on the score archive, as Test 1 defines it and Test 1P reuses it. Quote from results/GAUGE_TEST1_PREREG.md: "Episode return on an archive is the sum of per-step r over that episode’s rows in sa_flat. Let v(r) be the vector of those sums." "Population standard deviation: σ(v) = sqrt( mean( (v − mean v)² ) ), divide by n, not n−1." "Reference reward r̂ is the mean of the three frozen members’ per-step outputs." The score archive is archive_190000.npz. This function does not run Adam, does not search, and does not return a χ.

Add a public function sigma_v_reference in replica_test1p that takes the three frozen state dicts and the score archive’s sa_flat, episode_starts, and episode_lengths, on a given torch device, and returns that scalar as a Python float. Use the replica’s existing ensemble-mean reward and episode-sum code. Do not read r_flat, targets, or r_seg arrays.

Add a synthetic test in tests/test_replica_test1p.py where the episode sums are known and the returned value equals sqrt(mean((v - mean v)^2)), dividing by n. A constant episode-return vector returns 0. Run pytest tests/test_replica_test1p.py -q.

When finished, report the function signature, the files changed, and the pytest result. Do not commit.
```

### File access

| Call | Target |
| --- | --- |
| Glob | `replica_test1p/**/*` |
| Read | `replica_test1p/__init__.py`, `compute.py`, `model.py`, `search.py` |
| Read | `tests/test_replica_test1p.py` |
| Grep | `replica_test1p/` |
| Grep and Read | `results/GAUGE_TEST1_PREREG.md` |
| Grep | `results/GAUGE_TEST1P_PREREG.md`, Amendment 7, and the replication rule |
| Grep | `results/GAUGE_TEST1P*.md` for the σ definition |
| StrReplace | `replica_test1p/compute.py` and `tests/test_replica_test1p.py` |
| Shell | `pytest tests/test_replica_test1p.py -q` |

The results grep uses the glob `GAUGE_TEST1P*.md`. That glob includes `results/review/GAUGE_TEST1P_RUN_LOG.md`, which contains the sentence that Stage A’s random-member magnitude clause holds on all 42 runs and that the replica JSON does not store σ. The transcript stores the call and not the returned lines. There is no Read of `nsd/`, `results/gauge/test1p_stage_a.json`, or a Stage A record.
