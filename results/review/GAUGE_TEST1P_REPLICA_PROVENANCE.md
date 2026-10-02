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
