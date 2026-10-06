# Replica σ(v(r̂)) — 2026-10-06

The sealed replica aggregate in `a3ee87e` stores random-member χ_mag and does not store σ(v(r̂)). The random-member control is χ_mag < 0.10 · σ(v(r̂)) on the score archive, and the replication rule scores that clause on each implementation. Without σ, the replica clause could not be scored.

`sigma_v_reference` in `replica_test1p/compute.py` (commit `168eac8`) computes that scalar from the frozen ensemble and `archive_190000.npz` only: episode sums of the three-member mean reward, then the population standard deviation, dividing by n. It was run on CPU for the 42 primary-table runs after each input hash matched `results/review/GAUGE_TEST1P_MANIFEST.sha256`. The values are in `results/gauge/test1p_stage_a_replica_sigma.json`. The sealed aggregate was not rewritten.

No outcome file was opened. The new file contains no χ. No threshold, selection rule, or pass rule was changed.

The process imported torch 2.14.0, numpy 1.26.4, and scipy 1.14.1. This function does not call SciPy. The CARC pin remains scipy 1.17.1.

With those σ values, random-member χ_mag < 0.10 · σ(v(r̂)) holds on all 42 replica runs. The same clause holds on all 42 Stage A runs. The two booleans agree on every run.
