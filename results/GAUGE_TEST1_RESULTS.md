# Gauge Test 1

Verdict: **VOID**.

`results/GAUGE_TEST1_PREREG.md` section (d) voids Test 1 unless a committed Phase 1 analysis states that seed 12348 collapses on the re-run. The analysis in `results/NULLSPACE_PHASE1_RESULTS.md`, gate commit `1cab121`, states the opposite:

> Seed 12348 does not collapse. The train.csv collapse step is none, and the causal_window.csv collapse step is none. The late roll-20 minimum is 309.6448218254098, and no episode at or after 150 000 has roll-20 below 100.

No χ is computed.
