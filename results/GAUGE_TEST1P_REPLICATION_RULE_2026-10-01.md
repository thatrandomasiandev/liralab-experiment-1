# Test 1P replication rule — 2026-10-01

This tightens the lock. It loosens nothing in `results/GAUGE_TEST1_PREREG.md`, `results/GAUGE_TEST1_AMENDMENT_2026-09-30.md`, `results/GAUGE_TEST1P_PREREG.md`, or `results/GAUGE_TEST1P_AMENDMENT_2026-09-30.md`.

The Test 1 software pin already says:

> Bit identity of a 400-step Adam path across two machines is not claimed even at `torch==2.14.0`. The seeds, surrogates, feasibility rule, and selection rule are claimed. If two implementations disagree on the Kendall fixture, neither number is reportable.

The same disclaimer covers two implementations on one machine. A replication is not required to match bit for bit.

The Test 1P verdict is reportable only if an independent replicator, computing χ blind in the same way, reaches the same outcome on each clause once Stage B scores both sets. Each co-primary passes or it does not. Each control holds or it does not. The two sets are scored separately. Agreement is agreement of those clause outcomes, not of the underlying floats.

If the two sets differ on any clause, the verdict is `implementation-sensitive`, and both sets of numbers are reported. Neither set is dropped, and neither set is averaged into a pass.
