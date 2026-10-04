# Test 1P CPU array jobs

Both scripts are partition `main`, 42 tasks, no GPU. Test 1 pins χ to CPU with torch 2.14.0, numpy 1.26.4, and scipy 1.17.1, and it says no CUDA. That pin wins over the earlier P100 instruction.

The local timing run was one complete Stage A invocation on this Mac (14 cores, 24 GiB). Wall clock was 11697.675 s. The printed means were 158.893 s per primary restart (64 restarts) and 7.899 s per secondary restart (192 restarts). A sample at 2 h 36 min showed the process at 465.8% CPU and 1.831 GiB RSS. It did not take the other cores, so requesting more than about five cores is not treated as a speedup.

CARC asks for 8 cores and 10G. Eight is the measured concurrency rounded up, with a small margin. Ten gigabytes is five times the sampled RSS, rounded up to the next gibibyte. The time limit is the wall clock times 2.5, which is 29244.188 s, rounded up to the next minute: 08:08:00. Because 8 cores is already above the concurrency the benchmark actually used, that limit is not divided by 8/4.66.

Each task creates `${CARC_PROJECT_ROOT}/${CARC_NETID}/envs/gauge-test1p-pin` if it is missing, under a lock, and asserts the three versions before compute. A mismatch exits 94. The JSON records the versions the process imported. `torch.use_deterministic_algorithms(True)` is set in that check and again when the runner configures CPU. The first task needs a node that can reach pip. If a half-built environment is left behind, remove that directory before resubmitting; a python binary with the wrong packages exits 94 and does not reinstall.

The local benchmark imported scipy 1.14.1. The lock is scipy 1.17.1, and the jobs install the lock. χ does not call SciPy. The Kendall comparison against SciPy is a unit test, not part of the score.

The Amendment 6 smoke on oracle seed 12345 finished in 10993.607 s on this Mac, with primary-restart mean 147.580 s and secondary-restart mean 8.024 s. It imported the same scipy 1.14.1. Both arrays are 48:00:00. That limit is the locked post-repair budget, not a new 2.5× resize of this wall clock.
