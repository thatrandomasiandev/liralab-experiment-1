# C6 Q10 κ_gated resolution (foundation-2)

**Date:** 2026-09-29  
**Solver:** `nsd.bt.fit_bt_exact` with ‖∇‖ < 1e−8 (asserted on primary fits).  
**Inputs:** `nsd/toy/configs/c6_q10.yaml` → per-seed records at `/Users/joshuaterranova/Desktop/Coding Projects/LIRALab Experiment 1/results/replication/c6_f2/runs/c6_q10_per_seed.npz`.  
**Definitions:** unchanged from C5_PLAN / C6_AUDIT_PLAN / Phase-1 prereg (ratio / abs / gated).

## Numbers

| Metric | C6 claimed | Prior replicator | This library | Fresh from records |
|--------|------------|------------------|--------------|--------------------|
| κ AUROC | 0.10375 | 0.157 | 0.277 | 0.277 |
| κ_abs AUROC | 0.99875 | 0.990 | 0.953 | 0.953 |
| κ_gated AUROC | 0.945 | 0.528 | 0.525 | 0.525 |

Gate-rule recompute mismatches on stored rounds: **0** / 2880.

## Verdict

**Resolution tag:** `c6_claim_not_reproduced`

Library κ_gated AUROC=0.525 matches prior replicator (~0.528); C6 claimed 0.945 does not reproduce under grad_tol=1e-8 + written gating. C6 Q10 PASS remains not established.

Pre-registered definitions were **not** changed.
