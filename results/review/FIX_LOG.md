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
| F5 | no fix: cross-time cuts ≤11% where windowed drifts | Equal-q random/archive cross pairs do not span enough corrective signal under soft BT + gradual η in high-d (C4 Q5 table) | C5 Q8: oldest_cross / contrast_cross; Q9: checked_reward / ensemble_LCB pessimism | pending C5 | open |
| F6 | κ non-specific: no-drift p95 = 1.0 | κ is a ratio; when wᵀm≈0 under no-drift (or exact-null), κ→1 regardless of true drift risk | C5 Q10: κ_abs (scale-normalized) and κ_gated (require wᵀm > 2 SE) | pending C5 | open |

## Iteration log (C5)

### C5 runtime iter0 — 2026-09-28
Killed first sim_c5.py after ~28min wall / 300min CPU with zero flushed output: full-buffer BT-MLE + 5× ensemble every round at T=48 was intractable.
**Fix (not criterion):** truncate fit to last MAX_FIT=400 pairs; skip ensemble unless needed; flush prints. Re-run.
| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F4/Q5 | no (β,d) eligible; cut_ratio≈0.93–0.99 | High-d archive polluted with on-policy drifted φ; cross pairs lose clean–current span; fixed_cross barely helps | Freeze archive to initial clean-only samples; raise N_pairs_HD=100, N_ROUNDS_HD=12 (criteria unchanged) | pending re-run | in progress |
### Iter 2 (Q5/Q6) — 2026-09-28
| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F4/Q5 | still no eligible after iter2 (best cut 0.89) | High-d soft BT: q=0.3 fixed_cross cannot halve regret whenever windowed drifts — structural, not archive bug | Stop Q5 (2/2 iters). Method rec → fixed cross-time without κ gate | **FAIL** | closed |
| F2/Q6 | lead_κpred CI touches 0 from below (−0.05 / −0.025) | κ_pred co-moves with regret; β=∞ κ*=1 blocks realized κ | Stop Q6 (2/2). κ_pred not ready as Walker trigger | **FAIL** | closed |
| F3/Q7 | — | — | MLP features recreate Mistake drift | **PASS descriptive** (mlp±) | closed |
