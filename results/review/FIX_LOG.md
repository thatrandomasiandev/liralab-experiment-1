# FIX_LOG — theory toy development loop

**Rules:** failure → diagnosed cause → targeted fix → test vs simplest alternative.  
≤2 fix iterations per question. Never loosen a pass criterion.  
Do not edit committed `*PREREG*` / `*AMENDMENT*` / `C3_PLAN.md` criteria.

| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F1 | steer ≈ cross_random (O9 / C3) | Cross-time Δφ already spans the drift direction by construction; scoring \|⟨Δφ,Um⟩\| adds little vs uniform archive–current pairs | Reframe C3 method to cross-time (not steer); Q5 tests *when* to spend cross budget (κ trigger), not steer scoring | Prior: NO_SEPARATION at d=8/32/128 | open (reframed) |
| F2 | no κ lead (H2 FAIL) | Abrupt + gradual η-blend: κ and regret cross thresholds in the same round (harm and null growth coupled) | Q6: (a) κ_pred on next-step feature change; (b) delayed-harm variant (L from Exp1 106k anti-align gap) | pending C4 | open |
| F3 | no drift under Mistake/Equal (H1; O36) | Hard labels stay informative on residual clean–quirk pairs; BT soft labels are near coin-flips on small margins | Q7: Walker-like ingredients (MLP features, PEBBLE relabel, off-policy replay) under Mistake | pending C4 | open |
| F4 | H3 invalid (O39) | Chosen β=0.25 so noisy that fixed_cross also fails (regret≈0.22≈windowed); κ*=0.5 never crossed in high-d | Q5: select β where windowed drifts AND fixed_cross cuts regret ≥50%; calibrate κ* from β=∞ percentiles | pending C4 | open |

## Iteration log

### Iter 1 (Q5/Q6) — 2026-09-28
| ID | Failure | Cause | Fix | Dev result | Status |
|----|---------|-------|-----|------------|--------|
| F4/Q5 | no (β,d) eligible; cut_ratio≈0.93–0.99 | High-d archive polluted with on-policy drifted φ; cross pairs lose clean–current span; fixed_cross barely helps | Freeze archive to initial clean-only samples; raise N_pairs_HD=100, N_ROUNDS_HD=12 (criteria unchanged) | pending re-run | in progress |
| F2/Q6 | κ*=1.0 from β=∞; lead_κ nan; lead_κpred=−1 | Exact-null κ≡1 on m∥e₂ under no-drift → 95th pct=1; trigger never informative; κ_pred fires after regret | Calibrate κ on ‖m‖>ε gated κ_along(m_cur); treat non-finite/‖m‖ small as 0 in no-drift pool | pending re-run | in progress |
