# Checkpoint timing readout (ε=0.2)

**Question:** Does episode-level proxy↔true anti-alignment at earlier saved checkpoints precede true-return deterioration consistently?

**Protocol:** For seeds 12348 / 20011 / 20012, every RM-update checkpoint (10k–190k), offline Walker rollouts (N=30, actor mean actions) with frozen actor+RM; episode Pearson Σˆr↔Σr. Plus: log rolling-40 corr at the same steps; collapse = first step ≥150k with roll20 true mean < 100.

## Result (diagnostic)

| Seed | Collapse | First log roll_corr < 0 after 100k | Log anti-align precedes collapse? | First offline ckpt ep_pearson < 0 |
|------|----------|--------------------------------------|------------------------------------|-----------------------------------|
| 12348 fail | ~229k | ~123k | **yes** (~106k gap) | **none** (stays ≥0 through 190k) |
| 20011 ok | none | none (frac neg after 100k = 0) | n/a | none |
| 20012 ok | none | none | n/a | 10k only (early noise; then positive) |

Fail offline probe at 190k: ep_pearson **+0.42** (this run), mean true still **~414**. Logs at 130k already **−0.32**; frac negative windows after 100k = **0.78**.

## What this shows

1. **On-policy logs:** anti-alignment **does** precede collapse on the failing seed and is absent after 100k on survivors. That is the consistent timing signal.
2. **Offline checkpoint Pearson (N=30):** does **not** recover a clean “goes negative before collapse” pattern for fail. Sign at freeze is also unstable across probes (earlier 20-ep freeze probe had −0.91; this 30-ep run has +0.42).
3. **Why the gap (hypothesis):** training-log corr uses the on-policy episode stream SAC is climbing; offline probes use fresh eval seeds and mean actions. Short-N episode Pearson is a noisy ranking statistic. Do not hang the precedes claim on offline sign alone.

## Artifacts

- `probe_checkpoint_timing.py`
- `pair_checkpoint_timing.json`
- `figures/pair_checkpoint_timing.png`
- Prior log-only: `pair_followup_log_timeline.json`
