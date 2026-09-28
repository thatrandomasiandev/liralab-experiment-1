# Answer: what differs before 12348 vs 20011 diverge?

Postdoc ask: same held-out accuracy, different returns. What differs before the cliff, and why can two "accurate" RMs yield opposite RL outcomes?

Suggested factors: on-policy accuracy, reward-error distribution, proxy/true alignment, visitation, replay-buffer composition.

---

## Draft reply (send this)

I focused on the 12348 vs 20011 pair rather than expanding the sweep. Both are ε=0.2 Walker / PEBBLE / 500k; only seed differs. Feedback ends at step 190k and the RM freezes after that; smoothed true returns split around ~222k. So I treated 190k as the pre-divergence checkpoint: logged preference accuracies plus an offline rollout of each freeze actor/RM (20 episodes), including cross-scoring both RMs on the same trajectories. Preference buffers weren't saved, so buffer composition is still missing.

At freeze, preference accuracy still doesn't separate them. Held-out is 0.597 vs 0.598, on-policy preference accuracy 0.656 vs 0.646, train stays ~0.97-0.98 either way. The policies aren't dead yet either: offline mean true return is still ~383 vs ~341. What already differs is continuous proxy-true alignment. On freeze rollouts with each run's own RM, episode-level Σˆr↔Σr Pearson is -0.91 for fail vs +0.50 for ok (per-step is weaker, 0.03 vs 0.18; absolute MAE is close, 0.33 vs 0.28). So fail isn't mainly "bigger errors"; its frozen RM already anti-ranks episode returns. Score the same (s,a) stream with both RMs and they barely agree with each other (pred corr ~0), even though held-out matched. Fixed-ref in the logs points the same way (0.637 vs 0.725 at freeze; fail drifts worse over updates, ok improves). Visitation looks similar at freeze (height ~0.75 vs ~0.71; cross-policy state distance in the same ballpark as self-distance), so this looks more like similar visits scored differently than already different worlds.

After freeze that split gets amplified: fail's proxy climbs while true collapses (post-divergence corr ~-0.40); ok keeps proxy and true rising together (~+0.95). My read is that preference accuracy is too coarse for what SAC actually climbs. Two RMs can sit at ~60% held-out and still induce nearly opposite scalar reward fields; once feedback ends, SAC has ~310k steps to compound whichever direction that field points. That's why two similarly "accurate" RMs can produce opposite RL outcomes here. The open holes are earlier checkpoints (when anti-alignment shows up), buffer dumps, and whether other surviving ε=0.2 seeds look like 20011 on episode-level ˆr↔r at freeze.


---

## Supporting detail (for us)

Artifacts under `results/`: `probe_freeze_pair.py`, `pair_freeze_probe_summary.json`, `pair_12348_vs_20011_summary.json`, `analyze_pair_12348_vs_20011.py`, plus figures `pair_freeze_probe_overview.png`, `pair_12348_vs_20011_overview.png`, `_factors.png`, `_windows.png`.

Factor checklist in prose: on-policy preference accuracy was measured and does not separate at freeze. Reward-error absolute MAE is similar-ish; ranking/alignment is not. Proxy/true alignment is the main separator (episode correlation −0.91 vs +0.50). Visitation is weak at freeze. Replay-buffer composition is unavailable because buffers were not saved.

Caveats: one fail vs one success, so this is a pair mechanism, not a population claim. Episode-level correlation uses 20 eval episodes, so the sign is strong and the exact −0.91 is noisy. Offline dm_control rollouts match training obs flattening but are not bit-identical to the CARC wrapper stack. Ensemble disagreement was slightly higher for ok (0.096 vs 0.065), so uncertainty alone does not explain fail.
