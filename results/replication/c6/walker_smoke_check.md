# Walker smoke κ check

**Committed smoke CSVs** (git `results/raw/.../PEBBLE_causal_smoke_.../`):

Headers on `reward_update_metrics.csv`:

`step,window_id,reward_update_count,total_feedback,labeled_feedback,train_fit_acc,acc_train,acc_heldout,acc_onpolicy,acc_fixed_ref`

No `kappa`, `kappa_mean`, `rho`, Fisher, or null-space columns. No `BPref/exp/.../smoke...` nullspace primary dump is committed.

**Verdict:** Walker smoke κ / κ_abs / κ_gated reimplementation **not feasible** from committed inputs alone (definitions in `NULLSPACE_PHASE1_PREREG.md` require archive npz + RM checkpoints, not present in smoke CSV headers).
