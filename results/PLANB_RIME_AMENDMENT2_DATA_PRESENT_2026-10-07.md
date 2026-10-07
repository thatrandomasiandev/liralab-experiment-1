# Amendment 2 to the Plan B pre-registration: data-present declaration

**Date:** 2026-10-07
**Parents, locked and not edited:** `results/PLANB_RIME_PREREG.md` and
`results/PLANB_RIME_AMENDMENT1_REPLICATION_2026-10-07.md`
**Scope:** Repository integrity declaration only.

This amendment changes no hypothesis, arm, seed, endpoint, threshold, test,
ordering rule, blinding rule, replication rule, eligibility rule, or verdict.
It records the data-presence state required by the repository preregistration
linter after the blinded Stage A inputs were copied locally.

## Data-present declaration

The data existed on CARC before
`results/PLANB_RIME_AMENDMENT1_REPLICATION_2026-10-07.md` was committed. At
that time, the Stage A inputs had not been copied to this Mac and had not been
read by the amendment author.

Who could have seen what: Josh had access to the CARC run directories. The
only known opening of a Plan B output before the replication amendment is the
three arm-B seed-21154 mid-training log lines recorded verbatim in
`results/review/PLANB_BLINDING_LOG.md`. No other Plan B log or outcome-file
opening is known. The Stage A author did not open those lines in this session.

The forbidden outcome files remain `train.csv`, `eval.csv`,
`causal_window.csv`, and `reward_update_metrics.csv`. Stage A is also
forbidden from reading archive `r_flat` or `targets`, validation `val_r_seg*`,
or any preference-buffer key except those explicitly permitted by Plan B §7.
The `r_seg1` and `r_seg2` train-buffer arrays were read only as inputs to
`nsd.memorization.flipped_label_reproduction`; no other statistic of those
arrays was computed, printed, logged, or summarized.

The lock manifest is
`results/review/PLANB_STAGE_A_MANIFEST.sha256`. It contains the SHA-256 digest
of every copied Plan B Stage A input and every eligible local H1/S1 Stage A
input, including every available `versions.json`.

The Stage A record was committed before this declaration because `make check`
is the operation that exposed the linter's missing support for blinded input
copies whose `versions.json` omits an explicit `start` field and whose
`train.csv` is intentionally absent. This declaration repairs repository
provenance only. It does not reopen or alter the sealed Stage A record.

## Ready / Not evidence / To claim

1. **Ready:** the copied-input presence and blinding state are explicit and
   tied to a committed SHA-256 manifest.
2. **Not evidence yet:** no Plan B outcome, Stage B statistic, or verdict.
3. **To claim a finding:** run Stage B only after the sealed Stage A commit,
   then apply the unchanged pre-registration and independent-replication rule.
