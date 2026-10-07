# Erratum to Plan B pre-registration: H2 status and H_H pool

**Date:** 2026-10-06  
**Parent, locked and not edited:** `results/PLANB_RIME_PREREG.md`  
**Scope:** H2 block only, seeds 21084-21088, in the H_H pool of Plan B §4.  
**Blinding:** This erratum is written before any H_H outcome file is opened for Plan B Stage B.

---

## False sentence and correction

In `results/PLANB_RIME_PREREG.md` §4, the H_H pool table says, in the H2 eligibility cell:

> The block is reserved and was not submitted when this file was written.

That sentence is false. The corrected fact, from Josh's CARC commands on 2026-10-06, is that H2 had already run and completed on CARC three days earlier. The submission itself was not recorded in the repository, and the repository still showed the last H2 state as `bfa60bd` ("Prepare held-out H2 job (seeds 21084-21088); mark CARC empty-check pending.").

This erratum does not edit the committed pre-registration. It corrects the record and fixes how H2 is treated for the Plan B H_H pool.

---

## Dated facts

1. **Source: Josh's CARC commands on 2026-10-06.** The empty-check for seeds 21084-21088 found all five H2 run directories under `BPref/exp/walker_walk/H1024_L2_lr0.0005/teacher_b-1_g1_m0.2_s0_e0/label_smooth_0.0/schedule_0/`, named `PEBBLE_nullspace_heldout_h2_m0.2_..._seed<seed>`. H2 was not resubmitted.

2. **Source: Josh's CARC commands on 2026-10-06.** `sacct -u jjt_373 --name=pebble_nullspace_h2` showed job `12616246`, array `0-4`. All five tasks started `2026-10-03T00:41:25` and completed with exit `0:0`. End times were `_0` `03:43:25`, `_1` `03:51:44`, `_2` `03:39:14`, `_3` `03:41:09`, `_4` `03:42:34`. Elapsed times were `03:02:00`, `03:10:19`, `02:57:49`, `02:59:44`, and `03:01:09`.

3. **Source: Josh's CARC commands on 2026-10-06.** A names-only listing (`ls -l`: names, sizes, and mtimes; no file opened) showed each of the five directories contains `actor_500000.pt`, `critic_500000.pt`, `critic_target_500000.pt`, `reward_model_500000_{0,1,2}.pt`, `train.csv` of 138,000-138,403 bytes, `eval.csv`, `causal_window.csv`, `reward_update_metrics.csv`, `versions.json`, `train_PEBBLE.log`, `checkpoints/`, and `tb/`. The `reward_update_metrics.csv` files were last written `01:51-01:56`, at the freeze. The directories were last modified `2026-10-03 03:33-03:51`. The runs are complete.

4. **Source: Josh's CARC commands on 2026-10-06, plus repository check in this erratum.** The job ID follows `12616190`, the Stage A task-35 rerun from 2026-10-02. Josh submitted H2 around 2026-10-02. The submission was never recorded in the repo; `git show bfa60bd` shows the last H2 commit as `bfa60bd541fd97dc7a26511793503b8efc92346e`, "Prepare held-out H2 job (seeds 21084-21088); mark CARC empty-check pending."

5. **Source: Josh's statement on 2026-10-06.** Josh's statement, verbatim: "I don't remember whether I looked at any H2 log or file."

6. **Source: Josh's CARC commands and decision record on 2026-10-06.** The decision rule, fixed by Josh and Claude before the access-time evidence was examined, was: H2 enters the H_H pool only if (a) the CARC filesystem holding the runs records reads, and (b) for every H2 `train.csv`, `eval.csv`, `causal_window.csv`, `reward_update_metrics.csv`, and `nullspace-h2-12616246_*` log, the last-access time is no more than 10 minutes after its last-modification time. Otherwise H2 is excluded for this pre-registration and is not added later.

7. **Source: Josh's CARC commands on 2026-10-06.** Access-time evidence was collected by `stat` only, with no H2 file opened. The mount options were `rw,relatime,vers=3` on NFS. For all 20 H2 outcome files and all 10 logs, last-access time equaled last-modification time exactly, with times in the range `2026-10-03 00:42:06` to `03:51:43 -0700`.

8. **Source: Josh's CARC commands on 2026-10-06.** Positive control: an already-opened Stoc Mistake file, seed 21051 `eval.csv`, was read with `cat` and re-statted. Its access time stayed at `2026-09-28 21:39:36.267258015 -0700`, equal to its modification time. The same file was also read by the 2026-09-29 tar copy of the Walker runs to the Mac, again without its access time changing. The CARC filesystem therefore does not record reads, so condition (a) fails and the H2 access times carry no information.

9. **Source: Josh's CARC commands and decision record on 2026-10-06.** Outcome of the rule: H2 is excluded from the H_H pool for this pre-registration. It is not added later, whatever its contents.

---

## Local names-only check on this Mac

This erratum also ran a local names-only directory search under `BPref/exp` to confirm whether any H2 run directory exists on this Mac. The command did not open any file inside a run directory.

```bash
python3 - <<'PY'
from pathlib import Path
root = Path('BPref/exp')
pattern = 'PEBBLE_nullspace_heldout_h2_*'
if not root.exists():
    print('BPref/exp does not exist on this Mac')
else:
    matches = sorted(p for p in root.rglob(pattern) if p.is_dir())
    if matches:
        for p in matches:
            print(p.as_posix())
    else:
        print('NO MATCHES')
PY
```

Result:

```text
NO MATCHES
```

---

## Decision for Plan B H_H

The unchanged H2 entry rule in `results/PLANB_RIME_PREREG.md` §4 is:

> Included only if those runs are already complete, and their outcome files are still unopened, when the first outcome file of this pool is opened. Otherwise absent, and not added later.

The runs are complete, but unopened status cannot be established. Josh does not remember whether he looked at any H2 log or file, and the positive control shows that access times on `/project2` are not recorded in a way that can verify reads. Therefore the decision rule fixed on 2026-10-06 applies: H2 is excluded from this pre-registration and is not added later.

This changes no statistic, threshold, or other pool member. It was decided before any H_H outcome was opened. Excluding H2 is the reading less favorable to confirming H_H in power only: it can reduce the number of complete runs available to the H_H test, but it cannot bias the H_H estimate by selectively including a possibly seen block.

---

## Effect on the H_H pool

The Plan B H_H pool is now:

- Arm A, seeds 21104-21153, every complete run.
- H1, seeds 21081-21083, under its own §4 condition that outcomes stay closed until Stage B.
- S1, seeds 21031-21040, only under its own §4 condition that both Amendment 5 S1 Stage A χ records are already committed before any S1 outcome file is opened.

H2, seeds 21084-21088, contributes nothing. The 4-and-4 event minimum is unchanged.

---

## Provenance note

The code version H2 ran is not recorded in the repo. The repository-side H2 job file is unchanged since `bfa60bd`; `git show bfa60bd` shows that commit added `carc/jobs/nullspace_heldout_h2_walker.job`, `carc/jobs/specs/nullspace_heldout_h2_walker.yaml`, and the registry entries marking the block as empty-check pending. Because H2 is excluded from H_H, the missing code-version record no longer matters for the Plan B H_H test.

H2 must not be used in any later confirmatory test without a new pre-registration that treats it as possibly seen.

---

## Why the error happened

The pre-registration author recorded the repository's state, `bfa60bd` with "empty-check pending", without a CARC check. The actual submission was never recorded in the repository on the same day. The repository record and the CARC state diverged, and the Plan B pre-registration inherited the repository state as if it were the CARC state.

---

## Ready / Not evidence / To claim

1. **Ready:** H2's submission/completion status is corrected; the exclusion rule is fixed; H2 is excluded from Plan B H_H and cannot be added later under this pre-registration.
2. **Not evidence yet:** any H2 outcome, any Plan B outcome, and any H_H statistic. No H2 file was opened for this erratum.
3. **To claim a finding:** run Plan B Stage A and Stage B with Arm A, eligible H1, and eligible S1 only; apply the unchanged H_H thresholds and 4-and-4 event minimum.
