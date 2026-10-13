# Protocol audit: Stoc Mistake versus Plan B control

**Status:** REPORT-ONLY / POST-HOC. This audit does not change a verdict, amend a
pre-registration, or edit `paper/main_v2.tex`.

**Question.** Under Walker Mistake \(\varepsilon=0.2\), why did the opened Stoc
Mistake pool have 2 E2 events in 10 runs while Plan B arm A had 0 in 50 and the
opened H1 + S1 pools had 0 in 13? Is there a protocol, source, hardware, or
analysis difference that can explain the gap, or can sampling variation account
for it?

**Conclusion form (c): cannot tell.** No known training-configuration difference
between Stoc Mistake and Plan B arm A plausibly explains the gap. The only
declared training-setting difference is that Plan B arm A passes `rime=false`;
the added RIME code is guarded, and the committed CPU differential found the
false path identical on its 6,000-step probe. That probe did not cover the
production P100/CUDA path, Mistake \(\varepsilon=0.2\), 500,000 steps, or the
exact Stoc source snapshot. The Stoc runs also lack a recorded source hash,
node, CUDA version, and driver. Those omissions prevent a clean "no difference
found" conclusion.

The observed count gap is not large-p under an identical-rate null. The
post-hoc exact Fisher \(p\)-values are 0.0254237 for 2/10 versus 0/50 and
0.0171233 for 2/10 versus 0/63, one- or two-sided in these boundary tables. If
the common rate is fixed to the pooled estimate \(2/73\), the binomial
probability of at least two events in ten is 0.0291818. These calculations make
the gap worth auditing; because they were selected after the outcomes and the
source/hardware reconstruction is incomplete, they do not identify either a
protocol cause or a stable rate difference.

## Blinding boundary and evidence

Only the opened Stoc arms, Plan B arms A and B, H1, and S1 were inspected. No S2
or H2 run directory or outcome file was opened.

Source labels used in the configuration table:

- **JS:** Stoc job/spec at `054b37e85ad7937d263451b36f0f44faccef792ea`
  and job 12455001 recorded by `802023c441e54a725d741af0a48b6c367dffa55a`.
- **JH:** H1 fresh-seed job at
  `ef102cabd038db64c676b9f19de6b618b590d9a1`; job 12455000 in the registry.
- **J1:** S1/S2 job/spec at
  `4d5ba5874956a298cd3937832e018f0c9e722ead`; only the allowed S1 branch,
  tasks 0–9 and seeds 21031–21040, is used here.
- **JP:** Plan B jobs/specs added in
  `09ce1d3ddf57fa65bfac524eb3a147370eacba6d`, locked in
  `8bae21f47aee820cfdc67ebee58f87a1de42ca17`, and recorded as submitted in
  `4469b0e0955638aade2253e43c1c48a7aa025f17`.
- **D0 / DR:** pre-RIME defaults at JS and RIME-capable defaults at
  `c0d430debce29754140cad86765615974f75e028`, respectively.
- **P:** committed run paths in `results/stoc_teacher_measured.json`,
  `results/planb/planb_stage_a.json`, and
  `results/planb/planb_stage_b_scores.json`.
- **V:** copied `versions.json` content retained in the committed Stage A
  records. "Unknown" means the field is not recoverable from committed evidence.

Every **Δ** cell differs from at least one other pool. A value without **Δ** is
the same across all five pools on the available evidence. "Not passed" is not
silently treated as equal to a recorded value.

## Configuration reconstruction

| Parameter | Stoc Mistake | Plan B A | Plan B B | H1 | S1 |
|---|---|---|---|---|---|
| Experiment / seeds | **Δ** `PEBBLE_nullspace_stoc_mistake_m0.2_fb1000`, 21051–21060 (JS, P) | **Δ** `PEBBLE_planb_control_m0.2_fb1000`, 21104–21153 (JP, P) | **Δ** `PEBBLE_rime_walker_m0.2_fb1000`, 21154–21203 (JP, P) | **Δ** `PEBBLE_nullspace_heldout_h1_m0.2`, 21081–21083 (JH, P) | **Δ** `PEBBLE_nullspace_baserate_m0.2_fb1000`, 21031–21040 (J1, P) |
| Environment / device | `walker_walk` / `cuda` (job) | same | same | same | same |
| `feed_type` | 0 (JS) | 0 (JP) | 0 (JP) | 0 (JH) | 0 (J1) |
| `teacher_beta`, `teacher_gamma` | -1, 1 (JS) | -1, 1 (JP) | -1, 1 (JP) | -1, 1 (JH) | -1, 1 (J1) |
| `teacher_eps_mistake`, skip, equal | 0.2, 0, 0 (JS) | same (JP) | same (JP) | same (JH) | same on S1 branch (J1) |
| `teacher_mode` / `target_acc` | `default` / 0.8, explicit; target is inert in default mode (JS) | `default` / 0.8 from DR (JP does not override) | same | `default` / 0.8 from D0 (JH does not override) | `default` / 0.8 from D0 (J1 does not override) |
| `num_seed_steps` | 1,000 (D0; P run name) | same (DR; P) | same | same | same |
| `num_unsup_steps` | 9,000 (JS) | same (JP) | same (JP) | same (JH) | same (J1) |
| `num_train_steps` | 500,000 (JS) | same (JP) | same (JP) | same (JH) | same (J1) |
| `num_interact` | 20,000 (JS) | same (JP) | same (JP) | same (JH) | same (J1) |
| `max_feedback` | 1,000 (JS) | same (JP) | same (JP) | same (JH) | same on S1 branch (J1) |
| Segment length | 50 (D0; P run name) | same (DR; P) | same | same | same |
| Reward LR / batch / updates | 0.0003 / 100 / 50 (job plus D0; P) | same (JP, DR, P) | same | same | same |
| Ensemble size | 3 (D0; P run name) | same (DR; P) | same | same | same |
| `large_batch`, label margin, reward schedule | 10, 0.0, 0 (D0; P run name) | same (DR; P) | same | same | same |
| Actor / critic LR | 0.0005 / 0.0005 (JS) | same (JP) | same | same (JH) | same (J1) |
| Actor / critic network | 2 × 1,024 (D0 agent config; P path) | same | same | same | same |
| Reward-model network / output activation | Three 256-unit LeakyReLU hidden layers / tanh (D0 source plus JS) | same | same | same | same |
| Internal RM train minibatch | 128 (`RewardModel.train_batch_size`, D0 source) | same | same | same | same |
| SAC batch / discount / temperature | 1,024 / 0.99 / 0.1 (D0 agent config) | same (DR) | same | same | same |
| `gradient_update`, `reset_update`, `topK` | 1, 100, 5 (JS plus D0) | same (JP plus DR) | same | same | same |
| Replay capacity | 500,000 = `num_train_steps` (D0) | same (DR) | same | same | same |
| PEBBLE relabel / reset rule | Query every 20,000 after warmup; train RM; relabel full replay; reset critic at first RM fit; 100 reset updates (D0) | same because `rime=false` (DR) | **Δ** RIME warm-start/relabel order; no first-fit critic reset; filtered/flipped-label RM update (DR) | same PEBBLE rule (D0) | same PEBBLE rule (source predates or does not activate RIME) |
| `deterministic` | true (JS; V) | true (JP; V, 50/50) | true (JP; V, 50/50) | true (JH; V) | true (J1; Stage A run versions unavailable) |
| Seed passed to Python | **Δ** `21051+task` (JS) | **Δ** `21104+task` (JP, V) | **Δ** `21154+task` | **Δ** explicit list 21081–21083 (JH) | **Δ** `21031+task` for tasks 0–9 (J1) |
| `PYTHONHASHSEED` | **Δ** not exported by the historical JS job; runtime value unknown | **Δ** 0 (JP) | **Δ** 0 (JP) | **Δ** not exported by the historical JH job; runtime value unknown | **Δ** 0 (J1) |
| CUBLAS deterministic workspace | `:4096:8` (JS) | same (JP, V) | same | same (JH) | same (J1) |
| `log_teacher_acc` | true (JS) | true (JP) | true (JP) | **Δ** false by absent override plus D0 default (JH) | true (J1) |
| `enable_causal_metrics` | true (JS) | same | same | same | same |
| Validation / fixed reference | 0.2 / 256 (JS) | same | same | same | same |
| On-policy accuracy pairs / episodes | 64 / 3 (JS) | same | same | same | same |
| `save_rm_every_update`, `dump_nullspace` | true, true (JS) | same | same | same | same |
| Eval frequency / episodes | 20,000 / 10 (job plus D0) | same | same | same | same |
| TensorBoard / video | true / false (D0) | same (DR) | same | same | same |
| `rime` | **Δ** unsupported/absent in pre-RIME job source; PEBBLE | **Δ** false, explicit (JP) | **Δ** true, explicit (JP) | **Δ** unsupported/absent in pre-RIME source | **Δ** not passed; exact source snapshot unknown |
| RIME variance / alpha | **Δ** not applicable | **Δ** `kl` / 0.5, present but inert (DR) | **Δ** `kl` / 0.5, active (JP) | **Δ** not applicable | **Δ** unknown whether key existed; not active by job |
| RIME beta init / min / \(k\) | **Δ** not applicable | **Δ** 3.0 / 1.0 / 60, inert (DR) | **Δ** 3.0 / 1.0 / 60, active (JP) | **Δ** not applicable | **Δ** unknown; not active |
| RIME flip \(\tau\) / least updates | **Δ** not applicable | **Δ** 0.001 / 15, inert (DR) | **Δ** 0.001 / 15, active (JP) | **Δ** not applicable | **Δ** unknown; not active |
| Per-run Hydra config | **Δ** absent for all Stoc runs (`results/stoc_teacher_measured.json`) | **Δ** not retained in Stage A record; run path retained | **Δ** not retained; run path retained | **Δ** not retained; run path retained | **Δ** not retained; run path retained |
| `versions.json` source hash | **Δ** null on all Stoc runs; no host/GPU fields retained (P) | **Δ** null on 50/50; runtime fields retained (V) | **Δ** null on 50/50; runtime fields retained (V) | **Δ** null on 3/3; no host/GPU fields (V) | **Δ** Stage A marks run versions unavailable |
| Requested GPU / wall limit | **Δ** P100 / 10:00:00 via submission override (registry) | **Δ** P100 / 08:05:00 (JP) | **Δ** P100 / 08:05:00 (JP) | **Δ** P100 / 10:00:00 (registry) | **Δ** P100 / 08:00:00 (J1) |

The runtime limit differs, but every scored run is complete: Stoc has 498
episodes and maximum step 499,000 on each primary run; Plan B Stage B has 50
complete runs per arm; H1 + S1 contribute 13 complete runs. A limit cannot
explain the observed E2 count through censoring in these data.

The H1 `log_teacher_acc=false` difference is logging-only: it controls teacher
accuracy counters and CSV fields, not labels, reward-model updates, replay
relabeling, or SAC. It also cannot explain a Stoc-versus-Plan-B-A difference,
because both of those pools set the flag true.

The historical Stoc and H1 jobs did not export `PYTHONHASHSEED`; S1 and both
Plan B jobs exported 0. This is a real protocol difference. The inspected
training path seeds Python `random`, NumPy, and torch explicitly, and the audit
found no hash-ordered set/dictionary operation in the learning rule. Therefore
there is no identified mechanism by which this changes training, but the
production differential did not vary `PYTHONHASHSEED`, so the difference is not
experimentally closed.

## Source reconstruction and code differential

### What source can be identified

The Stoc job was already completed when commit `802023c` recorded job 12455001
on 2026-09-29. The last Stoc job change before that submission was `054b37e`.
No BPref training file changed between `054b37e` and the submission record.
However, the copied Stoc `versions.json` files have `git_hash: null`; there is no
preserved shipped archive for that run. `054b37e` is therefore the strongest
repository reconstruction, not a cryptographic identification of the CARC tree.

The local `planb-code.tar.gz` has SHA-256
`49b9599fbbabe1c712517181dba9e9035f162d9e656a51017844454c068eb884`.
Its four training-core files have Git blob IDs that first appear in `c0d430d`:

| File | Archive SHA-256 | Git blob |
|---|---|---|
| `BPref/train_PEBBLE.py` | `26cbefb1e16144f4f333ff49b06b0523daca603965a4669a0104ce1b1661fa4e` | `6b1b3ce4575093566c7e707a7f6e5d355bb76a31` |
| `BPref/reward_model.py` | `2499daa7ce28e44e400862871c719dd4d6ce48faf9209ac0ecf1b6be5c72e286` | `3a59dc2e91e248c2e7b00cd6c14cbf916324fa03` |
| `BPref/agent/sac.py` | `9d78565792b7fa366a65c45370e411ae96680d868382b38ddeea54deaba2254d` | `7bef72245eb1353f8474762647c7745af1e95c17` |
| `BPref/config/train_PEBBLE.yaml` | `ea4d43954c657300cb66b033f7ea8b07c31522cc2fbb8e4934fe60ae8d29a945` | `92e324ca277b336c8dd2ee6c533bdcb55d958446` |

Those blobs remain unchanged in the Plan B job commit `09ce1d3`. Thus the Plan B
training core is identified even though every Plan B `versions.json` has a null
Git hash. The conversation-derived `45203561…` CARC check named in the audit
request is not present in a committed repository file or current terminal
record, so it cannot be independently cited or expanded here.

### Diff stat

For the reconstructed Stoc source `054b37e` versus the archived Plan B core
`c0d430d`:

```text
 BPref/agent/sac.py             |  29 +++-
 BPref/config/train_PEBBLE.yaml |  12 ++
 BPref/reward_model.py          | 168 ++++++++++++++++++++++-
 BPref/train_PEBBLE.py          | 144 +++++++++++++++++---
 nsd/rime.py                    | 294 +++++++++++++++++++++++++++++++++++++++++
 nsd/versions.py                |  25 ++++
 6 files changed, 646 insertions(+), 26 deletions(-)
```

No imported BPref replay-buffer, logger, actor, critic, or utility file changed
between those snapshots. The imported-file additions are `nsd/rime.py` and
`nsd/versions.py`.

### Substantive changes and `rime=false` impact

| Change | Active with `rime=false`? | Impact assessment |
|---|---|---|
| YAML adds `rime` and seven `rime_*` defaults | Parsed, but false | No learning-rule change by itself. |
| Trainer stores `self.rime`, passes RIME settings into the reward model, and creates RIME state only inside `if self.rime` | Only assignments are active | Assignments do not consume RNG or update model state. |
| Reward model stores RIME settings; `_train_reward_rime` is called only when `self.rime` | No | Original `train_reward` body is the false branch. |
| First-fit RIME warm start, relabel ordering, no critic reset, RIME stopping rule, and online RIME metrics | No | These are training-relevant for Plan B B only. |
| SAC RIME intrinsic normalization | No | `rime_intrinsic` defaults false; the false branch performs the original running-stat update and normalization. |
| `nsd/rime.py` selection, flip, warmup, and intrinsic helpers | No import on false path | Training-relevant for B only. |
| `nsd/versions.py` host/GPU fields | Yes, at run start | Logging-only under the submitted jobs, which export hostname and GPU name before Python. No RNG is consumed and no optimizer/model state is touched. |

There is no identified training-relevant code change on the `rime=false` path.
That statement is narrower than "the production runs were proven identical."

### What `27d7f08` covered

Commit `27d7f088c1df9d7d4e53c36478faadfa3723d14e` added
`tools/rime_false_differential.py` and its short test. The full comparison used
the pre-RIME parent `4d5ba58`, Walker, seed 99999, CPU, one thread,
`deterministic=true`, 6,000 train steps, 1,000 unsupervised steps,
`num_interact=2,000`, `max_feedback=40`, `reward_batch=10`, ensemble size 3,
and a perfect teacher. It compared 24 artifacts: final actor, critic,
critic-target, all reward members, preference buffers, archives, and reward
metrics. They were byte-identical; `train.csv` differed only in the explicitly
excluded wall-clock `duration` column. The short 30-step version crosses the
unsupervised update, first preference update, critic reset, and one online
update and is run by `make check`.

It did **not** cover:

- P100/CUDA, cuDNN, or multi-threaded production execution;
- Mistake \(\varepsilon=0.2\);
- 500,000 steps, 9,000 unsupervised steps, 20,000-step interactions, or a
  1,000-label budget;
- `reward_batch=100`, 50 reward updates, or the full ten-query schedule;
- the exact Stoc shipped tree, because the comparison parent is `4d5ba58` and
  the Stoc tree has no source hash;
- node-to-node effects, driver versions, or the production logging mix.

The only BPref difference between reconstructed Stoc `054b37e` and the
differential parent `4d5ba58` is the eight-line host/GPU addition to
`versions.json`. That addition is logging-only, but the production-scale and
hardware gaps remain uncovered.

## Hardware and runtime

| Pool | Recorded hardware/runtime evidence | Missing |
|---|---|---|
| Stoc Mistake | Submission registry: P100, job 12455001, 10-hour limit. | Node, actual GPU string, CUDA, cuDNN, driver, Start, End. |
| Plan B A | All 50 `versions.json`: Tesla P100-PCIE-16GB, CUDA 11.8, cuDNN 90100, torch 2.7.1+cu118. Nodes are listed below. Job 12747852. | NVIDIA driver, sacct Start/End and AllocTRES. |
| Plan B B | Same actual GPU/CUDA/cuDNN/torch values on all 50. Job 12747853. | NVIDIA driver, sacct Start/End and AllocTRES. |
| H1 | Registry: requested P100, job 12455000. All three retained versions report CUDA 11.8, cuDNN 90100, torch 2.7.1+cu118. | Node, actual GPU string, driver, Start, End. |
| S1 | Job 12560025 tasks 0–9 request P100. | All runtime-version fields, node, driver, Start, End. |

Plan B A nodes recorded in `results/planb/planb_stage_a.json`:
`d23-{13,14,15,16}`, `e21-{01..15}`, `e22-{01,02,05,08,09,10,11,12,13,14}`,
and `e23-01`.

Plan B B nodes recorded there:
`d23-{13,14,15,16}`, `e21-{01..15}`,
`e22-{02,05,09,10,11,12,13,14}`, and `e23-01`.

The two Plan B arms therefore overlap heavily in node population and have the
same recorded GPU/CUDA stack. The older Stoc pool cannot be checked against that
stack from committed metadata.

Pending commands for Josh to run on CARC; they are printed here and were **not**
executed:

```bash
sacct -j 12455001 --array --format=JobIDRaw,NodeList,AllocTRES,Start,End -P
sacct -j 12747852 --array --format=JobIDRaw,NodeList,AllocTRES,Start,End -P
sacct -j 12747853 --array --format=JobIDRaw,NodeList,AllocTRES,Start,End -P
sacct -j 12455000 --array --format=JobIDRaw,NodeList,AllocTRES,Start,End -P
sacct -j 12560025_0,12560025_1,12560025_2,12560025_3,12560025_4,12560025_5,12560025_6,12560025_7,12560025_8,12560025_9 --format=JobIDRaw,NodeList,AllocTRES,Start,End -P
```

These commands can recover scheduler allocation and timing. They cannot recover
the historical NVIDIA driver unless the stdout startup block or another
contemporaneous record printed it.

## Post-hoc chance calculations

All values below are generated by
`results/figures/scripts/protocol_audit_stoc_vs_planb.py` and stored in
`results/review/protocol_audit_stoc_vs_planb_numbers.json`.

| Comparison | Exact one-sided Fisher \(p\), Stoc greater | Exact two-sided Fisher \(p\) |
|---|---:|---:|
| 2/10 versus Plan B A 0/50 | 0.025423728813559324 | 0.025423728813559324 |
| 2/10 versus all opened controls 0/63 | 0.017123287671232876 | 0.017123287671232876 |

The odds ratio is infinite because the comparison pool has zero events. The
one- and two-sided values coincide for these boundary tables under SciPy's
exact two-sided definition.

The pooled estimate across the 73 runs is \(2/73=0.0273972602739726\). Its 95%
Wilson interval is [0.007545758679607641, 0.09450148171690531]. If that pooled
rate is treated as fixed, \(X\sim\mathrm{Binomial}(10,2/73)\) gives:

- \(P(X=2)=0.02704647641050102\);
- \(P(X\ge2)=0.029181755065295325\).

This plug-in binomial calculation reuses the observed Stoc events to estimate
the null rate. It is descriptive, not an independent predictive test.

## Descriptive final-return comparison

![REPORT-ONLY Stoc-versus-Plan-B distributions](../figures/protocol_audit_stoc_vs_planb.png)

The left panel is the empirical CDF; the right panel shows every run with a
boxplot. The dashed line is the registered E2 threshold of 100.

Measured from `results/stoc_teacher_measured.json:runs[].e2.last20_mean`, Stoc
Mistake has \(n=10\), mean 441.57415303401194, sample SD 236.96641073632716,
median 473.0285593123291, interquartile range
[367.7716200013025, 551.1831067166436], and range
[62.94848114355911, 873.6438663477636]. Two points lie below 100.

Measured from `results/planb/planb_stage_b_scores.json:runs[].final_return`,
Plan B A has \(n=50\), mean 525.6036708134816, sample SD
173.80765292056415, median 529.9413744438382, interquartile range
[395.4730484773151, 638.3023139642289], and range
[177.99851693960304, 950.021116571452]. No point lies below 100.

A Stoc reproduction-fraction distribution is unavailable. No committed
Stoc-pool source inspected by the generating script contains the per-run
flipped-label reproduction fraction. The audit does not substitute the
different Phase 1/planted memorization table.

## What is missing to resolve form (c)

1. A cryptographic source identifier or preserved Stoc shipped archive, and the
   committed source of the conversation-derived `45203561…` Plan B check.
2. Stoc/H1/S1 sacct node, allocation, Start, and End records; Stoc/S1 runtime
   version metadata; and historical driver records if they exist.
3. A production-scale differential of pre-RIME PEBBLE versus `rime=false` on
   the same P100/CUDA stack and exact \(\varepsilon=0.2\) configuration. This
   would test code equivalence, not explain already-completed stochastic runs.
   The planned resolution is a determinism rerun on current code of Stoc seeds
   21053 and 21055 (collapsed) and 21051 and 21052 (not collapsed). That rerun
   is being pre-registered in the phase-2 prereg.
4. A pre-specified, independently seeded replication if the scientific claim
   is that the underlying collapse rates differ.

**Dated note, 2026-10-13.** Item 3 was scored from the phase-2 determinism
reruns copied that day by `tools/phase2_determinism_copy.sh` at `c00c4c6`
(16 files; jobs 12862554 and 12862555). The comparison is
`results/PHASE2_DETERMINISM_RESULTS.md`, produced by
`tools/score_phase2_determinism.py`. Historical-environment job 12862554:
seed 21053 reproduced (SHIPPED_COMMIT
`bfb194de0d2236c4c91af1b261d3905215fb0b43`); seed 21055 reproduced
(SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`); seed 21051
reproduced (SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`);
seed 21052 reproduced (SHIPPED_COMMIT
`bfb194de0d2236c4c91af1b261d3905215fb0b43`). `PYTHONHASHSEED=0` job
12862555: seed 21053 reproduced (SHIPPED_COMMIT
`bfb194de0d2236c4c91af1b261d3905215fb0b43`); seed 21055 reproduced
(SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`); seed 21051
reproduced (SHIPPED_COMMIT `bfb194de0d2236c4c91af1b261d3905215fb0b43`);
seed 21052 reproduced (SHIPPED_COMMIT
`bfb194de0d2236c4c91af1b261d3905215fb0b43`). The code is equivalent to the
Stoc path at this tolerance. The opened 2/10 versus 0/50 E2 gap is then
attributable to the seeds. The audit's post-hoc Fisher figures stay
post-hoc. This rerun does not replace them with a rate test. Items 1, 2,
and 4 are unchanged.

## Ready / Not evidence yet / To claim

**Ready:** the job/spec reconstruction, all identified configuration
differences, archived Plan B core-file match, static false-path code audit,
post-hoc exact calculations, and final-return figure are reproducible from
committed sources.

**Not evidence yet:** that hardware or source differences caused the two Stoc
events; that the production `rime=false` path is identical at 500,000 steps; or
that the Stoc and control populations have different collapse rates.

**To claim a finding:** first close the source and scheduler provenance gaps;
then pre-register an independently seeded, concurrent Stoc-protocol versus
control replication on a fixed source archive and hardware stack, with sample
size chosen from a stated rate alternative rather than the observed 2/10.
