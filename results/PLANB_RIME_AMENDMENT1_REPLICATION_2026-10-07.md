# Amendment 1 to the Plan B pre-registration: independent Stage B replication

**Date:** 2026-10-07
**Parent, locked and not edited:** `results/PLANB_RIME_PREREG.md`
**Scope:** Plan B Stage B replication and comparison only.
**Lock:** This amendment was locked before any Plan B outcome file or Stage A run input was read. It tightens the pre-registration and loosens no endpoint, threshold, eligibility rule, ordering rule, or verdict.

---

## Independent scoring requirement

Plan B Stage B is scored twice:

1. once by the Stage B session; and
2. once by an independent replicator in a separate top-level session whose workspace root is a sandbox created by `tools/replica_sandbox.py` and launched by Josh, as required by `docs/ENGINEERING.md` §10.

The replicator receives only:

- `results/PLANB_RIME_PREREG.md`;
- every dated Plan B amendment, including this amendment;
- `results/PLANB_RIME_ERRATUM_H2_2026-10-06.md`;
- `results/review/PLANB_BLINDING_LOG.md`;
- the committed Plan B Stage A record;
- the raw permitted Stage A files; and
- the raw Stage B outcome files.

No other repository file is copied into the sandbox. The sandbox manifest records every copied file. The replicator's returned object is committed before either implementation is compared with the other.

## Comparison unit

Agreement is evaluated on clause outcomes, not on equality of underlying floating-point values. The two implementations are compared separately on each of the following, in the locked Stage B order:

1. incompleteness;
2. harm;
3. the primary bootstrap;
4. the secondary Fisher test;
5. every reported test;
6. the reproduction summary; and
7. H_H.

For each clause, the comparison uses the complete categorical or structured outcome required by the pre-registration, including any applicable label such as PASS, FAIL, UNDERPOWERED, INCOMPLETE, harm, mechanism-uninformative, or mechanism-refuted. A match in a displayed float does not override a disagreement in a clause outcome, and a float mismatch does not by itself create disagreement when both implementations reach the same registered clause outcome.

Any disagreement on any clause makes that verdict `implementation-sensitive`. Both implementations' outcomes and underlying numbers are then reported; neither is dropped, averaged, or selected as authoritative after inspection.

## Unchanged rules

This amendment adds an independent reproduction requirement only. It does not change the Plan B arms, H2 exclusion, H_H pool, Stage A calculations, Stage B order, endpoints, tests, random seeds, thresholds, event minimum, harm rule, kill rules, ship control, incompleteness rules, or underpowered labels.

---

## Ready / Not evidence / To claim

1. **Ready:** the independent Stage B replication requirement, sandbox boundary, allowlist, commit-before-comparison rule, and clause-level comparison rule are locked.
2. **Not evidence yet:** any Plan B Stage A value, return, E2 label, test result, reproduction summary, or H_H result.
3. **To claim a finding:** commit Stage A before opening outcomes; run and commit both Stage B implementations under this amendment; compare every registered clause outcome; and report any disagreement as `implementation-sensitive`.
