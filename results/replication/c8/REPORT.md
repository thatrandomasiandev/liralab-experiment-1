# C8 independent replication

Plan: C8_PLAN.md. Records: results/runs/c8_*.

## Sanity

```json
{
  "corrected_near_zero": true,
  "legacy_not_near_zero": true,
  "gated_demo_inflates": true
}
```

## Ceiling readings

```json
{
  "d8_b0.5": "nuisance_cause_fix_possible",
  "d8_b1.0": "nuisance_cause_fix_possible",
  "d32_b0.5": "nuisance_cause_fix_possible",
  "d32_b1.0": "nuisance_cause_fix_possible"
}
```

## Q2 point PASS cells

- immediate n_pass=0
- delayed n_pass=0

## Match

mismatches=0; replication_ok=**True**
gated root cause: `AUROC_without_midranks_under_gated_nan_as_zero_ties`
