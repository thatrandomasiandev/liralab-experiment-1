# C7 independent replication
**Inputs:** `C7_PLAN.md` + per-seed NPZ under `results/runs/c7_*`.
**Did not import:** `nsd.toy.closed_loop`, `sim_c7.py` analyzers.

## Q1 readings (replica)

- `d8_b0.5`: **soft_teacher_bottleneck** (price K=>30)
- `d8_b1.0`: **soft_teacher_bottleneck** (price K=>30)
- `d32_b0.5`: **soft_teacher_bottleneck** (price K=>30)
- `d32_b1.0`: **soft_teacher_bottleneck** (price K=>30)

## Q2 overall PASS (replica)

- Immediate: **False** (n_pass_cells=0, pooled={'auroc': nan, 'ci': [nan, nan], 'pass': False})
- Delayed: **False** (n_pass_cells=0, pooled={'auroc': nan, 'ci': [nan, nan], 'pass': False})

## Match primary summary

- mismatches: 0
- replication_ok: **True**
