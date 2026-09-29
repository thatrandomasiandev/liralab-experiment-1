# Run log — null-space CARC submissions

Ops-only. Do not open or summarize run *results* here until analysis is prereg-gated.

## 2026-09-29 — P100 resubmit wave (10h CLI overrides)

Originally queued null-space jobs were **cancelled** and **resubmitted on P100 GPUs with a 10-hour limit** using command-line overrides (job-file `#SBATCH` lines may still have said V100 / longer walltime).

| Arm | Job ID | Array | Seeds / notes | GPU | Time limit | Final state |
|-----|--------|-------|---------------|-----|------------|-------------|
| Phase 1 | **12454997** | 0–2 | 12348, 20011, 20012 | P100 | 10:00:00 | **PARTIAL** |
| Oracle | **12454998** | 0–2 | 12345, 20001, 20002 | P100 | 10:00:00 | COMPLETED |
| Planted drift | **12454999** | (planted array) | 30001–30003 × bias | P100 | 10:00:00 | COMPLETED |
| Held-out H1 | **12455000** | 0–2 | 21081–21083 | P100 | 10:00:00 | COMPLETED |
| Stoc teacher | **12455001** | 0–29 | 21051–21080 (30 tasks) | P100 | 10:00:00 | COMPLETED |

### Phase 1 detail (12454997)

| Task | Seed | Node | Outcome |
|------|------|------|---------|
| 0 | 12348 | **e21-16** | TIMEOUT after 10h; **completely empty** stdout/stderr (hung before `train_PEBBLE.py` printed) |
| 1 | 20011 | **e21-16** | TIMEOUT after 10h; empty logs (same) |
| 2 | 20012 | other node (not e21-16) | COMPLETED in **1h37m** |

**Interpretation (ops):** same job script and seeds; only the node differs between empty 10h timeout and a clean ~1.6h finish → node-level GPU/startup hang class, not a seed-specific training bug.

### Phase 1 retry (tasks 0–1)

Josh resubmitted tasks 0 and 1 with `--exclude=e21-16`, **5h** limit, P100.

- Job ID: **PENDING** (paste when known)
- Parent: 12454997
- Seeds: 12348, 20011

Machine-readable copy: `results/seed_registry.yaml` → `submissions`.
