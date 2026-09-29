# Theory package SUMMARY (C7 — 2026-09-29)

**Prereg:** `C7_PLAN.md` (locked `760f7f7` before runs). Solver: `fit_bt_exact`.  
**Prior audit:** `C6_AUDIT.md`. **C7 results:** `C7_RESULTS.md`.

---

## Audit tags (C2–C6) — unchanged one-liners

| ID | Tag | One-line |
|----|-----|----------|
| R1–R6 | see C6 | 2d soft drift CHANGED; high-d drift + Q8/Q9 FAIL SURVIVE; Q7/Q11 SURVIVE |
| R7 Q10 | CIRCULAR | Cross-teacher κ_abs PASS not established (`replication/c6`) |

---

## C7 headline

| Question | Verdict |
|----------|---------|
| Q1 ceiling (d∈{8,32}, β∈{0.5,1}) | **soft_teacher_bottleneck** — only hard teacher halves regret; zero-nuisance / θ★ / budget≤30× / pessimism z≤3 do not |
| Q1 price of blind spot | **>30×** (budget curve flat) |
| Q2 within-teacher κ_abs | **FAIL / NOT ESTABLISHED** — no pre-event window (init fire round 0); delayed-harm still underpowered |
| Replication | **OK** (`results/replication/c7/`) |

---

## Paper-safe toy claims (post-C7)

1. High-d soft BT still drifts under windowed queries; cross-time / pessimism do not cut regret ≥50% (C4–C6).  
2. **Ceiling:** under exact MLE, regret in C4 soft cells is a **soft-teacher** problem — not cured by knowing nuisance coords, knowing θ★ (softmax), or ≤30× more soft labels.  
3. **κ_abs within-teacher lead-time** is **not** established in this toy (empty pre-event window under stock init). Cross-teacher Q10 remains confounded.  
4. 2d linear soft-BT drift remains unsafe evidence (C6 artifact).

**NONE** for Walker method from Q8/Q9/C7 ceiling soft arms.

---

## Ready / Not evidence / To claim

1. **Ready:** C6 audit; C7 ceiling table + price curve; replication.  
2. **Not evidence yet:** within-teacher κ_abs discrimination; Walker GPU.  
3. **To claim a fix:** need an intervention that halves high-d soft-BT regret **without** replacing the soft teacher — C7 says privileged soft-side oracles do not; or reframe the claim as teacher-quality, not null-space coverage.
