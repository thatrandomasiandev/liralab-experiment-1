# Theory package SUMMARY (revised 2026-09-28, C3)

**Prereg:** `C3_PLAN.md` committed as `f1bbfee` *before* H1–H4 runs.  
**Artifacts:** `sim_c3.py`, `sim_c3_summary.json`, `figures/c3_*.png`, `theory.tex` Props.~Fisher.

---

## C3 verdicts vs `C3_PLAN.md` (read first)

| Hyp | Verdict | One-line |
|-----|---------|----------|
| **H1** | **PASS** | BT drift_frac rises as β decreases (hard→soft): ∞/8/4→0.00, 2→0.28, 1→0.72, 0.5→0.85, 0.25→0.97. Mistake/Equal stay ≈0 (secondary axes do **not** show the Equal pattern). |
| **H2** | **FAIL** | For all η∈{0.05…1.0} at BT β=0.25: mean κ lead = 0.00 [0,0], frac(lead>0)=0. |
| **H3** | **FAIL** | d∈{8,32}: adaptive matches fixed on regret (clause 1 OK) and uses ≪50% cross pairs (clause 2 OK because κ rarely exceeds κ*=0.5), but does **not** beat random_trigger (clause 3 FAIL; CIs include 0). |
| **H4** | **DELIVERABLE_PASS** | Basin structured (grid std 0.35): soft BT + high init drift; hard/∞ and init=0 do not. Exact-BR entry proven (T2-dyn); soft endogenous path UNVERIFIED. |

Chosen β for H2/H3 (first with drift_frac≥0.5 from soft end in code): **0.25**.

---

## H1 details (teacher discrimination)

B-Pref map: Stoc=`teacher_beta>0`; Mistake=`beta=-1`+`eps_mistake`; Equal=`thres_equal`; Skip=`thres_skip`; Myopic=`gamma<1` (`reward_model.py` `get_label`).

| Teacher | drift_frac [CI] |
|---------|-----------------|
| BT β=0.25 | 0.97 [0.93,1.00] |
| BT β=0.5 | 0.85 [0.72,0.95] |
| BT β=1 | 0.72 [0.57,0.85] |
| BT β=2 | 0.28 [0.15,0.42] |
| BT β=4,8,∞ | 0.00 |
| Mistake ε∈{0,0.1,0.2} | 0.00 |
| Mistake ε=0.3 | 0.03 [0.00,0.07] |
| Equal τ∈{0.05,0.15,0.30} | 0.00 |
| BT β=1 + Mistake 0.1/0.2 | 0.75 / 0.85 |

**Theory:** Prop.~Fisher BT proven (`theory.tex`); Mistake/Equal misspecification noted; direction recovery under Mistake UNVERIFIED as theorem.

---

## H2 details (κ lead under gradual η)

BT β=0.25, init (1,0.8), η blend, 20 rounds, n=40. Lead = round(regret≥0.15)−round(κ≥0.5).

All η: lead 0.00 [0.00,0.00], frac>0 = 0.0 (both fire same round). **FAIL** entire sweep. O37 stands.

---

## H3 details (κ-triggered queries)

| d | fixed regret | adaptive regret | rand regret | ad−fx [CI] | rd−ad [CI] | cross ratio ad/fx | PASS? |
|---|--------------|-----------------|-------------|------------|------------|-------------------|-------|
| 8 | 0.215 | 0.219 | 0.215 | +0.004 [−0.010,0.019] | −0.004 [−0.021,0.012] | 0.0025 | **FAIL** (clause 3) |
| 32 | 0.219 | 0.219 | 0.217 | ~0 [−0.017,0.017] | ~0 CI∋0 | ~0 | **FAIL** (clause 3) |

κ almost never crosses 0.5 in high-d at β=0.25, so adaptive ≈ windowed; “budget ≤50%” is vacuous.

---

## H4 details (entry basin)

Heatmap `figures/c3_h4_entry_basin.png`: drift_frac ↑ with init \(\hat\theta_2/\hat\theta_1\) and ↓ with teacher β. At β=∞ or 4: all 0. At init=0: all 0. Sufficient condition proven: exact BR + \(\hat\theta_2>\alpha\hat\theta_1\) ⇒ absorb (T2-dyn). Soft SGD entry **UNVERIFIED**.

---

## Prior O9 / static (commits 2cbf1b9, a11af32)

**Steer ≁≻ cross_random** in high-d equal composition (NO_SEPARATION). C3 method claim stays “cross-time queries,” not steer scoring.

---

## latexmk

- **Success:** yes — `theory.pdf` (6 pp).
- **Warnings:** none (`\texorpdfstring`).

---

## Ready / Not evidence / To claim

1. **Ready:** H1 BT discrimination PASS + Fisher prop; H4 basin map; honest H2/H3 FAIL; O36/O37.
2. **Not evidence yet:** κ lead under other teachers/inits; κ-triggered win when κ actually fires; Walker Mistake ≠ toy Mistake transfer theorem.
3. **To claim diagnostic lead / adaptive queries:** need a setting where κ exceeds κ* *before* regret with CI lead>0, then re-run H3.
