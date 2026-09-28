# Objection → paper coverage map

**Paper:** `paper/main.tex` (skeleton).  
**Source register:** `results/review/OBJECTIONS.md`.  
**Rule:** each row maps to the section that will answer it, or `UNADDRESSED`.  
**Date:** 2026-09-28.

---

## UNADDRESSED (list first)

These objections have **no** dedicated paper section that will close them yet (ops / prereg integrity / stats / tuning / determinism / selection bias / probe fragility). They remain register work, not prose slots.

| ID | Why UNADDRESSED in the paper |
|----|------------------------------|
| O2 | Collapse reproduce under `dump_nullspace` — Phase 1 sanity; Experiments has a PENDING slot but no dedicated “reproduce 12348” subsection that closes O2. |
| O11 | Baseline tuning fairness — needs `FULL_EVAL_PREREG`; not written. |
| O12 | Statistics / CIs / Holm / CVaR — prereg not yet mirrored into Experiments. |
| O17 | Prereg integrity / peeking / commit timeline — needs Appendix (not drafted). |
| O20 | PASS rule without effect-size/CI — analysis protocol, not a paper section. |
| O21 | Archive dump cadence desync — code audit; not a paper section. |
| O22 | Stale post-freeze preference buffer — prereg windowing; mentioned only indirectly via κ primary windows. |
| O23 | Ensemble spread already failed as separator — plan note; no paper subsection. |
| O24 | Planted nuisance MDP ≠ stock Walker — Experiments mentions planted as mechanism test PENDING; not a dedicated answer yet. |
| O28 | Selection bias from conditioning on interesting fail seed — held-out quarantine plan; not a paper section. |
| O32 | Phase 0 probe bugs / analysis fragility — engineering; not a paper section. |
| O35 | MuJoCo/CUDA non-determinism — ops note; not a paper section. |

---

## Covered (or partially scoped) by a paper section

| ID | Objection (short) | Paper section that answers / scopes it | Status in register | Notes |
|----|-------------------|----------------------------------------|--------------------|-------|
| O1 | n=3 anecdote | §1 Intro (diagnostic disclaimer); §7 Experiments held-out/scale-out; §8 Limitations | open | Evidence still PENDING |
| O3 | Alt explanations (SAC / RIME / d^π) | §7 Experiments (ablations PENDING) | open | Structure only |
| O4 | κ depends on τ / soft null artifact | §5 Diagnostic κ (EB-τ, curv-F, null percentiles); Prop.\ κ exact-null | partial | Theory Prop proven; neural EB PENDING |
| O5 | Last-layer linearization wrong | §5 Secondary S5–S7 | partial | PENDING Phase 1 secondary |
| O6 | T2 dynamic unproven | §4 Mechanism (post-drift Prop + **closed-loop placeholder** + T2-dyn skeleton) | partial | Placeholder marks revision |
| O7 | Static math known (Zhu) | §1 C1 wording; §4.1 T1 cited; §2 Related | **closed** | Credited, not claimed |
| O8 | Novelty pre-emption | §1 Contributions; §2 Related (+ NOVELTY_VERDICT) | **closed** | Positioning paragraph |
| O9 | Method gain = more/better feedback confound | §6 Method (\todo{} steer vs cross_random); §7 Method pilot | open | High-d sim NO_SEPARATION noted |
| O10 | Failures rare / fluke seed | §8 Limitations; §7 base-rate PENDING | open | |
| O13 | Scripted teachers only | §8 Limitations | open / scoped wontfix | Pre-filled |
| O14 | One task / teacher / algo | §8 Limitations; §7 E4 PENDING | open | |
| O15 | Offline vs online κ disagree | §5 Secondary S8 | partial | PENDING |
| O16 | Archive/steer overhead | §8 Limitations | open | |
| O18 | κ false positives under benign exploration | §7 Phase 1 secondary / oracle PENDING | partial | |
| O19 | Train-stream exploration noise | §5 Secondary S8 | partial | |
| O25 | PrefPPO port / PEBBLE-only method | §8 Limitations | open | |
| O26 | “Null-space” naming overclaim | §1 branding note; §8 Limitations | open | Softened in prose |
| O27 | SAC entropy looks like unchecked gain | §5 (reward head only + S9) | partial | PENDING |
| O29 | GT reward narrative | §3 Background; §8 Limitations | open | Eval-only wording |
| O30 | PreferenceEKF same-lab scoop | §2 Related (complement paragraph) | **closed** | Cite; own C1/κ/steer |
| O31 | Steer = rebrand of InfoGain | §2 Related (O31 “to be tested”); §6 Method | partial | Objective distinct; bake-off PENDING |
| O33 | κ must beat trivial monitors | §5 Secondary S10; §7 | partial | PENDING |
| O34 | Dense locomotion only | §8 Limitations | open / scoped | Pre-filled |

---

## Coverage checklist (quick)

- **Intro / contributions:** O7, O8, O1 (disclaimer), O26 (naming).  
- **Related work:** O8, O30, O31.  
- **Mechanism:** O6, O7.  
- **Diagnostic κ:** O4, O5, O15, O19, O27, O33.  
- **Method:** O9, O31.  
- **Experiments (slots):** O1, O3, O9, O10, O14, O18, O24 (partial).  
- **Limitations:** O13, O34, O1/O10/O14, O26, O29, O16, O25.  
- **UNADDRESSED:** O2, O11, O12, O17, O20, O21, O22, O23, O24 (full), O28, O32, O35.
