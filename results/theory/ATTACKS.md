# ATTACKS — theory package (revised, C3)

Hostile-reviewer attacks. Answers or honest limitations only.

| # | Attack | Answer / limitation |
|---|--------|---------------------|
| A1 | T1 is not new; soft \(U\) is Zhu posterior variance. | **Agree.** Cited reuse of Zhu–Jordan–Jiao 2023 Lemma 3.1. |
| A2 | Old T2 assumed the drift (Ass:window) / single-shot from drifted policy — that is static ID, not C1. | **Agree — fixed.** Renamed to **Proposition (post-drift static separation)**. O6 **partial**. Real C1 = T2-dyn; endogenous soft entry **UNVERIFIED** (H4 basin empirical). |
| A3 | Exact \(\mathrm{Var}(\Phi_2)=0\) is unrealistic. | **Limitation** of the static Prop. Soft policies in closed-loop sim have small but nonzero variance. |
| A4 | Exact BR ≠ SAC. | **Limitation.** T2-dyn BR absorption uses exact BR; C3 H2 uses η-blend soft policy. |
| A5 | Mistake-ε ≠ BT likelihood in Zhu. | **UNVERIFIED** as Zhu lemma. Toy: Mistake drift_frac≈0 for ε≤0.3 (O36). Mechanism needs soft BT (H1 PASS). |
| A6 | In \(d=2\), any cross-time pair spans the null — steer cannot beat random. | **Agree.** High-\(d\) equal-composition test: still **NO_SEPARATION**. |
| A7 | Unfair steer vs cross budget. | **Fixed** earlier (equal \(q\cdot N\), \(10\times\) pool). |
| A8 | Steer ≻ cross_random is the method claim. | **Not supported** in linear toy. C3→ cross-time, not steer scoring. |
| A9 | Finite-sample T3 constants UNVERIFIED. | **Agree.** |
| A10 | κ depends on τ (O4). | Exact-null: \(\kappa\equiv1\) ∀τ (**proven**). |
| A11 | Features φ fixed; neural φ drifts (O5). | **Out of scope.** |
| A12 | Zhu Thm 3.9 already shows MLE→bad policy. | Different mechanism: endogenous concentration under windowed soft BT. |
| A13 | Closed-loop Mistake failed to drift — so C1 is wrong. | **O36:** mechanism in this toy requires soft BT, not Walker’s hard Mistake. Do not claim Mistake reproduction. |
| A14 | “κ before regret” could be definitional / zero. | **O37 / H2 FAIL:** lead=0 for all η∈{0.05…1} at BT β=0.25. Abrupt and gradual both fail. |
| A15 | κ-triggered queries save budget with equal regret. | **H3 FAIL:** adaptive matches fixed regret but does not beat random_trigger; κ rarely exceeds κ* in high-d. |
| A16 | Soft BT β=0.25 is not a B-Pref teacher anyone uses. | **Limitation.** Maps to Stoc with small `teacher_beta`. Walker primary is Mistake. H1 explains the gap; does not excuse overclaim. |

## What a hostile reviewer should still reject

- Claiming the static Prop. is the novel closed-loop theorem.
- Claiming T1 covers Mistake, or that Walker Mistake is explained by the BT-drift toy.
- Claiming steer ≻ cross_random, or that κ leads regret / triggers useful queries, from this package.
- Claiming H2/H3 PASS.
