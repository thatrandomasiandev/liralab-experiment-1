# ATTACKS — theory package (revised)

Hostile-reviewer attacks. Answers or honest limitations only.

| # | Attack | Answer / limitation |
|---|--------|---------------------|
| A1 | T1 is not new; soft \(U\) is Zhu posterior variance. | **Agree.** Cited reuse of Zhu–Jordan–Jiao 2023 Lemma 3.1. |
| A2 | Old T2 assumed the drift (Ass:window) / single-shot from drifted policy — that is static ID, not C1. | **Agree — fixed.** Renamed to **Proposition (post-drift static separation)**. O6 reopened to **partial**. Real C1 = T2-dyn (absorption + rate); endogenous entry **UNVERIFIED**. |
| A3 | Exact \(\mathrm{Var}(\Phi_2)=0\) is unrealistic. | **Limitation** of the static Prop. Soft policies in closed-loop sim have small but nonzero variance. |
| A4 | Exact BR ≠ SAC. | **Limitation.** T2-dyn BR absorption uses exact BR; soft-policy sim uses temperature softmax. SAC entropy (O27) out of scope. |
| A5 | Mistake-ε ≠ BT likelihood in Zhu. | **UNVERIFIED** as Zhu lemma. Walker uses `teacher_beta=-1` + Mistake. Closed-loop Mistake \(\varepsilon\in\{0.1,0.2\}\): **no** high windowed drift rate in this toy — do not claim transfer. |
| A6 | In \(d=2\), any cross-time pair spans the null — steer cannot beat random. | **Agree.** Equal-composition high-\(d\) test required for O9. |
| A7 | Prior sim gave steer all \(N\) spanning pairs vs cross mixing — unfair vs Walker prereg. | **Fixed.** All arms use equal \(q\cdot N\) cross-time + \((1-q)N\) windowed; steer scores a \(10\times\) pool then takes top \(qN\). |
| A8 | Steer ≻ cross_random is the method claim. | **Not supported** in linear high-\(d\) toy (\(d\in\{8,32,128\}\), \(q\in\{0.1,0.3\}\), \(N\in\{30,60\}\), multi-drift init, \(n=40\)): verdict **NO_SEPARATION**; CIs include 0; point estimates favor cross. **C3 reframes to cross-time queries** unless Walker pilot separates them. Do not tune until steer wins. |
| A9 | Finite-sample T3 constants UNVERIFIED. | **Agree.** Asymptotic \(q>0\Rightarrow\mathrm{Reg}\to0\) only. |
| A10 | κ depends on τ (O4). | Exact-null: \(\kappa\equiv1\) ∀τ (**proven**). Soft-null: monotone in τ. Neural EB-τ = probe D. |
| A11 | Features φ fixed; neural φ drifts (O5). | **Out of scope** (linear known-φ). |
| A12 | Zhu Thm 3.9 already shows MLE→bad policy. | Different mechanism: Zhu = fixed bad coverage; T2-dyn = endogenous concentration under windowed queries. |
| A13 | Closed-loop Mistake failed to drift — so C1 is wrong. | **Limitation of the toy / soft dynamics**, not a Walker falsification. Report plainly; do not overclaim Mistake reproduction. |
| A14 | “κ before regret” could be definitional. | In BT \(\beta=0.8\) windowed, frac κ-before-regret order = 1.00, but **mean lead = 0 rounds** (same-round fire). Timing check, not causal proof. |

## What a hostile reviewer should still reject

- Claiming the static Prop. is the novel closed-loop theorem.
- Claiming T1 is new or that Mistake is covered by Zhu Lemma 3.1 without a proof.
- Claiming steer ≻ cross_random from this theory package.
- Claiming Walker-12348 is proven by T2-dyn.
