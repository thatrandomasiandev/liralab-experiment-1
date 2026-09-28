# ATTACKS — theory package (T1–T4)

Hostile-reviewer attacks on every load-bearing assumption. Answers or honest limitations only.

| # | Attack | Answer / limitation |
|---|--------|---------------------|
| A1 | T1 is not new; soft \(U\) is Zhu posterior variance. | **Agree.** T1 is cited reuse of Zhu–Jordan–Jiao 2023 Lemma 3.1 + Cauchy width. Novelty starts at T2. Aligns with `NOVELTY_VERDICT.md`. |
| A2 | T2 is a contrived 2-D toy, not PEBBLE. | **Limitation, stated.** T2 is an *existence / mechanism* construction under numbered assumptions (linear features, exact BR, exact within-window null on feature 2). It does **not** prove Walker collapse. Neural PEBBLE needs Phase 1 κ kill-test. |
| A3 | Exact \(\mathrm{Var}(\Phi_2)=0\) in the window is unrealistic. | **Limitation.** Soft-null (\(f_2\) small, not zero) is the PEBBLE regime. Prop. τ-sensitivity covers soft null; exact null is the clean separation. Soft-null finite-sample separation constants are **UNVERIFIED**. |
| A4 | Exact best response ≠ SAC / softmax NPG. | **Limitation.** Policy oracle is exact BR (or temp→0 softmax). SAC entropy and function approx can mask or amplify unchecked gain (O27). Theory does not claim SAC dynamics. |
| A5 | Mistake-ε teacher ≠ BT likelihood in Zhu’s proof. | **UNVERIFIED** as verbatim Zhu lemma. Sim uses BT labels. Mistake flips marked UNVERIFIED for T1 inheritance. |
| A6 | Warm-start \(\hat\theta_2=\beta\) with no ridge pull is protocol-dependent. | **Honest.** Lemma on \(\hat\theta_2\) persistence uses PEBBLE-relevant warm-start + zero Fisher on \(e_2\). Strong ridge-to-zero can shrink \(\hat\theta_2\) without data; then T2 needs early noise to re-seed \(\hat\theta_2\neq 0\). |
| A7 | Held-out pairs from the same window make “Bayes accuracy” a weak bar (~0.54 with σ=0.25). | **Not a bug.** Claim is accuracy *gap to Bayes* ≈0, not absolute accuracy ≈1. Absolute accuracy is low because BT noise on small margins — same for \(\theta^\star\). |
| A8 | At large \(N\), cross-random also drives regret→0 — so steering is pointless. | **Expected.** Thm O9 proves steer dominates on \(\mathbb{E}[(\Sigma_D)_{22}]\) whenever \(p_{\mathrm{span}}<1\); asymptotic vanishing for any positive spanning rate is consistent. Sim: at \(N=200\) both near 0; at \(N=24\) steer regret 0.083 < cross_rand 0.128 (n=40). Method claim still needs PEBBLE equal-budget pilot (O9 empirics). |
| A9 | Finite-sample \(C_1,C_2\) in T3 are UNVERIFIED. | **Agree.** Asymptotic \(\mathrm{Reg}\to 0\) given Zhu lemma is the proven statement; constants not optimized. |
| A10 | κ depends on τ (O4) — artifact. | **Closed in exact-null T2:** \(\kappa(\tau)\equiv 1\) for all \(\tau>0\) when \(f_2=0\) and \(m\parallel e_2\). Soft-null: \(\kappa=\tau/(\lambda_m+\tau)\) monotone in τ; EB-τ still needed for neural RMs (agent D). |
| A11 | Features φ fixed; neural last-layer φ drifts (O5). | **Out of scope for this package.** Linear known-φ model only. O5 owned by probe agent. |
| A12 | Zhu Thm 3.9 already shows MLE→bad policy. | **Different mechanism.** Zhu: fixed bad offline coverage. T2: coverage *collapses endogenously* because windowed queries track BR into the null. Cite both; do not equate. |
| A13 | Admissible set \(\psi_1\le 1-\alpha\psi_2\) smuggles the cost of the quirk. | **Intentional.** Without a tradeoff, maximizing \(\hat\theta_2\) need not hurt true return. The construction encodes “quirk costs progress,” matching the plan’s 2-D story. |
| A14 | Simulation freezes null coordinate in windowed MLE — circular. | **Implements the theory protocol** (zero Fisher ⇒ no data gradient on \(\theta_2\)). Without freeze, float error can leak tiny \(F_{22}\) and slowly shrink \(\theta_2\); we document the freeze flag. |

## What a hostile reviewer should still reject

- Claiming T2 proves Walker seed-12348 collapse.
- Claiming T1 is a new lemma.
- Claiming finite-sample steering sample complexity with explicit universal constants (UNVERIFIED).
- Claiming neural κ is τ-invariant (only exact-null linear case is).
