# Theory package SUMMARY (revised 2026-09-28)

**Commit target:** `Theory: closed-loop drift theorem, high-d steering test, Mistake-noise check.`  
**Paths:** `theory.tex` (+ `theory.pdf`), `sim_separation.py`, `figures/`, `ATTACKS.md`, this file.  
**Novelty framing:** T1 = Zhu reuse; old “T2” demoted to post-drift static Prop.; C1 = T2-dyn (partially proven).

---

## Item 3 FIRST — Does steer beat cross_random in high d?

**No.** Equal composition \(q=0.3\), same \(N\), \(n=40\) seeds.

| d | regret windowed | regret cross_rand | regret audit | regret steer | cross−steer mean [CI] | CI excludes 0? | Verdict |
|---|-----------------|-------------------|--------------|--------------|----------------------|----------------|---------|
| 8 | 0.159 [0.147,0.172] | 0.130 [0.116,0.145] | 0.131 [0.118,0.144] | 0.139 [0.126,0.152] | −0.008 [−0.031,0.013] | **no** | **NO_SEPARATION** |
| 32 | 0.160 [0.148,0.173] | 0.131 [0.118,0.143] | 0.136 [0.124,0.150] | 0.139 [0.124,0.153] | −0.008 [−0.027,0.012] | **no** | **NO_SEPARATION** |
| 128 | 0.217 [0.194,0.238] | 0.201 [0.183,0.217] | 0.206 [0.188,0.223] | 0.206 [0.186,0.223] | −0.005 [−0.031,0.023] | **no** | **NO_SEPARATION** |

Point estimates slightly favor **cross_random** over steer (negative cross−steer).  
**Implication for C3 / method claim:** under this linear toy with equal \(q\cdot N\) composition, C3 reduces to **“spend budget on cross-time pairs”**; scoring by \(|\langle\Delta\phi,Um\rangle|\) does **not** beat uniform archive–current pairs. Walker method prereg must treat steer≻cross_random as an open empirical bet, not a theory consequence. Reframe method story accordingly.

---

## Item 1 — Dynamic theorem status

| Claim | Status |
|-------|--------|
| T1 Zhu Lemma 3.1 | Cited reuse |
| T1 under Mistake (Walker teacher) | **UNVERIFIED** as Zhu instance; sim support only |
| Prop. (post-drift static separation) | **PROVEN** (was mislabeled T2) |
| T2-dyn BR absorption once \(\hat\theta_2>\alpha\hat\theta_1\) | **PROVEN** |
| T2-dyn finite-info / rate condition | **PROVEN** (summable \(V_t\) ⇒ non-vanishing width) |
| T2-dyn endogenous entry into failure from arbitrary pre-drift SGD+SAC | **UNVERIFIED** |
| Cross-time \(q>0\) ⇒ linear info ⇒ recovery (asymp.) | **PROVEN** given T1 |
| Steer ≻ cross_rand (high \(d\)) | **Not supported** by sim (above) |

O6 stays **partial**: closed-loop C1 has a proven absorption + rate skeleton, not a full PEBBLE existence theorem.

---

## Closed-loop simulation (primary; \(n=40\))

Soft policy, \(N=24\) pairs/round, \(T=10\), \(q=0.3\) for cross/steer.

### BT, init \(\beta=0.8>\alpha\)

| Arm | Drift frac | Final regret | Final κ | κ before regret rise |
|-----|------------|--------------|---------|----------------------|
| windowed | **0.70** | 0.219 [0.190,0.247] | 1.000 | **1.00** |
| cross_random | 0.03 | 0.022 [0.011,0.034] | ≈0 | — |
| steer | 0.07 | 0.042 [0.024,0.063] | 0.073 | — |

### BT, init \(\beta=0.1<\alpha\)

| Arm | Drift frac | Final regret |
|-----|------------|--------------|
| windowed | 0.28 | 0.112 [0.085,0.142] |
| cross_random | 0.07 | 0.044 [0.025,0.066] |
| steer | 0.12 | 0.055 [0.030,0.083] |

### Mistake \(\varepsilon=0.2\), init \(\beta=0.8\)

| Arm | Drift frac | Final regret |
|-----|------------|--------------|
| windowed | **0.00** | 0.037 [0.037,0.037] |
| cross_random | 0.00 | 0.020 [0.016,0.024] |
| steer | 0.03 | 0.037 [0.026,0.048] |

**Plain reading:** under BT + high init bias, windowed closed-loop drifts often and κ rises before regret. Under Mistake \(\varepsilon=0.2\) in this soft-policy toy, windowed did **not** produce high drift rates (unlike Walker). Do not claim Mistake reproduces T2-dyn absorption here — mark as sim limitation / UNVERIFIED transfer.

---

## Single-shot secondary (post-drift static Prop.; equal composition)

| Arm | Regret | Acc−Bayes | κ |
|-----|--------|-----------|---|
| windowed | **0.300** \(=c\) | 0.000 | 1.000 |
| cross_random | 0.083 [0.045,0.128] | 0.000 | — |
| audit | 0.083 [0.045,0.128] | 0.000 | — |
| steer | 0.120 [0.075,0.165] | 0.000 | ≈0 |

Again: cross_random ≤ steer on regret (CIs overlap). Static Prop. windowed: acc=Bayes, regret\(=c\).

---

## latexmk

- **Success:** yes — `theory.pdf` (5 pp).
- **Warnings:** none (hyperref `\texorpdfstring` on theorem titles; `\ind` removed).

---

## Ready / Not evidence / To claim

1. **Ready:** Demotion of static Prop.; T2-dyn absorption + rate theorems; honest O9 high-d **NO_SEPARATION**; closed-loop BT drift evidence with κ-before-regret.
2. **Not evidence yet:** Walker neural κ; Mistake⇒drift in the toy; steer≻cross on Walker; endogenous soft-SGD entry theorem.
3. **To claim C3 as “steer”:** need Walker equal-budget pilot where steer−cross CI excludes 0; otherwise reframe C3 as cross-time querying.
