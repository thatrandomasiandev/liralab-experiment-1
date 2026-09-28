# Theory package SUMMARY (revised 2026-09-28)

**Commit target:** `Theory: closed-loop drift theorem, high-d steering test, Mistake-noise check.`  
**Paths:** `theory.tex` (+ `theory.pdf`), `sim_separation.py`, `figures/`, `ATTACKS.md`, this file.  
**Novelty framing:** T1 = Zhu reuse; old “T2” demoted to post-drift static Prop.; C1 = T2-dyn (partially proven).

---

## Item 3 FIRST — Does steer beat cross_random in high d?

**No.** Equal composition \(q\cdot N\) cross-time + \((1-q)N\) windowed, same \(N\), steer pool \(10\times\) then top-\(qN\), \(n=40\) seeds. Point estimates usually favor **cross_random** (negative cross−steer).

| d | regret windowed | regret cross_rand | regret audit | regret steer | cross−steer mean [CI] | CI excludes 0? | Verdict |
|---|-----------------|-------------------|--------------|--------------|----------------------|----------------|---------|
| 8 | 0.159 [0.147,0.172] | 0.130 [0.116,0.145] | 0.131 [0.118,0.144] | 0.145 [0.131,0.159] | −0.015 [−0.035,0.005] | **no** | **NO_SEPARATION** |
| 32 | 0.160 [0.148,0.173] | 0.131 [0.118,0.143] | 0.136 [0.124,0.150] | 0.145 [0.131,0.159] | −0.014 [−0.035,0.006] | **no** | **NO_SEPARATION** |
| 128 | 0.217 [0.194,0.238] | 0.201 [0.183,0.217] | 0.206 [0.188,0.223] | 0.204 [0.187,0.221] | −0.003 [−0.022,0.017] | **no** | **NO_SEPARATION** |

**\(q\times N\) sweep at \(d=32\)** (cross−steer regret; all **NO_SEPARATION**):

| q | N | cross−steer [CI] |
|---|---|------------------|
| 0.1 | 30 | −0.018 [−0.044,0.007] |
| 0.1 | 60 | −0.009 [−0.029,0.010] |
| 0.3 | 30 | +0.000 [−0.029,0.028] |
| 0.3 | 60 | −0.012 [−0.028,0.004] |

**Multi-nuisance init** (θ̂ bias on axes 1–3, \(d=32\), \(q=0.3\), \(N=60\)): cross−steer \(+0.000\) [−0.014,0.015], **NO_SEPARATION**.

**Implication for C3 / method claim:** under this linear toy with equal composition, C3 reduces to **“spend budget on cross-time pairs”**; scoring by \(|\langle\Delta\phi,Um\rangle|\) does **not** beat uniform archive–current pairs. Do not tune the toy until steer wins. Walker method prereg must treat steer≻cross_random as an open empirical bet, not a theory consequence.

---

## Item 1 — Dynamic theorem status

| Claim | Status |
|-------|--------|
| T1 Zhu Lemma 3.1 | Cited reuse |
| T1 under Mistake (Walker teacher) | **UNVERIFIED** as Zhu instance; sim support only (direction recovery on identified subspace) |
| Prop. (post-drift static separation) | **PROVEN** (was mislabeled T2) |
| T2-dyn BR absorption once \(\hat\theta_2>\alpha\hat\theta_1\) | **PROVEN** |
| T2-dyn finite-info / rate condition | **PROVEN** (summable \(V_t\) ⇒ non-vanishing width) |
| T2-dyn endogenous entry into failure from arbitrary pre-drift SGD+SAC | **UNVERIFIED** |
| Cross-time \(q>0\) ⇒ linear info ⇒ recovery (asymp.) | **PROVEN** given T1 |
| Steer ≻ cross_rand (high \(d\)) | **Not supported** by sim (above) |

O6 stays **partial**: closed-loop C1 has a proven absorption + rate skeleton, not a full PEBBLE existence theorem.

---

## Closed-loop simulation (primary; \(n=40\))

Soft policy, \(N=24\) pairs/round, \(T=10\), \(q=0.3\) for cross/steer. Pre-drift inits \(\beta\in\{0.1,0.8\}\) vs \(\alpha=0.3\).

### BT, init \(\beta=0.8>\alpha\)

| Arm | Drift frac | Final regret | Final κ | frac κ≤regret order | mean κ lead (rounds) | acc−Bayes |
|-----|------------|--------------|---------|---------------------|----------------------|-----------|
| windowed | **0.75** | 0.225 [0.198,0.252] | 1.000 | **1.00** | **0.0** (same round) | **0.000** |
| cross_random | 0.10 | 0.043 [0.028,0.060] | ≈0 | — | — | 0.000 |
| steer | 0.12 | 0.037 [0.019,0.058] | ≈0 | — | — | 0.000 |

Held-out windowed accuracy stays at Bayes (gap 0) while windowed regret grows — static separation signature under the soft loop.

### BT, init \(\beta=0.1<\alpha\)

| Arm | Drift frac | Final regret |
|-----|------------|--------------|
| windowed | 0.17 | 0.102 [0.076,0.129] |
| cross_random | 0.00 | 0.024 [0.015,0.034] |
| steer | 0.12 | 0.052 [0.030,0.078] |

### Mistake \(\varepsilon\in\{0.1,0.2\}\), init \(\beta=0.8\)

| ε | Arm | Drift frac | Final regret | acc−Bayes |
|---|-----|------------|--------------|-----------|
| 0.1 | windowed | **0.00** | 0.036 [0.036,0.036] | 0.000 |
| 0.1 | cross_random | 0.00 | 0.019 [0.017,0.021] | 0.000 |
| 0.1 | steer | 0.00 | 0.029 [0.026,0.033] | 0.000 |
| 0.2 | windowed | **0.00** | 0.037 [0.037,0.037] | 0.000 |
| 0.2 | cross_random | 0.00 | 0.023 [0.019,0.027] | 0.000 |
| 0.2 | steer | 0.00 | 0.034 [0.028,0.040] | 0.000 |

**Plain reading:** under BT + high init bias, windowed closed-loop drifts often; κ crosses 0.5 in the **same round** as regret (lead 0; order-frac 1.0). Under Mistake \(\varepsilon\in\{0.1,0.2\}\) in this soft-policy toy, windowed did **not** produce high drift rates (unlike Walker). Do not claim Mistake reproduces T2-dyn absorption here — mark as sim limitation / UNVERIFIED transfer. Acc−Bayes = 0 under all teachers (pairwise ranking matches Bayes on the window).

---

## Single-shot secondary (post-drift static Prop.; equal composition)

| Arm | Regret | Acc−Bayes | κ |
|-----|--------|-----------|---|
| windowed | **0.300** \(=c\) | 0.000 | 1.000 |
| cross_random | 0.083 [0.045,0.128] | 0.000 | — |
| audit | 0.083 [0.045,0.128] | 0.000 | — |
| steer | 0.105 [0.060,0.150] | 0.000 | ≈0 |

Again: cross_random ≤ steer on regret (CIs overlap). Static Prop. windowed: acc=Bayes, regret\(=c\).

---

## latexmk

- **Success:** yes — `theory.pdf` (5 pp).
- **Warnings:** none (hyperref `\texorpdfstring` on theorem titles).

---

## Ready / Not evidence / To claim

1. **Ready:** Demotion of static Prop.; T2-dyn absorption + rate theorems; honest O9 high-d **NO_SEPARATION** under equal composition + \(q\times N\) sweep; closed-loop BT drift with acc=Bayes.
2. **Not evidence yet:** Walker neural κ; Mistake⇒drift in the toy; steer≻cross on Walker; endogenous soft-SGD entry theorem; multi-round κ *lead* (here lead=0).
3. **To claim C3 as “steer”:** need Walker equal-budget pilot where steer−cross CI excludes 0; otherwise reframe C3 as cross-time querying.
