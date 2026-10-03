# Zhou & Bıyık 2026 — PreferenceEKF / subspace inference (SAME LAB — O30)

**Citation:** Zhou, Bıyık. *Subspace Inference Enables Efficient Active Reward Learning from Preferences.* TMLR 09/2026. arXiv:2609.04066.  
**PDF:** `pdfs/zhou2026_preferenceekf.pdf` (full-read).  
**Authors:** USC Bıyık lab (Erdem Bıyık). **Extra care:** same lab as Joshua’s group affiliation path.  
**Quality:** trust (TMLR; clear method + D4RL empirics).

## Setting

**Offline / pool-based** active preference learning for neural RMs on D4RL / V-D4RL trajectories. Goal: scalable Bayesian uncertainty for **InfoGain / disagreement / entropy** acquisition. Then label offline dataset with learned RM and run **IQL** (offline RL) — **not** closed-loop online PbRL with a sliding query window.

## Exact claims

1. PreferenceEKF: extended Kalman filter in a learned **low-dimensional NN parameter subspace** \(z\) with affine map \(\theta(z)=Az+\theta^\*\); sequential Bayesian update after each preference.
2. Enables sampling many RMs for InfoGain (Bıyık et al. 2020) without DeepEnsemble cost; better runtime scaling with model size and sample count.
3. Competitive preference accuracy / calibration vs Bayesian deep-learning baselines; competitive offline RL returns when RM labels IQL.
4. Ablations on subspace construction; InfoGain beats disagreement/entropy for active variants in their appendix.

## Soft uncheckedness link (plan §3.4)

Their posterior covariance \(\Sigma_i\) in subspace is a sequential Bayesian estimate of parameter uncertainty — same *family* as Laplace / Gaussian BT posterior variance that justifies our soft \(U=\tau(F+\tau I)^{-1}\). They use that uncertainty for **classical acquisition** (InfoGain), not for measuring unchecked *policy-movement* gain.

## Overlap with our C1 / C2 / C3

| Claim | Overlap | Verdict |
|-------|---------|---------|
| Soft \(U\) / posterior variance | **partial — shared toolkit** | Do **not** claim soft uncheckedness operator as novel vs PreferenceEKF / Bayesian pref learning. Cite PreferenceEKF as scalable provider of \(U\). |
| **C1** closed-loop windowed on-policy drift | **none** | Offline pool; no SAC loop; no sliding max_size window; no theorem that optimiser walks into D⊥. |
| **C2** κ | **none** | No unchecked-gain share along policy drift \(m\). |
| **C3** drift steering | **partial acquisition family, different score** | Active learning via InfoGain/disagreement ≠ \(|\langle\Delta g, Um\rangle|\) on archive×current pairs. |

## O30 verdict: **complement** (not conflict; optional merge of *implementation*)

- **Conflict?** No — different problem (offline active pref + offline RL vs online PEBBLE closed-loop drift).
- **Complement:** Yes — PreferenceEKF can *supply* calibrated \(U\); we supply mechanism + κ + drift-span queries.
- **Merge?** Only at engineering level (use PreferenceEKF posterior for \(U\)). Do **not** merge paper claims into one contribution without PI/postdoc OK; cite as concurrent same-lab work and carve the online closed-loop diagnostic/steer delta explicitly.

## Same-lab citation hygiene

Intro must name PreferenceEKF early, credit subspace Bayesian filtering, and state non-claims: we do not invent EKF subspace inference or InfoGain acquisition.

## Overlap with gauge claims A / B / C / memorization (2026-10-03)

Same-lab. TMLR 09/2026, arXiv:2609.04066. Quotes from `pdfs/zhou2026_preferenceekf.pdf`.

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **none** | Active learning on an offline pool (D4RL / V-D4RL), then IQL. No sliding on-policy window and no claim about a progress direction. |
| **B** | **partial toolkit** | PreferenceEKF tracks a posterior in a learned subspace so that InfoGain can be computed (Abstract, p. 1; InfoGain definition, p. 4). Posterior variance is uncertainty over parameters. χ is the effect of the preference-feasible set on one policy’s episode ranking. A wide posterior is not that effect, and InfoGain spends labels χ is not allowed to spend. |
| **C** | **none** | They do not constrain the downstream policy. The policy is IQL on labels from the learned RM. |
| **Memorization** | **none** | |

Do not describe χ as “what PreferenceEKF already estimates.”

