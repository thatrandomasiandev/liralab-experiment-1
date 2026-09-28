# C3 PLAN — pre-registered toy questions (2026-09-28)

**Status:** PRE-REGISTERED before H1–H4 runs.  
**Repo paths:** `results/theory/` only (+ theory rows of `results/review/OBJECTIONS.md`).  
**Forbidden:** Phase 1 / base-rate / held-out GPU output; job submit; push; inventing numbers.  
**Protocol:** ≥40 seeds/cell, bootstrap 95% CIs, fixed seed base `20260928`, figures `results/theory/figures/c3_*.png`.

**Prior context (commits `2cbf1b9`, `a11af32`):** steer ≈ cross_random (NO_SEPARATION); κ lead = 0 under abrupt soft/BR; Mistake drift_frac = 0 while BT β=0.8 windowed drift_frac ≈ 0.75.

---

## Shared constants (locked)

| Symbol | Value | Meaning |
|--------|-------|---------|
| α | 0.3 | BR / soft quirk threshold |
| c | α = 0.3 | true regret of quirk corner |
| κ* | 0.5 | pre-registered κ threshold |
| regret_fire | 0.5 · c = 0.15 | regret threshold for “lead” |
| N_SEEDS | 40 | seeds per cell |
| N_ROUNDS | 10 | closed-loop rounds (unless noted) |
| N_pairs | 24 (2d) / 60 (high-d) | pairs per round |
| q_max | 0.3 | cross-time fraction for adaptive / fixed_cross |
| RNG_MASTER | 20260928 | seed base |

PASS/FAIL evaluated **only** against the criteria below. No post-hoc threshold edits.

---

## H1 — Teacher discrimination explains Mistake vs BT

### Claim
Hard-label teachers keep Fisher information accruing along the drift direction even when \(|\Delta\phi_2|\) is tiny (label sign still correct) → no finite-information regime. Soft BT teachers give near-coin-flip labels on tiny differences → information stays bounded → absorption possible.

### Theory ask
In the linear model with margin \(m = \theta^\star{}^\top\Delta\phi\) and focus on coordinate \(e_2\) with \(\Delta\phi_2 = \delta\):

Prove or disprove: Fisher information per pair about \(\theta_2\) as a function of \(|\delta|\) for
- (a) BT with temperature/scale \(\beta\) (B-Pref: `teacher_beta > 0`);
- (b) deterministic teacher + Mistake flips \(\varepsilon\);
- (c) Equal / threshold teacher that answers tie/skip below a margin;
- (d) BT + Mistake.

Under (b)/(d) the MLE likelihood is **misspecified** relative to BT — state the implication (direction recovery vs Zhu Lemma 3.1 rates). Mark unread proofs **UNVERIFIED**.

### B-Pref teacher map (`BPref/reward_model.py` `get_label`)

| Toy teacher | B-Pref knobs | Code behaviour |
|-------------|--------------|----------------|
| Stoc / BT(β) | `teacher_beta > 0` | `r_hat *= teacher_beta`; `labels ~ Bernoulli(softmax)` |
| Mistake | `teacher_beta=-1`, `teacher_eps_mistake=ε` | rational hard label, then flip w.p. ε |
| Equal | `teacher_thres_equal > 0` | `labels[margin_index] = -1` |
| Skip | `teacher_thres_skip > 0` | drop queries with `max_r ≤ thres` |
| Myopic | `teacher_gamma < 1` | discounted segment sums before labeling |
| BT+Mistake | `teacher_beta>0` and `eps_mistake>0` | BT sample then flip |

Quoted from `get_label` (L588–638):

```python
# skip the query
if self.teacher_thres_skip > 0:
    ...
# equally preferable
margin_index = (np.abs(sum_r_t_1 - sum_r_t_2) < self.teacher_thres_equal).reshape(-1)
...
rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
if self.teacher_beta > 0:  # Bradley-Terry rational model
    r_hat = ... * self.teacher_beta
    ent = F.softmax(r_hat, dim=-1)[:, 1]
    labels = torch.bernoulli(ent).int().numpy()...
else:
    labels = rational_labels
# making a mistake
noise_index = rand_num <= self.teacher_eps_mistake
labels[noise_index] = 1 - labels[noise_index]
# equally preferable
labels[margin_index] = -1
```

### Simulation
Closed-loop windowed 2d, init \(\hat\theta=(1,0.8)\), soft policy as in `sim_separation.py`:

- BT \(\beta \in \{0.25, 0.5, 1, 2, 4, 8, \infty\}\) (\(\infty\) = deterministic hard labels, ε=0);
- Mistake \(\varepsilon \in \{0, 0.1, 0.2, 0.3\}\) (hard + flips);
- Equal thresholds \(\tau_{\mathrm{eq}} \in \{0.05, 0.15, 0.30\}\) (skip/tie pairs with \(|m|<\tau\); remaining labeled hard);
- BT+Mistake: \(\beta\in\{1,4\}\) × \(\varepsilon\in\{0.1,0.2\}\).

Report `drift_frac` with bootstrap 95% CIs.

### PASS / FAIL
**PASS** if `drift_frac` rises monotonically (non-decreasing in the ordered sense below, allowing CI noise of ±0.05 on adjacent cells) as the teacher loses discrimination on small differences:
- BT: as \(\beta\) **decreases** (softer), drift_frac nondecreasing;
- Mistake: as \(\varepsilon\) increases, drift_frac nondecreasing **or** stays near 0 (if hard labels still identify) — then FAIL the “discrimination ⇒ drift” claim for Mistake unless Equal shows the pattern;
- Equal: as \(\tau_{\mathrm{eq}}\) **increases** (more ties on small margins), drift_frac nondecreasing.

Primary ordered axis for the headline PASS: **BT \(\beta\) sweep**. Secondary axes reported honestly.

---

## H2 — κ can lead regret under gradual updates

### Claim
Under small-step policy updates, κ crosses 0.5 **before** regret crosses \(0.5\cdot c\).

### Design
Replace abrupt soft/BR with entropy-regularized soft BR blended with previous policy:
\[
\pi_{t+1} = (1-\eta)\,\pi_t + \eta\,\mathrm{softmax}(\hat r/\tau_{\mathrm{pol}}).
\]
Sweep \(\eta \in \{0.05, 0.1, 0.2, 0.4, 0.8, 1.0\}\). Teacher: BT at a \(\beta\) with windowed drift_frac ≥ 0.5 from H1 (fallback β=0.8 / construction default if needed). Init \(\hat\theta=(1,0.8)\), windowed only.

Lead time = `(first round regret ≥ 0.15) − (first round κ ≥ 0.5)`; report mean lead and CI among seeds where **both** fire; also frac(lead>0).

### PASS / FAIL
**PASS** if mean lead > 0 with CI entirely above 0 for a **non-trivial** range of η (at least two consecutive η values in the sweep). Report ranges where lead ≤ 0.

---

## H3 — κ-triggered cross-time querying beats fixed cross-time at equal effectiveness

### Arms (equal total budget \(N\) pairs/round)
1. **fixed_cross:** \(q=0.3\) every round;
2. **adaptive:** \(q_t = q_{\max}\cdot\mathbf{1}[\kappa_t > \kappa^\star]\) with \(q_{\max}=0.3\), \(\kappa^\star=0.5\); unused budget → windowed;
3. **adaptive_random_trigger:** same **number of cross-time rounds** as adaptive (matched per seed via adaptive’s trigger mask shuffled / random rounds with same count), control for “κ timing matters”.

### Metrics
Final regret, drift_frac, total cross-time pairs used. \(d\in\{8,32\}\). Teacher: BT at β with drift_frac ≥ 0.5 from H1.

### PASS / FAIL
**PASS** if all of:
1. adaptive matches fixed_cross on regret: CI of (adaptive − fixed) within \(\pm 0.02\);
2. adaptive uses ≤ 50% of the cross-time pairs of fixed_cross (mean total cross pairs);
3. adaptive beats adaptive_random_trigger on regret: CI of (random − adaptive) excludes 0 and mean > 0.

Else **FAIL** (state which clause failed).

---

## H4 — Endogenous entry basin

### Claim
Drift probability is a function of initial \(\hat\theta_2/\hat\theta_1\) and teacher β.

### Design
Grid: \(\beta_{\mathrm{init}} = \hat\theta_2/\hat\theta_1 \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0\}\) × BT \(\beta_{\mathrm{teach}} \in \{0.5, 1, 2, 4, \infty\}\), closed-loop windowed, soft/gradual η from H2 if H2 PASSes else abrupt soft as baseline. Report drift_frac heatmaps.

### Theory
Prove any sufficient condition for entry (e.g. exact-BR: \(\hat\theta_2 > \alpha\hat\theta_1\) ⇒ absorb in one step — already T2-dyn). Soft SGD endogenous entry otherwise **UNVERIFIED**.

### PASS / FAIL
No binary paper-claim PASS. **Deliverable PASS** if heatmap + any proven sufficient condition are written; mark remainder UNVERIFIED. **Science FAIL** only if basin is flat/noise (no structure) under ≥40 seeds — then say so.

---

## Objection rows to add after runs

| ID | Text |
|----|------|
| O36 | Mechanism doesn’t occur under scripted Mistake teacher in the toy |
| O37 | κ gives no lead time under abrupt policy updates |

Update `SUMMARY.md`, `ATTACKS.md`, theory rows of `OBJECTIONS.md` after runs. Final commit message:

`Theory C3: teacher discrimination, κ lead under gradual updates, κ-triggered queries, entry basin.`

---

## Pre-run checklist

- [x] This file written and committed **before** H1–H4 execution.
- [ ] `.gitignore` covers `results/theory/*.{aux,fdb_latexmk,fls,out,toc}`.
- [ ] Runs use fixed seeds; results written to `sim_c3_summary.json` + figures.
- [ ] No Phase 1 GPU peeking.
