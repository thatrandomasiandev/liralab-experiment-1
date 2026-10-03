# Novelty verdict — gauge-neutral preference RL

**Date:** 2026-10-03  
**Claims:** A diagnosis, B detector χ, C neutral correction, as stated in `results/GAUGE_NEUTRAL_CASE.md`. Plan B is the memorization-plus-variability reading in `results/GAUGE_MEMORIZATION_RESULTS.md`.  
**Sources:** full-read notes in `results/review/lit/` except the two files marked abstract-only (`pappu2024_rlhf_memorization.md`, `rashomon_sequential2025.md`). Search trail: `results/review/lit/SEARCH_LOG_GAUGE.md`.

---

## 1. Full pre-emption

**No paper read here fully pre-empts A, B, or C.**

A full pre-emption would be a paper that already states the claim, in this setting or in a setting that strictly contains it. None does.

- **A is not pre-empted.** Skalse et al. (ICML 2023) prove that infinite preference data cannot separate rewards that induce the same comparisons, and they stop at that invariance. They write that they have not characterized comparisons restricted by trajectory length, which is the mathematical slot a sliding on-policy window would occupy, and they do not fill it. D’Amour et al. (2020) and Eisenstein et al. (COLM 2024) own “equal held-out performance, different behavior once you leave the training distribution.” Eisenstein’s stated cause is distribution shift during alignment. The gauge diagnosis is that the unidentified direction is the policy’s own progress, because both segments in a PEBBLE window share it and the likelihood only sees differences. That sentence is not in those papers.
- **B is not pre-empted.** Marx et al. (ICML 2020) and Hsu & Calmon (NeurIPS 2022) measure how far ε-accurate classifiers disagree on individual labels or class scores. InfoRM’s Cluster Separation Index measures latent outliers of one bottleneck reward model during LLM RLHF. EvalStop stops jobs when downstream eval scores decline. None of these is a search, at the reward-model freeze, for a preference-feasible perturbation that reorders the current policy’s episodes, scored without new labels and without ground-truth return. arXiv queries `Rashomon AND reward` and `Rashomon AND RLHF` returned no papers.
- **C is not pre-empted.** AdvPO, APPO, Zhan et al. (FREEHAND), and POWER are worst-case. AdvPO says so: both their method and per-sample uncertainty penalties “adopt a pessimistic approach.” APPO’s adversary minimizes reward on the policy’s mass subject to a penalty toward the preference MLE. FREEHAND plans against the worst reward in a likelihood sublevel set. POWER maximizes a robust reward. A constraint that the update change expected return by zero along one unidentified direction, and not along the identified ones, is not any of these.

The static fact underneath A is pre-empted, and claiming it would be a desk reject. Preferences identify rewards only through differences. That is Skalse’s invariance for trajectory comparisons, Zhu, Jordan & Jiao’s confidence set (existing note `lit/zhu2023.md`), and FREEHAND’s likelihood sublevel set. It is not a contribution of this proposal.

---

## 2. What is new

Three pieces, and only these, are not owned by the papers above.

**A, the dynamic specialization.** Under windowed on-policy queries, the shared component of the current policy cancels in every pair, so the direction the policy is moving is the direction the preference likelihood constrains least. The predictions that come with that sentence, and that the pair was built to match, are: held-out pairwise accuracy can tie while episode rankings anti-correlate; per-step error can look ordinary while episode-level error accumulates; ensemble disagreement can point the wrong way; the damage can start after the reward is frozen, without a large visitation shift. Skalse et al. have the cancellation for arbitrary pairs in the limit. They do not have “the policy’s progress is systematically the flat direction of *this* query scheme.”

**B, the decision-level diameter.** χ searches the gauge set for the perturbation most aligned with the current advantage and reports how far that perturbation moves the ranking of the policy’s own episodes. It is a property of the data and the policy, computed at the freeze from labels already stored. Rashomon Capacity is the right ancestor for the *question* (how much can equally good models move the score that the decision uses) and the wrong object: class-score channel capacity, not episode-rank diameter, and not a Bradley–Terry constraint aimed at the advantage.

**C, neutrality as the response to that direction.** The update is forbidden from gaining value along the adversarial perturbation in either direction. Identified directions are left at full strength. Every adversarial method in this review minimizes reward over a set. The essay’s own objection, “this is directional pessimism with new vocabulary,” is the right one, and it is still open: it is answered only if an arm against AdvPO-style pessimism and an arm against a random feasible direction both lose to the neutral constraint. That experiment does not exist yet. The distinction in the objective is real. The distinction in outcomes is not shown.

The package is the part that is easiest to overclaim and the part nobody has. No paper has mechanism, freeze-time label-free ranking diameter, and a non-pessimistic use of the same set.

---

## 3. What must be credited

- **Skalse, Farrugia-Roberts, Russell, Abate & Gleave (ICML 2023).** Partial identifiability of reward learning, and the catalogue of what policy optimisation does and does not tolerate. Cite before any invariance language.
- **Zhu, Jordan & Jiao (ICML 2023),** from the existing full-read note, and **Zhan, Uehara, Kallus, Lee & Sun (ICLR 2024).** The confidence set of rewards that match the MLE on pairwise differences. FREEHAND is pessimistic planning over that set. Do not redefine it.
- **Marx, Calmon & Ustun (ICML 2020) and Hsu & Calmon (NeurIPS 2022).** Predictive multiplicity and Rashomon Capacity. χ is a descendant of discrepancy / capacity, restricted to preference-feasible rewards and to episode rankings. Cite them or a reviewer will.
- **D’Amour et al. (2020) and Eisenstein et al. (COLM 2024).** Underspecification, and herding: ensemble agreement is not evidence a reward is safe. The gauge essay already uses the second. Keep it.
- **Gleave et al. (ICLR 2021).** EPIC canonicalizes shaping and predicts regret when the true reward is available. χ does not, and must not be described as a distance to truth.
- **Zhang et al., AdvPO (arXiv:2403.05171) and Kang & Oh, APPO (ICLR 2025).** Adversarial policy objectives against reward uncertainty or against a reward near the preference MLE. They are the pessimistic controls, not footnotes.
- **Rashidinejad & Tian (arXiv:2412.09544).** Type I / Type II hacking from finite-sample preference fluctuations, answered with robust optimization and dynamic labels. Different noise model, same “do not trust the fitted signal” instinct.
- **Rezk et al. (arXiv:2512.23067).** Preference accuracy can fail as a criterion for choosing the reward that steers generation. Phenomenon cousin of the 12348/20011 tie. Different task.
- **Miao et al., InfoRM (arXiv:2402.09345).** CSI detects overoptimization from latent outliers during RLHF. The “just detect it” reviewer will name this.
- **Zhou & Bıyık (TMLR 2026), same lab.** PreferenceEKF supplies a subspace posterior for InfoGain. It does not estimate χ. Cite it early and do not merge the claims.
- **Verma & Kambhampati (AAAI 2023 workshop).** PEBBLE reward fits are seed-sensitive because several rewards explain the same preferences. Credit this before any sentence about run-to-run failure.
- **Cheng et al., RIME (ICML 2024),** and, from abstracts only, TREND (arXiv:2505.06079). Noisy preference labels are an existing robustness literature. The response there is to filter or relabel, not to locate the flips.

Also say what the searches failed to find: a Rashomon or predictive-multiplicity paper whose models are reward models; a neutral (not worst-case) constraint along an unidentified reward direction; a freeze decision for a PbRL reward that does not use ground-truth return or a fresh labeled eval.

---

## 4. Positioning

Pairwise preference losses identify a reward only through differences between the two segments, so any reward change that adds the same value to both segments is invisible to the likelihood; the transformations that survive infinite comparison data are characterized by Skalse et al. (2023), and the set of rewards that nearly match a finite-sample MLE is the confidence set used for pessimistic offline planning by Zhan et al. (2024) and, in the linear case, by Zhu, Jordan & Jiao (2023). Separately, models with the same held-out loss can implement different decisions (Marx, Calmon & Ustun, 2020; Hsu & Calmon, 2022), and reward models with similar in-distribution accuracy can support different aligned policies, including cases where every member of an ensemble is wrong in the same way (D’Amour et al., 2020; Eisenstein et al., 2024). We study a narrower consequence of collecting both segments from a sliding window of one policy, as in PEBBLE. The component those segments share — the direction the policy has just moved — cancels in the difference, so that direction is weakly identified even when two reward models tie on held-out pairwise accuracy and even when their state distributions are not far apart. At the freeze we measure the diameter of that ambiguity on the decision the optimizer actually uses: how far a perturbation that the stored preferences cannot reject can reorder the current policy’s own episodes when the perturbation is trained to track the advantage. That statistic is not Rashomon Capacity, not EPIC distance to a true reward, and not InfoRM’s cluster index. The correction we oppose to AdvPO, APPO, and FREEHAND is not a worst-case minimum over the same set. It is a constraint that a policy update not change value along the perturbation the search found, in either direction, while identified directions stay unconstrained. Whether that constraint beats pessimism is an experiment, not a corollary.

---

## 5. Plan B — memorization plus variability

**The framing is not owned. It is also not, on the current evidence, a result that can carry the paper.**

What exists:

- Reward models memorize. Verhoeven, Mishra & Shutova (arXiv:2607.24484) measure counterfactual memorization of human preference pairs and find it spent on easy, high-margin pairs and on dataset artifacts (which model wrote the answer, which collection wave). They do not inject flips, do not project errors onto a policy progress direction, and do not train a downstream policy to collapse.
- Pappu, Porter, Shumailov & Hayes (arXiv:2406.11715) measure memorization in RLHF for code completion. From the abstract, that is the policy regurgitating training strings. It is not a reward model reproducing a flipped comparison.
- Noisy labels in PbRL are a robustness topic. RIME drops or flips preferences whose KL to the model’s prediction is extreme. TREND’s abstract describes tri-teaching to ignore small-loss disagreements. Both treat noise as something to filter. Neither asks whether the labels the model reproduced lie on \(\hat m\), nor why one seed at ε = 0.2 collapses after the freeze and another does not.
- Seed variability of PbRL is stated by Verma & Kambhampati for PEBBLE on gridworlds, and they attribute it to initialization of a degenerate reward. They do not vary a Mistake teacher, and they do not discuss a numerics replica of the same seed.

What the memorization note in this repository actually shows is a pre-registered comparison of three Phase-1 runs: the mean \(\hat m\)-projection of reproduced flips is larger for seed 12348 than for 20011 and for 20012. That is one triple. It is compatible with location-specific memorization. It does not identify memorization as the cause of the collapse, and it does not show that the failure’s occurrence is unstable under seed or numerics beyond the three runs already known to disagree.

So Plan B is a live alternative to the gauge story, and I did not find a paper that states it. It is not a contribution until the inequality is estimated on more than one triple, and until it is shown to predict the collapse rather than to sit next to it. If both χ and the flip projection separate the same three seeds, the experiment that matters is which one still separates seeds where the other does not. Until that exists, Plan B should be written as a competing mechanism under test, not as a second claim.

## Note, 2026-10-03

The memorization paragraph above treats seed 12348 as the run the flip projection has to explain. The Phase 1 gate (`results/NULLSPACE_PHASE1_RESULTS.md`, commit `1cab121`) shows that on the re-run 12348 did not collapse and 20011 did, so that inequality does not bear on which run collapsed. On the nine ε = 0.2 runs in the memorization table, the Pearson correlation between the reproduced-flip mean \(\hat m\)-projection and the correct-pair mean \(\hat m\)-projection is −0.9315. The statistic largely mirrors the true-preference projection. The fraction of flips reproduced on those runs is 0.90–0.99. The reproduced-versus-rejected contrast is undefined for the Phase 1 triple, whose rejected sets have 4, 6, and 9 pairs; among the nine runs it is defined for one planted run only.

Test 1 of χ on the Phase 1 freeze is VOID (`results/GAUGE_TEST1_RESULTS.md`). The live test is Test 1P, on the population, with primary endpoint E2 (`results/GAUGE_TEST1P_PREREG.md`). The AdvPO-style pessimism arm belongs to Test 4, not to the detector test.
