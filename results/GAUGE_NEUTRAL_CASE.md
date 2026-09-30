# The Case for Gauge-Neutral Preference RL

*Why I think detecting and neutralizing gauge freedom along the policy's own progress should work, how much I believe each part of that claim, and what would prove me wrong.*

Draft of 2026-09-29. Every number in this essay comes from the LIRALab notebook entries and committed result files named inline. Nothing here is a new measurement.

---

## 1. What I am claiming, and how strongly

"This will work" hides three separate claims with different chances of being true, so I will separate them first.

**Claim A, the diagnosis.** In PEBBLE-style preference RL, the direction the policy is improving in is structurally the direction the preference data constrain least. The reward model's credit along that direction is set by initialization and inductive bias, not by labels, and the RL optimizer spends much of its effort there. This is why two runs can tie on held-out preference accuracy and still end in opposite places.

**Claim B, the detector.** A quantity I call gauge susceptibility, χ, can measure that exposure at the freeze point without new labels and without ground-truth return. χ asks how far a reward perturbation that the preference data cannot see can reorder the policy's own episodes. A reward model with high χ is unsafe to freeze. A reward model with low χ has its on-policy ranking pinned down by data.

**Claim C, the correction.** Gauge-neutral policy optimization adds a dual constraint that stops the policy from moving along the most dangerous unidentified direction, in either direction. It keeps binding after the label budget runs out. It should reduce the rate of collapses like seed 12348's without giving up much of the genuine post-freeze improvement shown by seeds like 20011.

My confidence falls from A to C. I think A is more likely true than not, and it is the claim the rest of the project has been circling for a month. B follows from A through a short chain of reasoning with one weak link, which I name in Section 8. C depends on A and B, plus an engineering question about training an adversarial network in function space, plus a trade-off between safety and progress that I cannot settle in advance.

When I say "I think this will work," I mean this: the evidence we already have points at a specific object, gauge freedom along the progress direction. Every alternative explanation we could test has already been tested and failed. And the framework is the first proposal in this project built so that each part answers a specific observation rather than a hunch. It does not mean the outcome is known. Section 11 gives rough probabilities and the kill criteria I would hold myself to.

---

## 2. The phenomenon, stated exactly

The starting point is not a theory. It is a pair of runs.

Experiment 1 ran PEBBLE on DMControl Walker-walk with a B-Pref Mistake teacher: each preference label is flipped with probability ε. The protocol was 500k environment steps and 1000 labels. The reward model updates ten times and freezes near step 190k, after which SAC optimizes a fixed reward model for about 310k more steps. With one seed per noise level, final true returns were about 880, 953, 934 and 44 for ε = 0, 0.05, 0.1 and 0.2. The ε = 0.2 run, seed 12348, collapsed.

Multi-seed Q2 (job 11856309) showed that collapse at ε = 0.2 is not guaranteed. Of three seeds, only 12348 failed. Seeds 20011 and 20012 finished at 644.65 and 864.31. All three noisy seeds had held-out preference accuracy far below the oracle runs (0.597–0.638 against 0.857–0.872), while training accuracy stayed near 0.97–0.98 everywhere. That established the condition-level fact that noise damages out-of-sample preference ranking. It also broke the tempting seed-level story that noise at this level simply kills the run.

The pair that matters is 12348 against 20011. At the freeze (step 190,000):

- held-out preference accuracy: **0.5967 vs 0.5983**
- on-policy preference accuracy: 0.656 vs 0.646 (the failing seed is slightly *higher*)
- training accuracy: 0.976 vs 0.966
- train-minus-held-out gap: 0.379 vs 0.368

The final true returns were **about 43 vs about 646**. Smoothed true return split near step 222,000, about 32k steps after the freeze. After the freeze, correlation between proxy return and true return was −0.40 for the failing seed and +0.95 for the surviving seed. The failing seed's proxy rose to about 248 while its true return fell to about 62. The surviving seed's proxy and true return rose together.

Every accuracy-based check we have treats these two reward models as the same object. The outcomes say they are not.

---

## 3. Elimination: what the failure is not

The strongest argument for the gauge framing is not that it sounds elegant. Before I proposed it, every other explanation we could measure had already been measured and ruled out. The freeze probe of 2026-09-11 ran 20 episodes from each frozen actor, scored them with each seed's own reward model and with the other seed's, and compared state visitation.

**It is not that the failing policy was already dead.** At the freeze, the failing actor's mean true episode return was 382.7 and the survivor's was 341.2. Both were alive and the "failing" one was slightly ahead. The failure happens after the freeze.

**It is not distribution shift.** Mean torso height was 0.747 vs 0.707, and mean forward speed was near zero for both. The mean L2 distance between the two policies' states was 39.27, which sits between each policy's distance to itself (34.66 and 42.73). The two policies were in the same region of state space. Methods that penalize out-of-distribution states, or that reward novelty (RND and its relatives), have nothing to latch onto.

**It is not larger per-step reward error.** Per-step mean absolute error against true reward was 0.333 vs 0.278, and the 90th-percentile error was 0.74 vs 0.60. The failing reward model is not a noisier regressor in any way that would stand out.

**It is not ensemble uncertainty.** Mean ensemble standard deviation on the frozen rollouts was 0.065 for the failing seed and 0.096 for the survivor. If anything, uncertainty points the wrong way. Uncertainty-penalized RL and uncertainty-driven exploration (RUNE in preference RL, and ensemble lower-confidence-bound methods in RLHF) would have been *more* willing to trust the reward model that failed. This matches the "herding" result of Eisenstein et al.: ensembles trained on the same data share their errors, and the optimizer finds the places where every member is wrong together.

**It is not that SAC failed to train.** Both runs show rising post-freeze batch reward and falling actor entropy (−5.13 to −6.00 and −5.10 to −6.00). SAC optimized successfully in both runs. It optimized different things.

**It is not preference accuracy measured on the policy's own distribution.** On-policy preference accuracy did not separate the pair; the failing seed was slightly higher.

What is left is the one measurement that did separate them. **When whole episodes are ranked, the failing reward model ranks them backwards:** Pearson −0.906 between episode-level proxy return and true return, against +0.500 for the survivor. Episode-level error standard deviation was 167 vs 34, although per-step error was similar. And the two reward models, scoring the *same* state-action pairs, were essentially uncorrelated: 0.007 on the failing seed's states and −0.002 on the survivor's.

So the error is not in *where* the policy goes or *how noisy* the reward model is. It is in the reward model's *ranking structure*, it only appears when rewards are summed over whole episodes, it is invisible to pairwise accuracy, and it is invisible to ensemble disagreement. Any explanation has to predict exactly those properties. The gauge account predicts them. I know of no other account that does.

---

## 4. The common-mode argument from first principles

Here is why the diagnosis is not just a relabeling of the data.

Consider the Bradley–Terry likelihood. A comparison between segments σ⁰ and σ¹ gives the probability that σ¹ is preferred as sigmoid(R(σ¹) − R(σ⁰)), where R is the segment return. The likelihood depends on the reward *only through differences in segment returns between the two members of each pair*. Everything the data can teach the reward model is contained in those differences.

In PEBBLE, queried segments come from the recent replay window, roughly the last hundred episodes. At any stage of training, every segment in that window was generated by nearly the same policy, so the segments share whatever that policy is currently doing. Write the reward as a function of features φ. The mean feature of the current window moves over training, and call that movement m_t = E_{π_t}[φ] − E_{π_{t−Δ}}[φ]. For a pair inside the window, the feature difference Δφ is dominated by within-window variation: two episodes of the same policy that happen to differ. The shared component m_t appears in both members and largely cancels in the difference.

This is common-mode rejection, the same property that makes a differential amplifier ignore a voltage applied equally to both inputs. A reward function that changes along m_t, and is roughly constant within the current window, changes both members of every current pair by the same amount. So it changes no comparison and no likelihood. **To the data, reward credit along the policy's own progress is nearly unobservable.**

In the linear case this is exact and quantitative. The Fisher information of the preference data is F = Σᵢ pᵢ(1−pᵢ) Δφᵢ Δφᵢᵀ, and its value along m̂ = m_t/‖m_t‖ is m̂ᵀ F m̂ = Σᵢ pᵢ(1−pᵢ)(m̂ᵀΔφᵢ)². If within-window variation along m̂ is small compared with the between-snapshot shift, this stays small while ‖m_t‖ grows. The data constrain the reward along the progress direction at the scale of within-window noise, not at the scale of how far the policy has actually moved. The confidence width along that direction, U = τ(F+τI)⁻¹ in the notation of our `nsd` library and in the confidence-set analysis of Zhu, Jordan and Jiao (2023), is largest exactly where the policy is heading.

Four consequences follow, and each matches an observation.

**First, held-out accuracy shares the blind spot.** Held-out pairs are drawn from the same windows by the same mechanism, so they cancel the same common-mode component. A reward model can be arbitrarily wrong about progress credit and lose no held-out accuracy. That is the 0.597 vs 0.598 tie.

**Second, the unconstrained component is set by things other than data.** Where the likelihood is flat, the fitted reward is determined by initialization, architecture, optimizer path and regularization, and each seed draws one of these completions. Two seeds with different preference data will generally draw unrelated completions. The cross-reward-model correlation of about zero on shared states is what you would expect from two independent completions of the same identified core.

**Third, the error accumulates over episodes.** A reward error along m_t is not random noise from step to step. It is a coherent bias that is present at every step the policy exhibits the progress feature. Per-step error can look ordinary while episode-level error accumulates linearly with episode length. That matches the pattern of similar per-step MAE, very different episode-level error spread, and anti-ranking only at the episode level.

**Fourth, RL pushes exactly there.** SAC ascends the reward model. The gradient of the policy's objective contains a component along whatever the reward model credits. The reward model's credit along m_t is unconstrained, so it can be large and in either direction. If it is aligned with true progress, as in the surviving seed, optimization helps. If it is misaligned, as in the failing seed, optimization climbs a direction that looks good to the reward model and is bad in truth. After the freeze, no new data can correct the completion. The optimizer then has about 310k steps to follow it.

**Ensembles fall out of the same picture.** Members trained on the same comparisons all see the same flat directions. Each member's completion is shaped by the same data and architecture, with different initialization. Nothing forces them to differ *along m_t specifically*. Their disagreement is spread over all flat directions, and where they happen to agree, the agreement is not evidence. That is the formal content of herding, applied to the direction that matters.

Section 3 is the elimination argument. This section is the positive one: from the structure of the likelihood and the structure of on-policy querying alone, you can predict that the progress direction is the least-identified direction. That prediction explains the four facts that every standard diagnostic missed.

---

## 5. Why "gauge" is the right language

Physicists call a transformation a gauge freedom when it changes the mathematical description of a system without changing anything observable. The rule that follows is simple: a quantity that changes under a gauge transformation is not physical, and a prediction that depends on it is an artifact of the description.

Reward learning from preferences has exactly this structure, and the structure is induced by the data. Define the gauge set of a fitted reward model r̂ as the set of perturbations h that leave the preference likelihood unchanged within tolerance ε. Normalize h to mean zero and unit scale on the current policy's distribution, which removes constant shifts, since those change nothing for the policy. Every r̂ + h in the set explains the labels equally well. Any quantity that changes as h moves through the set is unidentified: the data cannot tell you its value.

Standard RL on a learned reward is not gauge-invariant. The policy gradient under r̂ + h differs from the policy gradient under r̂ whenever h has a component along the direction the policy can move. The optimizer is steered by the arbitrary representative r̂ that training happened to return, not by what the data identify. The common-mode lemma of Section 4 says this failure is not random. **The policy's progress direction is systematically in the gauge set**, so the directions most important to where the policy goes next are the ones where the choice of representative has the most influence.

This framing does two things the earlier κ framing did not.

First, it connects the problem to established theory rather than an ad hoc score. Skalse et al. (2023) characterize the invariances of reward learning and of policy optimization in general: which transformations of a reward leave which data sources and which optimal policies unchanged. Their work tells us partial identifiability is a fundamental property of reward learning. The gauge framing adds what their general theory cannot supply by itself: *which* unidentified directions matter for *this* data set and *this* policy, and that the answer is tied to the policy's own progress because on-policy querying produces common-mode cancellation.

Second, it tells us what the correct target is. κ tried to *score* how much credit came from unchecked directions, as a single number per run. That turned out to be fragile and, under the cell protocol, circular (Section 8). The gauge framing says we should not measure the *amount* of unidentified credit in one arbitrary representative. We should ask what the *whole set* of equally good representatives implies about the decision we care about. For a freeze decision, the question is whether the ranking of the policy's own episodes is identified. For a policy update, the question is whether the update would still be an improvement under every equally good reward. These are questions about invariance, not about magnitudes. Questions about invariance can be answered by searching the gauge set directly.

---

## 6. The detector, and why it targets the right thing

Gauge susceptibility χ is defined by a search. Train a perturbation network h_φ to maximize its correlation with the current advantage (how much better each on-policy episode looks than average under r̂), subject to staying inside the gauge set. In practice the constraint is a penalty: a KL term between the Bradley–Terry predictions of r̂ and r̂ + h_φ on the existing preference pairs. Then measure how much the best such perturbation can reorder the policy's own episodes, as one minus Kendall τ, rescaled to [0, 1], between the rankings under r̂ and under r̂ + h*.

Three design choices do the work, and each answers a failure we have already seen.

**The search is aimed at the advantage.** The adversary is not looking for any invisible perturbation. It is looking for the invisible perturbation that most changes *what the policy thinks is improvement*. That is exactly where ensembles fail. Ensemble members differ along random flat directions, and most flat directions are irrelevant to the policy. The adversary is optimized to find the relevant one. If the common-mode lemma is right, that direction will lie near m_t, and the adversary will find a perturbation that ranks the policy's better-looking episodes lower and its worse-looking episodes higher, at no cost in likelihood.

**The object measured is the policy's own episode ranking.** That is the object where the failure actually appeared (−0.906 vs +0.500) and where Fork A's primary metric, `M_freeze_onpol_TAC`, already locates usefulness. Fork A needs a clean oracle tournament to produce the reference ranking. χ needs no reference ranking at all. It asks whether the reward model's ranking is *pinned*, not whether it is *right*. A reward model whose ranking can be reversed at no likelihood cost is unreliable even if its ranking happens to be right. A reward model whose ranking cannot be moved is reliable to the extent that its identified core is right, and that core is what the labels vouch for.

**It needs no labels or ground truth.** The gauge set is defined by labels already collected. The episodes come from the policy. Ground-truth return is used only to *validate* χ against outcomes, never inside it. That keeps χ within the access boundary the project has held since the pivot. It also means χ can be computed at the freeze, before the 310k post-freeze steps where the damage happens.

Why should χ be high for 12348 and low for 20011? The freeze probe gives the strongest available evidence without running χ itself. The two seeds' reward models agree on held-out preference accuracy to three decimal places, yet their predictions on the same states are uncorrelated. They rank the failing policy's episodes in opposite directions: own reward model −0.906, other seed's reward model −0.484 on the failing policy's states; on the surviving policy's states, +0.500 and +0.609. This is not a direct observation of the gauge set, because the two reward models were trained on different preference data. But it shows that preference data of the quality both seeds had leaves room for reward models of equal pairwise accuracy with very different episode rankings. The failing seed's own ranking of its own episodes was strongly negative. If the adversary can move that ranking at all, the room to move it will likely be largest where the ranking is most extreme and least constrained, and the failing seed is the candidate.

The failing seed also shows two further signs of weak identification. Its fixed-reference accuracy, measured on an early set of oracle-labeled pairs, *decayed* over training (+0.091 from first to last, against −0.053 for the survivor). Later noisy updates moved the reward model away from early correct orderings without any held-out penalty, which is what happens when updates move along weakly identified directions. And its rolling correlation between proxy and true return already dipped below zero around 120–140k steps, while labels were still arriving, then recovered, then turned negative after the freeze. Labels were holding the completion in check. The freeze released it.

---

## 7. Why neutrality rather than pessimism

The standard answer to an untrustworthy reward is pessimism: maximize the worst case over the set of plausible rewards. AdvPO and APPO do this with confidence sets, and ensemble lower-confidence-bound methods do a cheaper version. I think pessimism is the wrong response to *this* failure, for three reasons.

**Pessimism is biased downward everywhere.** A worst case over a set always scores the policy lower than the average member does, and the size of the gap scales with the size of the set. When the set is large along the progress direction, which is exactly what the common-mode lemma says, pessimism suppresses improvement along that direction regardless of whether the improvement is real. Seed 20011's genuine post-freeze gain (smoothed true return rising from about 305 to about 581) is progress along the same kind of direction. A pessimistic method would penalize it for the same reason it penalizes 12348's false progress.

**Pessimism rewards exploiting identified structure more.** When a pessimistic optimizer faces a direction where the lower bound is flat, it gains nothing from moving there. When it faces a direction where the lower bound has any identified slope, it moves there. Pessimism therefore sends effort toward the identified core, which is good, but it does so by penalizing *uncertainty* in general, and uncertainty is not the same as the risk that matters here. The failing reward model was *less* uncertain by ensemble standard deviation. What matters is not how uncertain the reward is, but whether the policy's improvement depends on an unidentified choice.

**Neutrality asks the right question.** The gauge-neutral constraint says the policy's value along h* should not change across an update: E_{π_new}[H*] − E_{π_old}[H*] = 0, enforced by a dual variable λ. The policy is free to improve along every direction the data identify, at full strength, with no downward bias. It is only prevented from moving along the specific direction that the data cannot adjudicate. If the unidentified direction really is aligned with true progress, as for the survivor, neutrality gives up that progress. That cost is real and bounded, and Section 10 treats it. But the method never gives up identified progress, and pessimism does.

A simple proposition makes this precise, and I expect the linear case to be provable. Suppose rewards are linear in features and the gauge set is exact. Then the true return change of a neutral update equals the change in the identified reward component, up to a term of order ε. Nothing the policy gains or loses can come through the gauge directions. This is the formal statement of "no Goodhart through the null space." It does not promise the identified core is correct. It promises that errors outside the core cannot be amplified by the optimizer, and that is the specific amplification the pair shows.

Timing is the last argument for neutrality. The damage in 12348 happened after the freeze, when the label budget was spent. Any method that works by adding labels, including the cross-time queries this project tested in the toy rounds and dropped, cannot act during the phase that matters. Gauge-neutral optimization needs no labels after the freeze. The gauge set is fixed by labels already in hand, the adversary is refit on new unlabeled policy snapshots, and the constraint keeps binding through all 310k steps. It addresses the damage when and where it happened.

---

## 8. Why χ should not fail the way κ failed

κ is the obvious precedent, and a skeptic should raise it immediately. κ was also a label-free score of unidentified credit, and it looked excellent until it was checked. Under the C6 audit it scored AUROC 0.999 (κ_abs) and 0.945 (κ_gated) for separating drifting from non-drifting toy runs. The F2 foundation work withdrew both results. κ_abs separated *teacher conditions*, not individual runs: positives came from soft-teacher cells and negatives from hard-teacher cells, so the score could win by recognizing the teacher. κ_gated's 0.945 came from an AUROC implementation with no tie handling, applied to a score where undefined values were set to zero. With midranks and a converged solver it was 0.525, which is chance. In C9, κ_abs within a single teacher sat at 0.44–0.55. Why should χ do better?

The honest answer has two parts. Some of κ's failure was about the *test*, not the *score*, and χ will be tested differently. And some of it was about the *score*, which χ is designed to avoid.

**The test.** κ's circularity came from the cell protocol: labels defined by the teacher cell, and drift labels computed from the same estimate κ was computed from. χ will be tested per run, on Walker, against outcomes (final true return and collapse labels) that are computed from ground truth and never enter χ. It will be tested within one teacher (Mistake at ε = 0.2) on held-out seeds. So recognizing the teacher cannot help, and a score computed from the reward model cannot win by correlating with a label computed from the same reward model. The random-direction control asks whether a random perturbation of equal size gives χ near zero. That is a can-it-fail test of the kind the house standard now requires, and κ never had one.

**The score.** κ measured the *amount* of credit the fitted reward model gives to unchecked directions. That amount depends on the arbitrary representative. Two reward models with the same identified core can have very different κ just because training landed them at different points in the gauge set. So κ is noisy by construction: it measures something the data do not determine. χ measures the *size of the gauge set's effect on a decision*. That is a property of the data and the policy, not of the representative. It is invariant in the right sense: any r̂ in the same equivalence class should give roughly the same χ, because the maximization runs over the whole class.

There is also a reason specific to the toy. The C9 within-teacher test was underpowered for a structural reason: in 82.5% of seeds the drift label tripped on the first learning round, so the "pre-event" score was just the initialization. The C9 entry itself says the honest reading is that *the toy cannot host a lead-time test*, not that the κ family has no signal. Walker does not have this problem. The failing seed was alive at the freeze (true return about 383), the anti-alignment dipped around 120–140k and recovered, and the collapse came about 40k steps later. There is a real pre-event window on Walker.

None of this guarantees χ will work. It means the reasons κ failed are understood, and χ was designed and will be tested so that those reasons cannot reappear. Section 11 names the one weakness I cannot design around.

---

## 9. What the toy results do and do not say

The toy program was the most humbling part of the project, and an honest case for this framework has to absorb it rather than ignore it.

Over C2 through C9 the toy killed most of what it tested. Steering queries along the drift direction did no better than random cross-time pairs at d = 8, 32 and 128. That result is structural: any current-versus-past pair already contains the drift direction. The 2-d soft-teacher drift was an artifact of an under-converged solver: with an exact fit and a zero-mean prior it fell from 0.75 to 0.00, because the estimate returned to the prior along the flat direction instead of staying at its warm start. The C7 ceiling analysis was confounded by a regret metric that measured policy randomness rather than drift. The C8 correction was confounded by a drift threshold calibrated on the old scale. The C9 concentration sweep found no stable self-reinforcing drift: 0 of 36 cells met the eligibility bar, soft-teacher cells sat at a steady 0.2–0.45 greedy-action drift that did not rise with concentration, and no closed-loop fix passed where drift appeared.

Three things survive, and each supports this framework.

**The static separation survives.** Equal preference accuracy can coexist with very different regret. That is the gauge set's effect on a decision, in its simplest form.

**The learned-feature route survives.** With a linear reward model, the hard Mistake teacher did not drift under an exact fit. With an MLP it did (0.275 [0.15, 0.43] after C6, with converged heads). That tells us the dangerous unidentified directions are not fixed linear subspaces. They are created by feature learning. That is why the adversary is a *network* searching function space and not a projection onto the null space of a fixed feature matrix. It is also why the C5 Q9 "checked reward" arm, a fixed projection with fixed weight in a linear toy, is not a test of this framework. It is the linear special case of the correction, applied where the dangerous directions do not exist.

**The soft-teacher persistent tilt survives.** C9 found that soft teachers leave a persistent minority of estimates tilted toward nuisance directions. Under the gauge account, some seeds draw a bad completion and keep it. That is exactly the seed dependence of Walker.

What the toy does *not* show is self-reinforcement: the closed loop amplifying the tilt as the policy concentrates. I built the framework so it does not need that. The gauge argument needs only that the progress direction is weakly identified and that the optimizer follows the completion. It does not need the completion to grow. On Walker, the evidence that the completion matters is the post-freeze divergence itself: the same freeze, the same budget, and correlations of −0.40 against +0.95. Whether the tilt grew or was present from the start does not change the remedy.

I draw one more lesson from the toys: the toy environment was the wrong place to test this. Every toy verdict in C4 through C8 was later traced to an artifact of the environment or the metric. Four artifacts in eight rounds is not a record that should decide whether a Walker method works. The toy work was right to be frozen. The framework should be judged on Walker.

---

## 10. The objections I take seriously

**"This is directional pessimism with new vocabulary."** This is the objection I worry about most, because it is partly true. In the linear case with an exact gauge set, neutrality is close to projecting the policy gradient off the null space, and that is close to what several existing methods do. Novelty rests on three differences: the adversary works in function space, which matters because learned features are where the dangerous directions live; the adversary targets the advantage, not uncertainty in general; and the constraint is neutral, not worst-case. The paper has to show these matter experimentally, with an arm against AdvPO-style pessimism and an arm with a random-direction h. If gauge-neutral does not beat both, the objection wins.

**"The adversary may not train."** Adversarial searches in function space are unstable. The likelihood constraint can be satisfied trivially by perturbations that are constant on the policy distribution, and the advantage-correlation objective can be satisfied by perturbations too wiggly to generalize. The mean-zero, unit-norm normalization on the policy's distribution removes the first. The second needs care: a smoothness penalty, a small h network, and reporting the adversary's own held-out likelihood. Fitting h* to one frozen reward model offline is a far easier problem than running a full online min-max, and it is the first test.

**"The tolerance ε is a free parameter."** It is, and χ depends on it. The right way to set ε is by the data's own sampling noise: the likelihood change you would expect from resampling the preference set. That makes the gauge set a statistical confidence set rather than a hand-tuned ball. I would pre-register the rule and report χ as a curve over ε.

**"Neutrality will cost the good seeds."** Seed 20011 gained about 276 smoothed true return after the freeze, and some of that may have come through a direction the data did not confirm. A neutral method would refuse it. This is the biggest open empirical question, and it is why the design has a guard metric: return on seeds that succeed without intervention. My expectation is that most of 20011's post-freeze gain came through identified directions, because its proxy and true return stayed so tightly coupled (+0.95), and coupling that tight is unlikely if the gain were riding an arbitrary completion. That is an expectation, not a result.

**"n = 1 pair."** Yes. The diagnosis rests on one matched pair, and the case in this essay is a case for testing, not for concluding. The held-out seeds (H1 = 21081–83, H2 = 21084–88, n = 8 in total) and the base-rate preregistration exist to turn the pair into a rate.

**"The Phase 1 re-runs may not reproduce the collapse."** This is a practical risk that is easy to forget. The dumps needed to compute χ offline come from the Phase 1 re-runs on P100 hardware with determinism flags, not from the original Exp1 runs, whose buffers were never saved. The pre-registration already says that if 12348 does not collapse under the new numerics, the Phase 1 verdict is VOID. If that happens, the cleanest offline test of χ disappears and the evidence has to come from the held-out seeds, which is slower.

**"Novelty."** The adversarial-reward family (AdvPO, APPO), partial-identifiability theory (Skalse et al.) and reward canonicalization (EPIC) are all close relatives. My searches have been quick, and PreferenceEKF from the Bıyık lab has not been compared. That must happen before this is presented as new outside the lab.

---

## 11. What would prove me wrong, and how much I believe it

Here are the tests in order, with the result that would make me drop the framework and a rough credence for each. The credences are subjective. They are there so a reader can see how much weight each step carries and hold me to it later.

**Test 1: χ separates the pair.** On the Phase 1 dumps at the freeze, χ(12348) > χ(20011) and χ(12348) > χ(20012), with a random-direction perturbation of equal norm giving χ near zero for all three. *Drop it if* the failing seed's χ is not the highest, or the random control is not near zero. *Credence about 60%*, conditional on 12348 reproducing its collapse under the new numerics. The freeze-probe evidence points strongly this way. The discount is for the adversary's trainability and for the fact that three seeds are three seeds.

**Test 2: χ separates within one teacher on held-out seeds.** Across H1 and H2 (n = 8 at ε = 0.2), χ at the freeze correlates negatively with final true return and beats held-out accuracy and bank TAC under the Fork A falsifiers. *Drop it if* it fails the pre-registered falsifiers. *Credence about 40%.* Much lower than Test 1, because it requires the dissociation to recur on new seeds and because eight seeds with few failures is a thin basis for any ranking.

**Test 3: the offline correction moves the failing ranking.** Refitting 12348's reward model at the freeze with the gauge-fixing loss moves its episode-level ranking from about −0.91 toward zero or positive, while held-out accuracy moves by no more than ±0.02. *Drop the correction (but not the detector) if* the ranking does not move or accuracy degrades. *Credence about 45%.*

**Test 4: gauge-neutral optimization improves outcomes online.** On Walker at ε = 0.2, with at least 10 seeds per arm, it lowers the fail rate or raises the average return of the worst 20% of seeds relative to PEBBLE, beats AdvPO-style pessimism and the random-h control, and costs seeds that succeed anyway no more than a pre-registered margin. *Drop the method claim if* it fails any of these. *Credence about 25–30%.* This is where most methods die, and this one has more moving parts than most.

Multiply those through and the chance that everything works as described is small. That is the honest state of any new method before its first experiment, and it is not a reason to hesitate. The expected value of the program is high for two reasons. First, the *early* tests are cheap: Test 1 needs a few CPU hours on runs that already exist. Second, even partial success is publishable. If χ works and neutrality does not, the paper is an analysis paper with a label-free freeze-time diagnostic, which is still a real contribution. If χ fails, it fails fast, and the diagnosis in Section 4 still stands as the part of the story best supported by our data.

---

## 12. The first test, concretely

Since everything rests on Test 1, it helps to spell out exactly what it involves, so the essay's argument can be checked against a procedure rather than a promise.

**Inputs.** For each of the three Phase 1 seeds (12348, 20011, 20012): the reward-model ensemble checkpoint at the freeze, the preference buffer dumped at the last reward-model update, and the episode archive saved every 20k steps, which continues after the freeze. All of these are written by the Phase 0 dump hooks. None requires new training.

**Step 1: fix the gauge tolerance.** Bootstrap the preference buffer, refit nothing, and record how much the Bradley–Terry log-likelihood of the frozen reward model changes across resamples. Set ε to the 95th percentile of that change. This makes the gauge set "perturbations the data could not rule out at the level of their own sampling noise," not a tuned constant.

**Step 2: fit the adversary.** Use a small MLP h_φ on the same inputs as the reward model. The objective maximizes the correlation between H_φ and the advantage on the most recent archive episodes before the freeze, minus a penalty on the KL between the Bradley–Terry predictions of r̂ and r̂ + h_φ on every stored pair. Add a smoothness penalty, and normalize h_φ to mean zero and unit variance on those episodes. Run several adversary seeds per reward model and keep the best feasible solution. Report the adversary's own likelihood change so feasibility can be audited.

**Step 3: compute χ.** Rank the archive episodes under r̂ and under r̂ + h*, and report one minus Kendall τ, halved. Repeat with a random h of the same norm that satisfies the same constraint. That is the control, and it should give χ near zero.

**Step 4: compare with the outcome, and only then look.** The pre-registered prediction is committed before Steps 1–3 run: χ(12348) is the largest of the three, and the random control is near zero for all three. Final true returns are already known from the run logs, but the analysis agent should compute χ from the reward models and archives alone, and a separate replicator agent should recompute it without reading the first agent's code, as the house standard requires.

**What each outcome means.** If the prediction holds, the detector has passed its first test, and the held-out seeds become the real test. If χ is high for all three seeds, the gauge set is large everywhere and does not distinguish fates, which argues against the common-mode account being the *separating* mechanism even if it is present. If χ is low for all three, preference data at this noise level pin down the on-policy ranking better than the freeze probe suggested, and the cross-seed disagreement came from different data rather than from gauge freedom. That would be a clean refutation of Section 6's inference. If the random control is not near zero, the constraint is too loose and ε must be reconsidered before anything else is interpreted.

The whole procedure is a few CPU hours. That is the strongest practical argument for running it before arguing further.

---

## 13. Why I am willing to argue for it

Setting aside the credences, the reason I think this framework deserves the next week of work is that it is the first proposal in this project that was *derived* rather than *chosen*.

Progress audits were an idea that turned out to be a special case. Steering was a natural extension that the geometry killed. The κ detector was a natural score that measured an arbitrary quantity. Ratified-progress capping was a recombination of pieces we already had. Each was reasonable, and each started from a mechanism and looked for a method.

This one starts from the failure. The failure is invisible to accuracy, distribution shift, ensemble disagreement and per-step error, and visible only in how whole episodes are ranked. That rules out every method that relies on those signals, which is most of the literature. The likelihood's dependence on differences, together with on-policy querying, implies that the policy's own progress is the least-identified direction, which says where to look. The fact that the two seeds' reward models have equal accuracy and uncorrelated predictions says that the set of equally good reward models is large enough to reverse the ranking that matters, which says what to measure. The timing, damage after the freeze, and the learned-feature result say when the remedy has to act and in what space.

Every design choice in the framework answers one of those observations. When a proposal is built that way, its failure is informative. If χ does not separate the pair, then equally accurate reward models do *not* differ in how well their on-policy ranking is identified, and the common-mode account is wrong somewhere specific. That is what a good hypothesis looks like: specific enough to fail, and grounded enough that its failure teaches us something.

So I think it will work in the sense that it is the right next thing to test, and it is the proposal most likely to survive contact with Walker that this project has produced. Whether it actually survives is what Test 1 is for.

---

### Sources referenced

- LIRALab notebook entries 2026-09-06 through 2026-09-29 (Research Log and Lab Notebook databases); `results/multiseed_summary.json`, `results/pair_12348_vs_20011_summary.json`, `results/pair_freeze_probe_summary.json`, `results/theory/sim_c6_audit_summary.json`, `results/theory/C9_RESULTS.md`.
- Eisenstein et al., *Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking*, [arXiv:2312.09244](https://arxiv.org/abs/2312.09244).
- Skalse et al., *Invariance in Policy Optimisation and Partial Identifiability in Reward Learning*, [arXiv:2203.07475](https://arxiv.org/abs/2203.07475).
- Zhu, Jordan and Jiao, *Principled Reinforcement Learning with Human Feedback from Pairwise or K-wise Comparisons* (2023).
- *Overcoming Reward Overoptimization via Adversarial Policy Optimization with Lightweight Uncertainty Estimation* (AdvPO), [arXiv:2403.05171](https://arxiv.org/abs/2403.05171).
- *Adversarial Policy Optimization for Offline Preference-based RL* (APPO), [arXiv:2503.05306](https://arxiv.org/abs/2503.05306).
- Liang et al., *Reward Uncertainty for Exploration in Preference-based RL* (RUNE), [arXiv:2205.12401](https://arxiv.org/abs/2205.12401).
- Lee, Smith and Abbeel, *PEBBLE* (ICML 2021); Lee et al., *B-Pref* (2021).
