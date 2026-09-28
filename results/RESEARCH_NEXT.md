# Next goal: from one failure case to a principle or a method

## Observation we now treat as the starting point

Pairwise preference accuracy can hide poor trajectory-level reward ordering. Two RMs can look almost the same on held-out pairs (e.g. ~0.597 vs ~0.598) and still induce opposite scalar reward landscapes; downstream RL can then amplify that mismatch into opposite outcomes (fail ~44 vs ok ~645 after freeze).

That is interesting as a case study. It is not yet a paper-level claim. The bar now is: does this become a **general principle**, a **concrete method**, or both?

## Three forks (pick at least one as the main claim)

### A. Better metric of RM usefulness (before full downstream training)

Can we define a score on the preference-learned reward (or a cheap probe) that reliably predicts downstream usefulness across seeds and tasks, better than pairwise preference accuracy? This fork fits the lab constraint because full PEBBLE/SAC is expensive: the eval target should be something you can compute without training the policy to convergence just to read success rate. Success would be a metric M that, across seeds (and later tasks / algorithms), ranks or predicts final true return / success substantially better than held-out preference accuracy, with a pre-registered protocol and honest failure cases. Candidates already in our data include episode-level Σˆr↔Σr alignment (stronger than held-out in n=3, but uses true returns), fixed-ref accuracy / drift, on-policy preference margins, and ensemble disagreement. The open work is making one of these (or a new one) RM-facing and predictive, not just post-hoc explanatory.

### B. Method that prevents the failure

Can we change preference learning or the RL loop so this mismatch does not get amplified? Method shapes include stopping or damping SAC when a cheap alignment/proxy signal degrades; preferring on-policy queries so the RM is accurate where the policy actually is; regularizing for trajectory-level ranking, not only pairwise CE; or freezing / refreshing the RM when fixed-ref or probe alignment drops. Success would be, on the same ε=0.2 Walker setup (and then one transfer setting), a method that reduces fail rate or raises worst-seed return vs PEBBLE baseline, with ablations showing it acts through the intended mechanism (not just "more feedback").

### C. Generality of the phenomenon

Is "matched pairwise accuracy, mismatched trajectory ordering, then RL amplification" common in preference-based RL, or a PEBBLE/Walker/Mistake curiosity? Success would be that the same dissociation appears across more ε=0.2 seeds, at least one other domain (e.g. quadruped), and ideally one other PbRL algorithm (e.g. PrefPPO), with a shared measurement protocol.

## Recommendation (coherent story, not three parallel hobbies)

Sequence matters.

1. **Lock the measurement protocol** on what we already have (log-based episode alignment + freeze predictors + collapse definition). That turns the pair from an anecdote into a reproducible diagnostic.
2. **Stress-test the diagnostic** with more ε=0.2 seeds and one second task (fork C, narrow). If the dissociation is rare, a method paper is premature; if it recurs, you have standing for A or B.
3. **Choose the main claim:**
   - If you want an **evaluation** contribution → fork A (metric that predicts usefulness without a full downstream run).
   - If you want an **algorithm** contribution → fork B (intervention that prevents amplification), using the diagnostic from A/C as the monitor.
4. Do not expand a full ε grid or new domains until the diagnostic is stable. Breadth without a fixed metric just multiplies anecdotes.

## What this repo already owns vs what is still missing

**Owned:** instrumentation, multi-seed evidence that ε=0.2 collapse is seed-dependent, pair evidence that pairwise accuracy is not enough, log timing that misalignment precedes collapse on the fail seed, lit pointers (Gao overoptimization; Tien misidentification; Hu query-policy; Kim RM eval).

**Missing for a general claim:** pre-registered metric definition; n large enough for prediction claims; ≥1 other task; optional second algorithm; for a method claim, a controlled intervention with ablations.

## One-sentence goal statement (use this)

We observed that pairwise preference accuracy can hide poor trajectory-level reward ordering that downstream RL amplifies; the goal now is to turn that into either a general evaluation principle (a cheap RM score that predicts usefulness) or a concrete training/optimization method that prevents the failure, and to show it is not just one PEBBLE seed.
