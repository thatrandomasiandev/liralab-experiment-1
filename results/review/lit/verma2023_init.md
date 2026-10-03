# Verma & Kambhampati 2023 — Data-driven reward initialization

**Citation:** Mudit Verma, Subbarao Kambhampati. *Data Driven Reward Initialization for Preference based Reinforcement Learning.* AAAI 2023 Workshop on Representation Learning for Responsible Human-Centric AI (R2HCAI). arXiv:2302.08733v1.  
**PDF:** `pdfs/verma2023_init.pdf` (full paper, 7 pages).  
**Quality:** provisional. The seed-sensitivity observation is on PEBBLE, which makes it relevant; the domains are 7×7 and 15×15 gridworlds with DQN, three runs, and the fix is an initialization heuristic.

## Exact claims

1. Finite preference queries admit “degenerate solutions (that is, significantly different, multiple reward models can equally explain the given trajectory preferences, thereby yielding very different agent policies)” (p. 2).
2. On the PEBBLE backbone, “the PbRL reward learning process is extremely sensitive to the reward function initialization and changing the random seed for the initialization can produce extremely positive or negative results” (p. 1).
3. Standard initializers are uniform in parameter space and patchy in state space (Figure 1–2, discussed pp. 1–2). They pretrain the reward by regression so that unsupervised-buffer states get a constant predicted reward, and report lower variance across three seeds and higher return than Xavier, ones, zeros, and orthonormal init on the gridworlds (Figure 4, p. 4 of the PDF / results section).
4. They treat degeneracy as mostly a small-data problem, with initialization as an additional, fixable source. They do not measure label flips.

## Setting and method

PEBBLE-style reward learning, DQN, discrete gridworld, scripted preferences. The intervention is before online preference learning: a regression warm-start on unlabeled exploration states. No Mistake-teacher flips, no episode-level proxy–true correlation, no freeze.

## Overlap with A, B, C, and memorization

| Question | Overlap | Quote / locus |
|----------|---------|----------------|
| **A** | **partial** | “multiple reward models can equally explain the given trajectory preferences, thereby yielding very different agent policies” (p. 2) is the static degeneracy claim. They locate the practical seed effect in initialization, not in a progress direction that on-policy pairs cannot see. |
| **B** | **none** | No detector beyond “try another init.” |
| **C** | **none** | The fix is initialization, which cannot act after a freeze on an already fitted network. |
| **Memorization / seed variability** | **partial on variability, none on memorization** | This is the paper that states seed-level swing of PEBBLE as a fact and ties it to degenerate rewards. The swing is at initialization on a gridworld. It is not a claim that one seed memorizes flipped labels along \(\hat m\) and another does not, and it is not a claim about numerics (hardware, determinism flags) changing a collapse. |

## What we must cite / not reinvent

Cite for “PEBBLE reward fits are seed-sensitive because several rewards explain the same preferences.” Do not cite them as having explained a post-freeze collapse, or as having tested memorization.
