# Toneva et al. 2019 — example forgetting

**Citation:** Mariya Toneva et al. “An Empirical Study of Example Forgetting during Deep Neural Network Learning.” ICLR 2019.  
**URL:** https://arxiv.org/pdf/1812.05159  
**Read:** 2026-10-07; forgetting-event definition, §4 noisy-label experiment, Figures 3 and 5, and removal experiment.  
**Quality:** trust.

## Decisive result

With 20% CIFAR-10 label corruption, noisy examples have many more forgetting events and no noisy example is “unforgettable.” Removing examples by forgetting statistics can improve or preserve generalization, but deletion effects depend on which examples are removed.

## C1–C3

- **C1 — partial temporal precedent.** A final reproduction fraction misses when a flip was learned, forgotten, or relearned.
- **C2 — partial motivation.** Example-level difficulty matters, but no preference-noise matched-accuracy contrast.
- **C3 — partial warning.** Deletion is an intervention, not automatically an upper bound; removing labels also removes information.

Phase 2 should log flip reproduction over reward updates, not only at freeze.
