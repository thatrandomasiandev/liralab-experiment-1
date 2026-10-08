# Zhang et al. 2017 — random-label fitting

**Citation:** Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht, Oriol Vinyals. “Understanding Deep Learning Requires Rethinking Generalization.” ICLR 2017.  
**URL:** https://openreview.net/forum?id=Sy8gdB9xx  
**Read:** 2026-10-07; abstract and paper record, with the random-label experiment checked through the paper text surfaced by Scholar.  
**Quality:** trust — seminal peer-reviewed result with broad replication and uptake.

## Decisive result

The paper shows that standard convolutional networks trained with SGD can fit randomly permuted labels to zero training error. The abstract’s decisive sentence is that the networks “easily fit a random labeling of the training data.”

## C1–C3

- **C1 — partly pre-empts the generic premise.** Capacity to memorize arbitrary labels is established. It does not measure whether a preference reward model reproduces its realized flipped pairs, nor compare PEBBLE with RIME.
- **C2 — does not touch.** Labels are random, not margin-dependent versus uniform at matched accuracy.
- **C3 — does not touch.** No oracle removal and no downstream RL.

**Do not claim:** that noisy-label memorization by deep nets is new. The surviving object is the exact flip-reproduction rate and its association with downstream PbRL return.
