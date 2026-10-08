# Liu et al. 2020 — Early-Learning Regularization

**Citation:** Sheng Liu, Jonathan Niles-Weed, Narges Razavian, Carlos Fernandez-Granda. “Early-Learning Regularization Prevents Memorization of Noisy Labels.” NeurIPS 2020.  
**URL:** https://proceedings.neurips.cc/paper/2020/file/ea89621bee7c88b2c5be6681c8ef4906-Paper.pdf  
**Read:** 2026-10-07; full main paper, especially Figure 1, §2, §3, and §4.  
**Quality:** trust.

## Decisive result

Figure 1 partitions corrupted examples into those predicted as the true class, those “memorized” because the prediction equals the wrong stored label, and neither. Cross-entropy eventually drives the noisy-label memorized fraction upward; ELR suppresses it while improving test accuracy. Section 3 states that, in the analyzed limit, the classifier memorizes all noisy labels.

## C1–C3

- **C1 — partly pre-empts the measurement form.** Counting corrupted examples reproduced in the corrupted direction, and showing a robust learner lowers that fraction while improving outcomes, already exists in classification. The remaining gap is the frozen preference RM, PEBBLE/RIME protocol, and downstream policy return.
- **C2 — does not establish a noise-type ordering.**
- **C3 — partly motivates but does not provide an exact-flip downstream RL ceiling.**

This is the closest non-RL precedent and must be discussed, not relegated to a generic noisy-label citation.
