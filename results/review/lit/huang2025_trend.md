# Huang et al. 2025 — TREND

**Citation:** Shuaiyi Huang, Mara Levy, Anubhav Gupta, Daniel Ekpo, Ruijie Zheng. “TREND: Tri-teaching for Robust Preference-based Reinforcement Learning with Demonstrations.” ICRA 2025.  
**URL:** https://shuaiyihuang.github.io/publications/TREND/TREND_icra25.pdf  
**Read:** 2026-10-07; §§IV–V and Figures 2–6.  
**Quality:** provisional-to-trust — peer-reviewed and directly relevant, but five seeds, demonstration assistance, and limited filter accounting.

## Decisive result

Three reward models exchange small-loss preference pairs, combined with one to three expert demonstrations. Figure 5 right reports that, on Hammer, the selected data’s clean-label ratio reaches about 80% at 40% injected noise.

That clean-label ratio is precision/purity-like. The paper does not report recall, a confusion matrix, or which realized flips were rejected.

## C1–C3

- **C1 — partly pre-empts denoising-quality measurement.** It measures selected-set cleanliness and downstream success, but not reward-model reproduction of the noisy labels.
- **C2 — does not touch matched-accuracy noise type.**
- **C3 — does not touch exact-flip oracle correction/removal.**

TREND is the closest answer to the requested filter-quality search and sets a minimum Phase-2 reporting bar: precision, recall, and retained sample count by seed.
