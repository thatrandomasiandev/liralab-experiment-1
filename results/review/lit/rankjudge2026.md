# Tang et al. 2026 — RankJudge

**Citation:** Zhenwei Tang, Zhaoyan Liu, Rasa Hosseinzadeh, Tongzi Wu, Keyvan Golestan, and Jesse C. Cresswell. “RankJudge: A Multi-Turn LLM-as-a-Judge Synthetic Benchmark Generator.” arXiv:2605.21748, 20 May 2026.  
**URL:** https://arxiv.org/pdf/2605.21748  
**Read:** 2026-10-18; abstract and Appendix B.1.  
**Quality:** provisional — preprint. The variance section is a sandwich formula for their leaderboard.

## Decisive result

Bradley–Terry Elo is their primary score because the sandwich variance has a closed form. The cluster is the conversation pair, not the annotator: one pair contributes one match per judge, so an ambiguous pair moves many judges together.

## Quote

Appendix B.1: “We therefore report a sandwich variance estimator with clustering at the pair level.” The reason given is that “a pair that happens to be ambiguous will fool many judges simultaneously.”

## Label-dependence claim

This is judge dependence on one item, the same axis as Balasubramanian et al. (2026), implemented as a cluster-robust Bradley–Terry standard error. It is not annotator clustering.
