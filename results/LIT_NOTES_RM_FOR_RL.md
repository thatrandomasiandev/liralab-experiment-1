# Lit notes: what makes a preference-learned RM useful for downstream RL?

Question from postdoc (not "does noise hurt," but why similarly accurate RMs yield different optimization outcomes).

## Working claim from our data

Pairwise preference accuracy can match (~0.60 held-out) while the scalar reward field ranks episode returns differently, and SAC then amplifies that into opposite finals. So the useful property is closer to trajectory/return-level alignment under the policy's distribution than to aggregate pairwise accuracy.

### Two schools → Walker mapping (for Ruiqi Q3)

1. **Misidentification (Tien; Kim):** pairwise / bench accuracy can look fine while optimization sees the wrong ranking.  
   **Walker:** freeze held-out ties (~0.597 vs 0.598) with opposite episode Σˆr↔Σr; cross-RM pred corr ~0; visitation similar.

2. **Overoptimization / query–policy (Gao; Hu):** more optimization pressure on a flawed proxy (and d^π shift) hurts gold.  
   **Walker:** after freeze, fail proxy↑ true↓ (~310k SAC steps); survivors keep proxy and true rising together.

Unified Exp1 package: `exp1_ruiqi_three_asks.py` → `ruiqi_three_asks_summary.json`.

## Papers to start with

Gao, Schulman, Hilton (2023). Scaling Laws for Reward Model Overoptimization. https://arxiv.org/abs/2210.10760
Optimizing a proxy RM too hard hurts gold performance (Goodhart). Directly supports our post-freeze amplification story: once ˆr is frozen, more SAC steps can make things worse if ˆr is the wrong landscape.

Tien, He, Erickson, Dragan, Brown (2022/23). Causal Confusion and Reward Misidentification in Preference-Based Reward Learning. https://arxiv.org/abs/2204.06601
Preference-learned rewards can have low test error and still fail when optimized; distractors, preference noise, and partial observability worsen misidentification. Closest robotics/PbRL statement of "accuracy ≠ optimizable alignment."

Hu, Li, Zhan, Jia, Zhang (ICLR 2024). Query-Policy Misalignment in Preference-Based Reinforcement Learning. https://arxiv.org/abs/2305.17400
Selecting queries to improve global RM quality need not help the current policy; alignment of feedback with d^π matters. Built on PEBBLE. Supports reading held-out as a global score that can miss on-policy usefulness.

Kim et al. (2025). Rethinking Reward Model Evaluation Through the Lens of Reward Overoptimization. https://arxiv.org/abs/2505.12763
Argues existing RM benchmarks correlate weakly with optimized-policy performance; proposes evaluating RMs via overoptimization dynamics. Same meta-point in the LLM-RLHF setting.

Also on the pile (skim next): work arguing preference learners do not necessarily recover rankings; PEBBLE (Lee et al. 2021) as the base algorithm; any papers on RM calibration / ensemble disagreement as optimism under distribution shift.

## How this maps to our metrics

| Lit theme | Our operationalization |
|-----------|------------------------|
| Pairwise accuracy insufficient | held-out / on-policy preference acc vs final return |
| Overoptimization | post-freeze proxy↑ true↓; long freeze after max_feedback |
| Distribution shift / query-policy | freeze visitation still similar; difference in scoring |
| Trajectory-level ranking | episode Σˆr ↔ Σr correlation |
| Causal / spurious features | not measured yet (needs feature ablations or RM interpretability) |
| Uncertainty | ensemble std; so far not the separator |

## Reading order

1. Tien et al. (misidentification under preference noise)
2. Gao et al. (overoptimization curves)
3. Hu et al. (PEBBLE-specific query-policy angle)
4. Kim et al. (evaluation mismatch)
