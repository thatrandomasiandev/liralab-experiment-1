"""D4RL normalized score. Fu et al., arXiv 2004.07219.

The PDF states ``normalized score = 100 * (score − random score) / (expert score − random score)``.
A score of 0 is the random policy and a score of 100 is the domain expert.
Per-task reference returns are not copied here.
"""

from __future__ import annotations


def d4rl_normalized_score(score: float, random_score: float, expert_score: float) -> float:
    span = float(expert_score) - float(random_score)
    if span == 0.0:
        raise ValueError("expert score and random score are equal")
    return 100.0 * (float(score) - float(random_score)) / span
