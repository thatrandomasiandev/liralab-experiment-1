"""Entry point Josh runs on a login node or in a job. Does not download or sbatch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tier2.iql import hyperparameters_for, prepare_rewards, train_iql
from tier2.noise import apply_extra_flips
from tier2.relabel import METHODS, relabel_transitions
from tier2.score import d4rl_normalized_score
from tier2.sources import (
    CLONE_COMMAND,
    D4RL_COMMAND,
    DRIVE_NOTE,
    TASK_FAMILY,
    TIER2_TASKS,
    load_preference_labels,
    load_transitions_npz,
    segments_from_starts,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tier 2 relabel and IQL. No download, no sbatch.")
    parser.add_argument("--task", required=True, choices=TIER2_TASKS)
    parser.add_argument("--labels", type=Path, help="Path to crowdsource_human_labels")
    parser.add_argument("--transitions", type=Path, help="Local D4RL npz")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--query-length", type=int, default=200)
    parser.add_argument("--reward-epochs", type=int, default=50)
    parser.add_argument("--iql-steps", type=int, default=1_000_000)
    parser.add_argument("--max-transitions", type=int, default=0, help="0 keeps the full file")
    parser.add_argument(
        "--reward-source",
        choices=("method", "dataset"),
        default="method",
        help="dataset is the raw env-reward comparator only",
    )
    parser.add_argument("--random-score", type=float, default=None)
    parser.add_argument("--expert-score", type=float, default=None)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.labels is None or args.transitions is None:
        print(CLONE_COMMAND)
        print(D4RL_COMMAND)
        print(DRIVE_NOTE)
        return 2
    labels = load_preference_labels(args.labels, args.task)
    flipped = apply_extra_flips(labels.labels, args.noise, args.seed)
    transitions = load_transitions_npz(args.transitions)
    if args.max_transitions:
        keep = int(args.max_transitions)
        transitions = type(transitions)(
            observations=transitions.observations[:keep],
            actions=transitions.actions[:keep],
            next_observations=transitions.next_observations[:keep],
            rewards=transitions.rewards[:keep],
            terminals=transitions.terminals[:keep],
        )
    seg1 = segments_from_starts(
        transitions.observations, transitions.actions, labels.indices_1, args.query_length
    )
    seg2 = segments_from_starts(
        transitions.observations, transitions.actions, labels.indices_2, args.query_length
    )
    features = np.concatenate([transitions.observations, transitions.actions], axis=-1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = relabel_transitions(
        features,
        seg1,
        seg2,
        flipped,
        seed=args.seed,
        epochs=args.reward_epochs,
        rime_updates=args.reward_epochs,
        device=device,
    )
    family = TASK_FAMILY[args.task]
    hyper = hyperparameters_for(family)
    if args.reward_source == "dataset":
        iql_rewards = prepare_rewards(family, transitions.rewards, transitions.terminals)
    else:
        # Preference-trained rewards. The dataset reward is not used.
        iql_rewards = result.rewards["flap"]
    trained = train_iql(
        transitions.observations,
        transitions.actions,
        transitions.next_observations,
        iql_rewards,
        transitions.terminals,
        hyper,
        seed=args.seed,
        steps=args.iql_steps,
        device=device,
    )
    payload = {
        "task": args.task,
        "noise": args.noise,
        "seed": args.seed,
        "reward_source": args.reward_source,
        "bound_implementation": result.bound_implementation,
        "methods": list(METHODS),
        "iql_steps": trained.steps,
        "normalized_score": None,
    }
    payload["normalized_score_hook"] = (
        f"{d4rl_normalized_score.__module__}.{d4rl_normalized_score.__name__}"
    )
    if args.random_score is not None and args.expert_score is not None:
        payload["reference_scores"] = {
            "random": args.random_score,
            "expert": args.expert_score,
        }
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "run.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
