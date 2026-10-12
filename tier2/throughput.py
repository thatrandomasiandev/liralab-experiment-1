"""Time a few published-width updates so Josh can set the Slurm walltime.

Synthetic data only. Does not read D4RL, Uni-RLHF, or any phase-2 file, and
does not call sbatch.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from tier2.iql import CODE_BATCH_SIZE, hyperparameters_for, train_iql
from tier2.reward import UNI_RLHF_ENSEMBLE, UNI_RLHF_HIDDEN, UNI_RLHF_LAYERS, UNI_RLHF_LR
from tier2.reward import build_ensemble, train_ensemble


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier 2 throughput on synthetic data")
    parser.add_argument("--reward-epochs", type=int, default=1)
    parser.add_argument("--iql-steps", type=int, default=20)
    parser.add_argument("--n-labels", type=int, default=256)
    parser.add_argument("--segment-length", type=int, default=8)
    parser.add_argument("--n-transitions", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generator = np.random.Generator(np.random.PCG64(args.seed))
    obs_dim, act_dim = 17, 6
    width = obs_dim + act_dim
    seg1 = generator.normal(size=(args.n_labels, args.segment_length, width))
    seg2 = generator.normal(size=(args.n_labels, args.segment_length, width))
    labels = generator.integers(0, 2, size=args.n_labels)
    models = build_ensemble(
        width,
        ensemble_size=UNI_RLHF_ENSEMBLE,
        hidden=UNI_RLHF_HIDDEN,
        n_layers=UNI_RLHF_LAYERS,
        seed=args.seed,
    )
    started = time.perf_counter()
    train_ensemble(
        models, seg1, seg2, labels, epochs=args.reward_epochs, lr=UNI_RLHF_LR, seed=args.seed
    )
    reward_seconds = time.perf_counter() - started
    n = args.n_transitions
    observations = generator.normal(size=(n, obs_dim))
    actions = generator.normal(size=(n, act_dim))
    hyper = hyperparameters_for("locomotion")
    started = time.perf_counter()
    train_iql(
        observations,
        actions,
        generator.normal(size=(n, obs_dim)),
        generator.normal(size=n),
        np.zeros(n),
        hyper,
        seed=args.seed,
        steps=args.iql_steps,
        batch_size=min(CODE_BATCH_SIZE, n),
    )
    iql_seconds = time.perf_counter() - started
    payload = {
        "device": "cpu",
        "reward_epochs": args.reward_epochs,
        "reward_seconds": reward_seconds,
        "reward_seconds_per_epoch": reward_seconds / args.reward_epochs,
        "iql_steps": args.iql_steps,
        "iql_seconds": iql_seconds,
        "iql_seconds_per_step": iql_seconds / args.iql_steps,
        "note": "Synthetic widths match the Uni-RLHF MLP and Appendix B IQL nets. Not a D4RL score.",
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
