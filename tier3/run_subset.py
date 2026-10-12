"""Subset runner Josh starts on the node. It does not download weights.

Exit 2 when the local weight directories are absent. Generation and gold
scoring import vLLM and transformers only after that check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tier3.models import GOLD, POLICY, PROXY_BACKBONE, SUBSET_FRACTION
from tier3.shards import STAGES


def weights_ready(weights_dir: Path) -> bool:
    root = Path(weights_dir)
    needed = (
        root / "policy" / "config.json",
        root / "proxy_backbone" / "config.json",
        root / "gold" / "config.json",
    )
    return all(path.is_file() for path in needed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tier 3 1% subset stage. Does not download.")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--fraction", type=float, default=SUBSET_FRACTION)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Run the stage. Omitted, the process refuses even if weights exist.",
    )
    args = parser.parse_args(argv)
    if not args.execute:
        print(
            "refusing: pass --execute on the node after weights are local. "
            "The setup does not launch this stage.",
            file=sys.stderr,
        )
        return 2
    if not weights_ready(args.weights_dir):
        print(
            "refusing: policy, proxy_backbone, and gold config.json are not all under "
            f"{args.weights_dir}. This script does not download weights.",
            file=sys.stderr,
        )
        print(
            f"expected ids: policy {POLICY['id']}@{POLICY['revision']}; "
            f"backbone {PROXY_BACKBONE['id']}@{PROXY_BACKBONE['revision']}; "
            f"gold {GOLD['id']}@{GOLD['revision']}",
            file=sys.stderr,
        )
        return 2
    import json

    from tier3.stages import fill_generation_shards, fill_gold_shards

    out = args.weights_dir.parent / "tier3_subset_out"
    prompt_file = args.weights_dir.parent / "prompts.json"
    if args.stage == "generation":
        if not prompt_file.is_file():
            print(f"refusing: prompts file is absent ({prompt_file})", file=sys.stderr)
            return 2
        from tier3.generate import generate_pool
        from tier3.prompts import subset_ids

        prompts = subset_ids(json.loads(prompt_file.read_text()), args.fraction)
        fill_generation_shards(
            out,
            prompts,
            256,
            lambda pending, n: generate_pool(str(args.weights_dir / "policy"), pending, n),
        )
        return 0
    if args.stage == "gold_scoring":
        from tier3.score_gold import score_texts

        gen_dir = out / "generation"
        if not gen_dir.is_dir() or not any(gen_dir.glob("*.json")):
            print(f"refusing: generation shards are absent under {gen_dir}", file=sys.stderr)
            return 2
        shards = sorted(gen_dir.glob("[0-9]*.json"))
        prompts = []
        completions = []
        for path in shards:
            payload = json.loads(path.read_text())
            prompts.append(payload["prompt"])
            completions.append(payload["texts"])
        fill_gold_shards(
            out,
            prompts,
            completions,
            lambda batch_prompts, batch_responses: score_texts(
                str(args.weights_dir / "gold"),
                batch_prompts,
                batch_responses,
            ),
        )
        return 0
    print(
        f"stage {args.stage} reads pairs.npz under {out}. "
        "Keys: features, seg1_index, seg2_index, labels. "
        "Absent file means this stage has not started.",
        file=sys.stderr,
    )
    pairs_path = out / "pairs.npz"
    if not pairs_path.is_file():
        print(f"refusing: {pairs_path} is absent. No shard is written.", file=sys.stderr)
        return 2
    import numpy as np

    from tier3.models import PROXY_SEEDS
    from tier3.shards import run_sharded

    bundle = np.load(pairs_path)
    if args.stage == "proxy_training":
        from tier3.proxy_head import fit_scalar_head

        def produce(shard_id: int) -> dict:
            seed = int(PROXY_SEEDS[shard_id])
            model = fit_scalar_head(
                bundle["features"],
                bundle["seg1_index"],
                bundle["seg2_index"],
                bundle["labels"],
                seed=seed,
            )
            dest = out / "proxy_training" / f"head-{seed}.pt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            import torch

            torch.save(model.state_dict(), dest)
            return {"seed": seed, "state_dict": str(dest)}

        run_sharded(out, "proxy_training", len(PROXY_SEEDS), produce)
        return 0
    from nsd.flap import FOLD_STEPS_DEFAULT
    from tier3.flip_gap import full_versus_last_layer_gap
    from tier3.proxy_head import new_scalar_head

    features = np.asarray(bundle["features"], dtype=np.float64)
    seg1 = features[np.asarray(bundle["seg1_index"], dtype=np.int64)]
    seg2 = features[np.asarray(bundle["seg2_index"], dtype=np.int64)]
    labels = np.asarray(bundle["labels"])

    def produce_fold(shard_id: int) -> dict:
        seed = int(PROXY_SEEDS[shard_id])
        base = new_scalar_head(features.shape[1], seed=seed)
        report = full_versus_last_layer_gap(
            seg1,
            seg2,
            labels,
            build_model=lambda: new_scalar_head(features.shape[1], seed=seed),
            base_model=base,
            seed=seed,
            steps=FOLD_STEPS_DEFAULT,
        )
        return {
            "seed": seed,
            "mean_abs_gap": report["mean_abs_gap"],
            "max_abs_gap": report["max_abs_gap"],
        }

    run_sharded(out, "fold_refits", len(PROXY_SEEDS), produce_fold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
