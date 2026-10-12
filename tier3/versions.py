"""versions.json writer.

The writer stores the values it is given. It does not read the GPU or CUDA
of the machine it is imported on.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path


def write_versions(
    path: Path,
    *,
    gpu_type: str,
    cuda_version: str,
    seeds: Sequence[int],
    stratum: str,
) -> dict:
    payload = {
        "gpu_type": str(gpu_type),
        "cuda_version": str(cuda_version),
        "seeds": [int(seed) for seed in seeds],
        "stratum": str(stratum),
        "probed_this_machine": False,
    }
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return payload
