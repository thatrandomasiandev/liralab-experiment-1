"""Host / GPU fields for versions.json (written at run start)."""
from __future__ import annotations

import os
import socket
from typing import Any


def host_gpu_fields() -> dict[str, Any]:
    """Hostname and GPU name for versions.json.

    Prefers NSD_HOSTNAME / NSD_GPU_NAME exported by the job startup watchdog;
    falls back to socket.gethostname() and torch.cuda.get_device_name(0).
    """
    hostname = os.environ.get("NSD_HOSTNAME") or socket.gethostname()
    gpu_name = os.environ.get("NSD_GPU_NAME") or None
    if not gpu_name:
        try:
            import torch

            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001 — versions.json must still write
            gpu_name = None
    return {"hostname": hostname, "gpu_name": gpu_name}
