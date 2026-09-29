"""nsd.versions host/GPU fields for versions.json."""
from __future__ import annotations

import os

from nsd.versions import host_gpu_fields


def test_host_gpu_fields_prefer_env(monkeypatch):
    monkeypatch.setenv("NSD_HOSTNAME", "e21-16")
    monkeypatch.setenv("NSD_GPU_NAME", "Tesla P100-PCIE-16GB")
    fields = host_gpu_fields()
    assert fields["hostname"] == "e21-16"
    assert fields["gpu_name"] == "Tesla P100-PCIE-16GB"


def test_host_gpu_fields_hostname_fallback(monkeypatch):
    monkeypatch.delenv("NSD_HOSTNAME", raising=False)
    monkeypatch.delenv("NSD_GPU_NAME", raising=False)
    fields = host_gpu_fields()
    assert isinstance(fields["hostname"], str)
    assert len(fields["hostname"]) > 0
