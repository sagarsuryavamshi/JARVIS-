"""Automatic local hardware detection and model sizing recommendations."""

from __future__ import annotations

import platform
from dataclasses import dataclass

import psutil


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware capabilities and recommended local model settings."""

    os_name: str
    os_version: str
    architecture: str
    cpu_cores: int
    total_ram_gb: float
    available_disk_gb: float
    recommended_llm: str
    recommended_num_ctx: int
    recommended_whisper: str


def detect_hardware_profile() -> HardwareProfile:
    """Inspect local CPU, RAM, OS, and disk to recommend optimal local models."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    total_ram_gb = round(mem.total / (1024 ** 3), 1)
    avail_disk_gb = round(disk.free / (1024 ** 3), 1)

    if total_ram_gb >= 24.0:
        rec_llm = "qwen3:14b"
        rec_ctx = 16384
        rec_whisper = "small.en"
    elif total_ram_gb >= 12.0:
        rec_llm = "qwen3:8b"
        rec_ctx = 8192
        rec_whisper = "base.en"
    else:
        rec_llm = "qwen3:4b"
        rec_ctx = 4096
        rec_whisper = "tiny.en"

    return HardwareProfile(
        os_name=platform.system(),
        os_version=platform.release(),
        architecture=platform.machine(),
        cpu_cores=psutil.cpu_count(logical=True) or 4,
        total_ram_gb=total_ram_gb,
        available_disk_gb=avail_disk_gb,
        recommended_llm=rec_llm,
        recommended_num_ctx=rec_ctx,
        recommended_whisper=rec_whisper,
    )
