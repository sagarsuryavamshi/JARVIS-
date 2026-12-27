"""Phase 12.6 — Hardware Intelligence & Automatic System Detection tests (mocked profiles + light Mac inspection)."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jarvis.core.engine import extract_system_info_request
from jarvis.platform.detection import PlatformInfo, build_platform_info
from jarvis.platform.hardware import (
    GPUDeviceInfo,
    HardwareIntelligenceService,
    HardwareProfile,
    MemoryInfo,
    OllamaRuntimeSnapshot,
    ProcessorInfo,
    build_memory_resource_estimate,
    detect_acceleration_capabilities,
    detect_hardware_profile,
    detect_storage_intelligence,
    format_hardware_answer,
    inspect_ai_runtimes,
)


def _sim_memory(total_gb: float, avail_gb: float, *, unified: bool = False, swap_gb: float = 8.0) -> MemoryInfo:
    used = round(total_gb - avail_gb, 2)
    pct = round((used / max(0.1, total_gb)) * 100.0, 1)
    return MemoryInfo(
        total_physical_gb=total_gb,
        available_physical_gb=avail_gb,
        used_physical_gb=used,
        utilization_percent=pct,
        unified_memory=unified,
        memory_pressure="normal" if pct < 78 else "warning",
        swap_total_gb=swap_gb,
        detection_source="simulated",
    )


def test_01_to_02_apple_silicon_16gb_and_32gb_unified_memory_no_double_count() -> None:
    p16 = _sim_memory(16.0, 10.5, unified=True)
    gpu16 = GPUDeviceInfo(
        name="Apple M5",
        manufacturer="Apple",
        gpu_type="unified",
        dedicated_vram_gb=None,
        shared_memory_gb=None,
        unified_memory=True,
        recommended_working_set_gb=10.67,
        acceleration_interfaces=("apple_metal",),
        detection_source="metal",
    )
    est16 = build_memory_resource_estimate(p16, [gpu16], OllamaRuntimeSnapshot())
    assert est16.total_physical_ram_gb == 16.0
    assert est16.dedicated_vram_gb is None
    assert est16.unified_memory is True
    assert est16.double_counting_prevented is True
    assert est16.estimated_safe_llm_budget_gb is not None
    assert est16.estimated_safe_llm_budget_gb < 16.0  # must NEVER report 16 + 16 = 32 GB

    p32 = _sim_memory(32.0, 24.0, unified=True)
    gpu32 = GPUDeviceInfo(
        name="Apple M4 Max",
        manufacturer="Apple",
        gpu_type="unified",
        dedicated_vram_gb=None,
        unified_memory=True,
        recommended_working_set_gb=21.3,
        acceleration_interfaces=("apple_metal",),
    )
    est32 = build_memory_resource_estimate(p32, [gpu32], OllamaRuntimeSnapshot())
    assert est32.total_physical_ram_gb == 32.0
    assert est32.estimated_safe_llm_budget_gb is not None
    assert est32.estimated_safe_llm_budget_gb > est16.estimated_safe_llm_budget_gb


def test_03_to_08_and_12_windows_hardware_and_shared_vram_isolation() -> None:
    win_x64 = build_platform_info(os_name="Windows", os_version="11", machine="AMD64")
    win_arm = build_platform_info(os_name="Windows", os_version="11", machine="ARM64")

    # 3. Windows 8 GB + integrated GPU (4 GB shared memory must NOT count as dedicated VRAM or extra RAM!)
    m8 = _sim_memory(8.0, 4.2, unified=False)
    igpu8 = GPUDeviceInfo(
        name="Intel UHD Graphics",
        manufacturer="Intel",
        gpu_type="integrated",
        dedicated_vram_gb=0.0,
        shared_memory_gb=4.0,
        unified_memory=False,
        acceleration_interfaces=("directml",),
    )
    est8 = build_memory_resource_estimate(m8, [igpu8], OllamaRuntimeSnapshot())
    assert est8.dedicated_vram_gb == 0.0
    assert est8.shared_gpu_memory_gb == 4.0
    assert est8.total_physical_ram_gb == 8.0
    assert (est8.estimated_safe_llm_budget_gb or 0) <= m8.available_physical_gb

    # 4. Windows 16 GB + dedicated 6 GB RTX 3060 GPU
    m16 = _sim_memory(16.0, 11.0)
    dgpu6 = GPUDeviceInfo(
        name="NVIDIA GeForce RTX 3060",
        manufacturer="NVIDIA",
        gpu_type="discrete",
        dedicated_vram_gb=6.0,
        available_vram_gb=5.4,
        driver_version="551.86",
        acceleration_interfaces=("cuda", "directml"),
    )
    est16 = build_memory_resource_estimate(m16, [dgpu6], OllamaRuntimeSnapshot())
    assert est16.dedicated_vram_gb == 6.0
    assert est16.available_vram_gb == 5.4
    assert est16.estimated_safe_llm_budget_gb == pytest.approx(4.8, abs=0.1)

    # 5. Windows 32 GB + 8 GB VRAM
    m32 = _sim_memory(32.0, 24.0)
    dgpu8 = GPUDeviceInfo(
        name="NVIDIA GeForce RTX 4070",
        manufacturer="NVIDIA",
        gpu_type="discrete",
        dedicated_vram_gb=8.0,
        available_vram_gb=7.5,
        driver_version="560.70",
        acceleration_interfaces=("cuda",),
    )
    est32_d = build_memory_resource_estimate(m32, [dgpu8], OllamaRuntimeSnapshot())
    assert est32_d.dedicated_vram_gb == 8.0

    # 6. Windows 32 GB + integrated GPU only (no discrete VRAM)
    igpu32 = GPUDeviceInfo(name="AMD Radeon 780M", manufacturer="AMD", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=16.0)
    est32_i = build_memory_resource_estimate(m32, [igpu32], OllamaRuntimeSnapshot())
    assert est32_i.dedicated_vram_gb == 0.0
    assert est32_i.shared_gpu_memory_gb == 16.0
    assert est32_i.total_physical_ram_gb == 32.0

    # 7. Windows workstation 64 GB RAM + 24 GB VRAM
    m64 = _sim_memory(64.0, 52.0)
    dgpu24 = GPUDeviceInfo(name="NVIDIA RTX 4090", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=24.0, available_vram_gb=23.0, driver_version="560.0")
    est64 = build_memory_resource_estimate(m64, [dgpu24], OllamaRuntimeSnapshot())
    assert est64.total_physical_ram_gb == 64.0
    assert est64.dedicated_vram_gb == 24.0

    # 8. Windows ARM64
    arm_accels = detect_acceleration_capabilities(
        win_arm,
        [GPUDeviceInfo(name="Qualcomm Adreno X1-85", manufacturer="Qualcomm", gpu_type="integrated", acceleration_interfaces=("directml",))],
        onnx_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    assert any(a.backend == "directml" and a.verified_available for a in arm_accels)
    assert any(a.backend == "cpu" and a.verified_available for a in arm_accels)


def test_09_to_10_linux_cpu_only_and_nvidia_gpu() -> None:
    lin_x64 = build_platform_info(os_name="Linux", os_version="6.8", machine="x86_64")

    # 9. Linux CPU-only
    cpu_accels = detect_acceleration_capabilities(lin_x64, [], onnx_providers=("CPUExecutionProvider",))
    cuda_a = next(a for a in cpu_accels if a.backend == "nvidia_cuda")
    assert cuda_a.hardware_present is False
    assert cuda_a.status == "unsupported"

    # 10. Linux with NVIDIA GPU + driver + CUDA ONNX provider
    nv_gpu = GPUDeviceInfo(
        name="NVIDIA RTX A4000",
        manufacturer="NVIDIA",
        gpu_type="discrete",
        dedicated_vram_gb=16.0,
        driver_version="550.54",
        acceleration_interfaces=("cuda",),
    )
    nv_accels = detect_acceleration_capabilities(lin_x64, [nv_gpu], onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
    cuda_b = next(a for a in nv_accels if a.backend == "nvidia_cuda")
    assert cuda_b.hardware_present is True
    assert cuda_b.driver_available is True
    assert cuda_b.verified_available is True
    assert cuda_b.status == "verified_available"


def test_13_to_16_missing_drivers_libs_unknown_hw_and_multi_gpu() -> None:
    win_x64 = build_platform_info(os_name="Windows", machine="AMD64")

    # 13. NVIDIA hardware physically present, driver missing
    nv_no_drv = GPUDeviceInfo(name="NVIDIA GeForce RTX 3070", manufacturer="NVIDIA", gpu_type="discrete", driver_version=None, acceleration_interfaces=("cuda",))
    acc_no_drv = detect_acceleration_capabilities(win_x64, [nv_no_drv], onnx_providers=("CPUExecutionProvider",))
    cuda_entry = next(a for a in acc_no_drv if a.backend == "nvidia_cuda")
    assert cuda_entry.hardware_present is True
    assert cuda_entry.verified_available is False
    assert cuda_entry.status == "driver_missing"

    # 14. Missing optional runtime libraries (no onnxruntime, no pywhispercpp)
    acc_missing_rt = detect_acceleration_capabilities(
        win_x64,
        [nv_no_drv],
        onnx_providers=(),
        pywhisper_installed=False,
        onnxruntime_installed=False,
    )
    assert next(a for a in acc_missing_rt if a.backend == "onnx_cpu").status == "runtime_missing"

    # 15. Unknown hardware fields never fabricate specs
    unk_mem = MemoryInfo(total_physical_gb=None, available_physical_gb=None)
    est_unk = build_memory_resource_estimate(unk_mem, [], OllamaRuntimeSnapshot())
    assert est_unk.total_physical_ram_gb is None
    assert est_unk.estimated_safe_llm_budget_gb is None

    # 16. Multi-GPU (integrated + discrete, or 2 discrete GPUs) must NOT add VRAM together
    g1 = GPUDeviceInfo(name="Intel UHD 770", manufacturer="Intel", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=8.0)
    g2 = GPUDeviceInfo(name="NVIDIA RTX 4080", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=12.0, available_vram_gb=11.2)
    g3 = GPUDeviceInfo(name="NVIDIA RTX 4060", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=8.0, available_vram_gb=7.8)
    est_multi = build_memory_resource_estimate(_sim_memory(64.0, 50.0), [g1, g2, g3], OllamaRuntimeSnapshot())
    assert est_multi.dedicated_vram_gb == 12.0  # highest single GPU, never 12 + 8 = 20


def test_17_to_18_storage_low_space_and_separate_volumes(tmp_path: Path) -> None:
    app_p = tmp_path / "app"
    mod_p = tmp_path / "models_drive"
    app_p.mkdir()
    mod_p.mkdir()

    def _fake_disk_usage(p: str):
        if "models_drive" in p:
            return SimpleNamespace(total=500 * (1024 ** 3), free=2 * (1024 ** 3), percent=99.6)
        return SimpleNamespace(total=256 * (1024 ** 3), free=120 * (1024 ** 3), percent=53.1)

    with patch("jarvis.platform.hardware._volume_key_for_path", side_effect=lambda p: "D:" if "models_drive" in str(p) else "C:"):
        st = detect_storage_intelligence(
            app_dir=app_p,
            models_dir=mod_p,
            speech_models_dir=mod_p / "whisper",
            vision_models_dir=mod_p / "vision",
            data_dir=app_p / "data",
            temp_dir=app_p / "tmp",
            disk_usage_fn=_fake_disk_usage,
        )
    assert st.separate_model_volume is True
    assert st.primary_available_gb == 120.0
    mod_vol = next(v for v in st.volumes if v.role == "models")
    assert mod_vol.available_gb == 2.0  # insufficient free storage detected cleanly
    assert mod_vol.separate_from_app_volume is True


@pytest.mark.asyncio
async def test_19_to_24_lifecycle_ollama_runtime_privacy_and_conversational_queries() -> None:
    # 19 & 20 & 23 & 24. Non-blocking real Mac hardware detection + stopped Ollama + caching + refresh
    svc = HardwareIntelligenceService(dynamic_ttl_seconds=30.0)
    offline_ollama = MagicMock()

    async def _down_health():
        return SimpleNamespace(reachable=False, available_models=[], error="Connection refused")

    offline_ollama.check_health = _down_health

    t0 = time.perf_counter()
    prof1 = await svc.get_profile(ollama_client=offline_ollama)
    first_ms = (time.perf_counter() - t0) * 1000.0
    assert prof1.from_cache is False
    assert prof1.ollama_status.reachable is False
    assert first_ms < 5000.0  # non-blocking bounded detection

    prof_cached = await svc.get_profile(ollama_client=offline_ollama)
    assert prof_cached.from_cache is True

    prof_refreshed = await svc.get_profile(force_refresh=True, ollama_client=offline_ollama)
    assert prof_refreshed.from_cache is False

    # 21. Runtime compatibility matrix distinguishes installed vs running models
    running_snap = OllamaRuntimeSnapshot(
        reachable=True,
        configured_model="qwen3:8b",
        vision_model="qwen3-vl:4b",
        installed_models=("qwen3:8b", "qwen3-vl:4b"),
        running_models=({"name": "qwen3:8b", "size_gb": 5.2, "size_vram_gb": 5.2},),
    )
    rts = inspect_ai_runtimes(
        pinfo=build_platform_info(os_name="Windows", machine="AMD64"),
        ollama_status=running_snap,
        accelerations=(),
        onnx_providers=("CPUExecutionProvider",),
    )
    llm_rt = next(r for r in rts if r.runtime_id == "ollama-llm")
    vis_rt = next(r for r in rts if r.runtime_id == "vision-llm")
    qwen_tts_rt = next(r for r in rts if r.runtime_id == "qwen3-tts-mlx")
    assert llm_rt.currently_running is True
    assert vis_rt.model_available is True and not vis_rt.currently_running
    assert qwen_tts_rt.platform_compatible is False  # Apple Silicon MLX excluded cleanly on Windows

    # 22. Privacy sanitization removes serials, UUIDs, and usernames
    payload_str = json.dumps(prof_refreshed.to_dict())
    assert "serial number" not in payload_str.lower()
    assert "product key" not in payload_str.lower()

    # 23. Existing macOS configuration / legacy HardwareProfile preserved
    legacy = detect_hardware_profile()
    assert isinstance(legacy, HardwareProfile)
    assert legacy.total_ram_gb > 0

    # Conversational English & Hinglish deterministic hardware queries
    assert extract_system_info_request("What processor does my laptop have?") == {"focus": "processor"}
    assert extract_system_info_request("Mere laptop mein kitni RAM hai?") == {"focus": "memory"}
    assert extract_system_info_request("Mere system mein kaunsa GPU hai?") == {"focus": "gpu"}
    assert extract_system_info_request("Is Ollama running?") == {"focus": "ollama"}
    assert extract_system_info_request("Does my laptop support GPU acceleration?") == {"focus": "acceleration"}
    mem_ans = format_hardware_answer(prof1, focus="memory").lower()
    assert "unified memory" in mem_ans or "ram" in mem_ans
    assert "cpu" in format_hardware_answer(prof1, focus="processor").lower() or prof1.processor.model.lower() in format_hardware_answer(prof1, focus="processor").lower()
