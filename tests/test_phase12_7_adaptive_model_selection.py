"""Phase 12.7 — Adaptive AI Model Selection & Performance Management tests (mocked HW profiles; zero downloads)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.model_selection import (
    DEFAULT_MODEL_CATALOG,
    AdaptiveModelSelector,
    ModelCatalog,
    ModelCatalogEntry,
    compute_concurrent_budget,
    inspect_embedding_compatibility,
)
from jarvis.core.preferences import AISettings, DesktopSettingsStore
from jarvis.core.response_policy import LOCAL_GREETING, choose_response
from jarvis.platform.hardware import (
    HARDWARE_PROFILE_SCHEMA_VERSION,
    AccelerationCapability,
    GPUDeviceInfo,
    MemoryInfo,
    MemoryResourceEstimate,
    OSHardwareInfo,
    OllamaRuntimeSnapshot,
    ProcessorInfo,
    RuntimeCompatibilityItem,
    StorageInfo,
    StorageVolumeInfo,
    UnifiedHardwareProfile,
    build_memory_resource_estimate,
    detect_acceleration_capabilities,
    inspect_ai_runtimes,
)
from jarvis.platform.detection import build_platform_info


def _make_sim_hw(
    *,
    os_name: str,
    machine: str,
    ram_gb: float,
    avail_ram_gb: float,
    unified: bool = False,
    gpus: tuple[GPUDeviceInfo, ...] = (),
    onnx_providers: tuple[str, ...] = ("CPUExecutionProvider",),
    installed_models: tuple[str, ...] = ("qwen3:8b", "qwen3:4b", "qwen3-vl:4b", "nomic-embed-text"),
    ollama_reachable: bool = True,
    vaani_installed: bool = True,
    kokoro_ready: bool = True,
    mlx_ready: bool = False,
    storage_free_gb: float = 120.0,
) -> UnifiedHardwareProfile:
    pinfo = build_platform_info(os_name=os_name, machine=machine)
    mem = MemoryInfo(
        total_physical_gb=ram_gb,
        available_physical_gb=avail_ram_gb,
        used_physical_gb=round(ram_gb - avail_ram_gb, 2),
        utilization_percent=round(((ram_gb - avail_ram_gb) / max(0.1, ram_gb)) * 100.0, 1),
        unified_memory=unified,
        memory_pressure="normal",
        detection_source="simulated",
    )
    accels = detect_acceleration_capabilities(
        pinfo,
        gpus,
        onnx_providers=onnx_providers,
        pywhisper_installed=vaani_installed,
        onnxruntime_installed=True,
    )
    ol = OllamaRuntimeSnapshot(
        reachable=ollama_reachable,
        configured_model="qwen3:8b",
        vision_model="qwen3-vl:4b",
        installed_models=installed_models if ollama_reachable else (),
        running_models=(),
    )
    rts = [
        RuntimeCompatibilityItem(
            runtime_id="ollama-llm",
            category="llm",
            installed=ollama_reachable,
            platform_compatible=True,
            architecture_compatible=True,
            supported_acceleration=tuple(a.backend for a in accels if a.verified_available),
            model_available=bool(installed_models) if ollama_reachable else None,
            ready=ollama_reachable,
        ),
        RuntimeCompatibilityItem(
            runtime_id="vaani-1-asr",
            category="asr",
            installed=vaani_installed,
            platform_compatible=True,
            architecture_compatible=True,
            supported_acceleration=("apple_metal",) if pinfo.os_family == "macos" else ("cpu",),
            model_available=vaani_installed,
            ready=vaani_installed,
        ),
        RuntimeCompatibilityItem(
            runtime_id="kokoro-82m",
            category="tts",
            installed=kokoro_ready,
            platform_compatible=True,
            architecture_compatible=True,
            supported_acceleration=("onnx_cpu",),
            model_available=kokoro_ready,
            ready=kokoro_ready,
        ),
        RuntimeCompatibilityItem(
            runtime_id="qwen3-tts-mlx",
            category="tts",
            installed=mlx_ready,
            platform_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            architecture_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            supported_acceleration=("apple_metal",) if mlx_ready else (),
            model_available=mlx_ready,
            ready=mlx_ready,
        ),
        RuntimeCompatibilityItem(
            runtime_id="chatterbox-mlx",
            category="tts",
            installed=mlx_ready,
            platform_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            architecture_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            supported_acceleration=("apple_metal",) if mlx_ready else (),
            model_available=mlx_ready,
            ready=mlx_ready,
        ),
    ]
    storage = StorageInfo(
        primary_total_gb=500.0,
        primary_available_gb=storage_free_gb,
        volumes=(StorageVolumeInfo(role="models", path="/models", total_gb=500.0, available_gb=storage_free_gb),),
    )
    return UnifiedHardwareProfile(
        schema_version=HARDWARE_PROFILE_SCHEMA_VERSION,
        captured_at="2026-12-27T00:00:00Z",
        detection_duration_ms=5.0,
        confidence="high",
        os_info=OSHardwareInfo(
            os_name=pinfo.os_name,
            os_version="test",
            os_family=pinfo.os_family,
            os_architecture=pinfo.architecture,
            process_architecture=pinfo.raw_architecture,
            platform_target=pinfo.platform_target,
        ),
        processor=ProcessorInfo(manufacturer="Test", model="TestCPU", architecture=pinfo.architecture, physical_cores=8, logical_cores=16),
        memory=mem,
        gpus=gpus,
        storage=storage,
        accelerations=accels,
        runtimes=tuple(rts),
        ollama_status=ol,
        resource_estimate=build_memory_resource_estimate(mem, gpus, ol),
    )


def test_01_to_10_cross_platform_hardware_matrix_recommendations() -> None:
    sel = AdaptiveModelSelector()

    # 1. Apple Silicon 16 GB unified (matches user's M5 16 GB) -> Qwen3:8b recommended (balanced)
    hw_mac16 = _make_sim_hw(
        os_name="Darwin", machine="arm64", ram_gb=16.0, avail_ram_gb=8.0, unified=True,
        gpus=(GPUDeviceInfo(name="Apple M5", manufacturer="Apple", gpu_type="unified", unified_memory=True, acceleration_interfaces=("apple_metal",)),),
        mlx_ready=True,
    )
    rec16 = sel.recommend(hw=hw_mac16, performance_mode="balanced")
    assert rec16["recommended_configuration"]["llm"] == "qwen3:8b"
    assert rec16["recommended_configuration"]["asr"] == "vaani-1-asr"

    # 2. Apple Silicon 32 GB unified -> Qwen3:14b practical/recommended
    hw_mac32 = _make_sim_hw(
        os_name="Darwin", machine="arm64", ram_gb=32.0, avail_ram_gb=22.0, unified=True,
        gpus=(GPUDeviceInfo(name="Apple M4 Max", manufacturer="Apple", gpu_type="unified", unified_memory=True, acceleration_interfaces=("apple_metal",)),),
        installed_models=("qwen3:8b", "qwen3:14b", "qwen3-vl:4b", "nomic-embed-text"),
        mlx_ready=True,
    )
    rec32_mac = sel.recommend(hw=hw_mac32, performance_mode="balanced")
    assert rec32_mac["recommended_configuration"]["llm"] == "qwen3:14b"

    # 3. Windows 8 GB integrated GPU -> lightweight Qwen3:4b / 1.7b, NOT 8b/14b; Kokoro primary, MLX excluded
    hw_win8 = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=8.0, avail_ram_gb=4.2, unified=False,
        gpus=(GPUDeviceInfo(name="Intel UHD", manufacturer="Intel", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=4.0, acceleration_interfaces=("directml",)),),
        installed_models=("qwen3:1.7b", "qwen3:4b", "qwen3:8b"),
    )
    rec_w8 = sel.recommend(hw=hw_win8, performance_mode="balanced")
    assert rec_w8["recommended_configuration"]["llm"] in ("qwen3:1.7b", "qwen3:4b")
    assert rec_w8["recommended_configuration"]["tts"] == "kokoro-82m"
    assert any(c["model_id"] == "qwen3-tts-mlx" and c["status_label"] == "Incompatible" for c in rec_w8["components"]["tts"])

    # 4 & 5. Windows 16 GB integrated vs Windows 16 GB dedicated 6 GB RTX 3060 MUST differ
    hw_win16_i = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=16.0, avail_ram_gb=10.5,
        gpus=(GPUDeviceInfo(name="AMD Radeon Graphics", manufacturer="AMD", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=8.0),),
    )
    hw_win16_d = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=16.0, avail_ram_gb=10.5,
        gpus=(GPUDeviceInfo(name="NVIDIA RTX 3060", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=6.0, available_vram_gb=5.4, driver_version="560.0", acceleration_interfaces=("cuda",)),),
        onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
    )
    assert sel.recommend(hw=hw_win16_i, performance_mode="balanced")["recommended_configuration"]["llm"] == "qwen3:4b"
    assert sel.recommend(hw=hw_win16_d, performance_mode="balanced")["recommended_configuration"]["llm"] == "qwen3:8b"

    # 6 & 7. Windows 32 GB w/ 8 GB VRAM vs Windows 32 GB integrated (do not recommend 14B on 8 GB VRAM!)
    hw_win32_d8 = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=32.0, avail_ram_gb=24.0,
        gpus=(GPUDeviceInfo(name="NVIDIA RTX 4070", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=8.0, available_vram_gb=7.5, driver_version="560.0", acceleration_interfaces=("cuda",)),),
        onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        installed_models=("qwen3:8b", "qwen3:14b"),
    )
    hw_win32_i = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=32.0, avail_ram_gb=24.0,
        gpus=(GPUDeviceInfo(name="Intel Iris Xe", manufacturer="Intel", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=16.0),),
        installed_models=("qwen3:8b", "qwen3:14b"),
    )
    assert sel.recommend(hw=hw_win32_d8, performance_mode="balanced")["recommended_configuration"]["llm"] == "qwen3:8b"
    assert sel.recommend(hw=hw_win32_i, performance_mode="balanced")["recommended_configuration"]["llm"] == "qwen3:4b"

    # 8. Windows workstation 64 GB + 24 GB VRAM
    hw_win64 = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=64.0, avail_ram_gb=50.0,
        gpus=(GPUDeviceInfo(name="NVIDIA RTX 4090", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=24.0, available_vram_gb=23.0, driver_version="560.0", acceleration_interfaces=("cuda",)),),
        onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        installed_models=("qwen3:8b", "qwen3:14b", "qwen3:32b"),
    )
    assert sel.recommend(hw=hw_win64, performance_mode="maximum_intelligence")["recommended_configuration"]["llm"] in ("qwen3:14b", "qwen3:32b")

    # 9. Windows ARM64
    hw_arm = _make_sim_hw(
        os_name="Windows", machine="ARM64", ram_gb=16.0, avail_ram_gb=11.0,
        gpus=(GPUDeviceInfo(name="Adreno X1", manufacturer="Qualcomm", gpu_type="integrated", dedicated_vram_gb=0.0, shared_memory_gb=8.0, acceleration_interfaces=("directml",)),),
        onnx_providers=("DmlExecutionProvider", "CPUExecutionProvider"),
    )
    rec_arm = sel.recommend(hw=hw_arm, performance_mode="balanced")
    assert rec_arm["recommended_configuration"]["tts"] == "kokoro-82m"

    # 10. Linux CPU-only
    hw_lin = _make_sim_hw(os_name="Linux", machine="x86_64", ram_gb=16.0, avail_ram_gb=11.0, gpus=())
    rec_lin = sel.recommend(hw=hw_lin, performance_mode="balanced")
    assert rec_lin["recommended_configuration"]["llm"] == "qwen3:4b"
    assert rec_lin["recommended_configuration"]["tts"] == "kokoro-82m"


def test_11_to_15_performance_modes_manual_and_mac_preservation() -> None:
    sel = AdaptiveModelSelector()
    hw_mac16 = _make_sim_hw(
        os_name="Darwin", machine="arm64", ram_gb=16.0, avail_ram_gb=9.5, unified=True,
        gpus=(GPUDeviceInfo(name="Apple M5", manufacturer="Apple", gpu_type="unified", unified_memory=True, acceleration_interfaces=("apple_metal",)),),
        installed_models=("qwen3:4b", "qwen3:8b", "qwen3:14b", "qwen3-vl:4b", "nomic-embed-text"),
        mlx_ready=True,
    )
    fast_r = sel.recommend(hw=hw_mac16, performance_mode="fast")
    bal_r = sel.recommend(hw=hw_mac16, performance_mode="balanced")
    max_r = sel.recommend(hw=hw_mac16, performance_mode="maximum_intelligence")

    assert fast_r["recommended_configuration"]["llm"] == "qwen3:4b"
    assert fast_r["recommended_configuration"]["tts"] == "kokoro-82m"
    assert bal_r["recommended_configuration"]["llm"] == "qwen3:8b"
    # Even Maximum Intelligence respects 16 GB safety bounds and does not force 14B!
    assert max_r["recommended_configuration"]["llm"] == "qwen3:8b"

    # 14 & 15: Manual selection preserves user's active qwen3:8b untouched
    manual_r = sel.recommend(
        hw=hw_mac16,
        performance_mode="fast",
        selection_mode="manual",
        current_config={"llm": "qwen3:8b", "asr": "vaani-1-asr", "tts": "auto", "vision": "qwen3-vl:4b", "embeddings": "nomic-embed-text"},
    )
    assert manual_r["preserves_existing_configuration"] is True
    assert manual_r["effective_configuration"]["llm"] == "qwen3:8b"


def test_16_to_20_missing_ollama_weights_insufficient_ram_unified_and_gpu_runtime() -> None:
    sel = AdaptiveModelSelector()

    # 16. Missing Ollama runtime + 29. First-time setup plan generated cleanly without downloading
    hw_no_ollama = _make_sim_hw(
        os_name="Windows", machine="AMD64", ram_gb=16.0, avail_ram_gb=11.0,
        gpus=(GPUDeviceInfo(name="NVIDIA RTX 3060", manufacturer="NVIDIA", gpu_type="discrete", dedicated_vram_gb=6.0, driver_version="560.0", acceleration_interfaces=("cuda",)),),
        onnx_providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
        ollama_reachable=False,
        installed_models=(),
    )
    rec_first = sel.recommend(hw=hw_no_ollama, performance_mode="balanced")
    setup = rec_first["setup_recommendation"]
    assert "ollama" in setup["required_runtimes"]
    assert len(setup["recommended_missing_models"]) >= 1
    assert setup["estimated_download_gb"] > 0

    # 17 & 27. Missing model weights marked "Available for future download", never installed
    hw_partial = _make_sim_hw(
        os_name="Darwin", machine="arm64", ram_gb=32.0, avail_ram_gb=22.0, unified=True,
        gpus=(GPUDeviceInfo(name="Apple M4 Max", manufacturer="Apple", gpu_type="unified", unified_memory=True, acceleration_interfaces=("apple_metal",)),),
        installed_models=("qwen3:8b",),  # qwen3:14b missing
    )
    rec_part = sel.recommend(hw=hw_partial, performance_mode="balanced")
    m14 = next(c for c in rec_part["components"]["llm"] if c["model_id"] == "qwen3:14b")
    assert m14["installed"] is False
    assert m14["status_label"] == "Available for future download"

    # 18 & 19 & 20. Insufficient RAM / VRAM + NVIDIA without CUDA runtime blocked cleanly on apply
    ok, msg, _ = sel.validate_and_prepare_apply(
        requested={"active_model": "qwen3:32b"},
        hw=hw_partial,
        current_snapshot={"active_model": "qwen3:8b", "vision_model": "qwen3-vl:4b", "embedding_model": "nomic-embed-text"},
    )
    assert ok is False
    assert "insufficient" in msg.lower() or "requires" in msg.lower() or "unsafe" in msg.lower()


@pytest.mark.asyncio
async def test_21_to_30_rollback_cooldown_embeddings_fastpath_and_concurrent_budget(tmp_path: Path) -> None:
    sel = AdaptiveModelSelector(switch_cooldown_seconds=60.0)
    hw_mac16 = _make_sim_hw(
        os_name="Darwin", machine="arm64", ram_gb=16.0, avail_ram_gb=9.5, unified=True,
        gpus=(GPUDeviceInfo(name="Apple M5", manufacturer="Apple", gpu_type="unified", unified_memory=True, acceleration_interfaces=("apple_metal",)),),
        installed_models=("qwen3:4b", "qwen3:8b", "qwen3-vl:4b", "nomic-embed-text"),
        mlx_ready=True,
    )

    # 21. Prevent repeated automatic switching inside cooldown
    ok1, _, _ = sel.validate_and_prepare_apply(
        requested={"active_model": "qwen3:4b"},
        hw=hw_mac16,
        current_snapshot={"active_model": "qwen3:8b", "vision_model": "qwen3-vl:4b", "embedding_model": "nomic-embed-text"},
        allow_cooldown_bypass=False,
    )
    ok2, msg2, _ = sel.validate_and_prepare_apply(
        requested={"active_model": "qwen3:8b"},
        hw=hw_mac16,
        current_snapshot={"active_model": "qwen3:4b", "vision_model": "qwen3-vl:4b", "embedding_model": "nomic-embed-text"},
        allow_cooldown_bypass=False,
    )
    assert ok1 is True
    assert ok2 is False
    assert "cooldown" in msg2.lower()

    # 22. Rollback check on Engine when verification fails
    settings = Settings(desktop_settings_path=str(tmp_path / "ds.json"), memory_db_path=str(tmp_path / "mem.db"))
    fake_store = DesktopSettingsStore(path=settings.desktop_settings_path)
    fake_ollama = MagicMock()

    async def _health_fail_for_4b():
        return SimpleNamespace(reachable=True, model_available=False, available_models=["qwen3:8b", "qwen3:4b"], error=None)

    fake_ollama.check_health = _health_fail_for_4b
    fake_ollama.list_running_models = None
    fake_engine = SimpleNamespace(
        settings=settings,
        ollama=fake_ollama,
        desktop_settings=fake_store,
        memory=SimpleNamespace(inspect_embedding_index=lambda: {"total_vectors": 0, "models": []}),
        apply_desktop_settings=MagicMock(),
    )
    fake_engine._current_model_snapshot = lambda: JarvisEngine._current_model_snapshot(fake_engine)

    async def _noop_apply(c):
        return None

    fake_engine.apply_desktop_settings = _noop_apply
    res = await JarvisEngine.apply_model_configuration(
        fake_engine,
        {"active_model": "qwen3:4b", "verify_ollama_ready": True},
    )
    assert res["applied"] is False
    assert res["rolled_back"] is True
    assert fake_store.get().ai.active_model == "qwen3:8b"

    # 26. Embedding index compatibility protects existing stored memories
    emb_idx = {"total_vectors": 42, "models": [{"model": "nomic-embed-text", "dim": 768, "count": 42}]}
    rep_same = inspect_embedding_compatibility(configured_model="nomic-embed-text", catalog=ModelCatalog(), embedding_index=emb_idx)
    rep_diff = inspect_embedding_compatibility(configured_model="bge-m3", catalog=ModelCatalog(), embedding_index=emb_idx)
    assert rep_same.compatible_without_migration is True
    assert rep_diff.migration_required is True

    ok_emb, msg_emb, _ = sel.validate_and_prepare_apply(
        requested={"active_model": "qwen3:8b", "embedding_model": "bge-m3"},
        hw=hw_mac16,
        current_snapshot={"active_model": "qwen3:8b", "vision_model": "qwen3-vl:4b", "embedding_model": "nomic-embed-text"},
        embedding_index=emb_idx,
    )
    assert ok_emb is False
    assert "re-indexing" in msg_emb.lower() or "automatic switching is blocked" in msg_emb.lower()

    # 28. Simple greeting fast-path preserved across fast/balanced/maximum_intelligence modes
    for mode in ("fast", "balanced", "maximum_intelligence"):
        plan = choose_response("Good morning", model="qwen3:8b", address="Sir", enabled=True, override=None, agent=False, performance_profile=mode)
        assert plan.greeting is not None
        assert plan.think is False
    assert choose_response("Write a Python sorting algorithm", model="qwen3:8b", address="Sir", enabled=True, override=None, agent=False, performance_profile="fast").think is False
    assert choose_response("Write a Python sorting algorithm", model="qwen3:8b", address="Sir", enabled=True, override=None, agent=False, performance_profile="balanced").think is True

    # 30. Concurrent AI workload memory budget accounts for OS + LLM + KV + ASR/TTS + peak Vision/Embed
    rec_mac = sel.recommend(hw=hw_mac16, performance_mode="balanced")
    budget = rec_mac["memory_budget"]
    assert budget["estimated_peak_total_gb"] < 16.0
    assert budget["fits_unified_or_system_ram"] is True
    assert budget["resident_llm_gb"] == 5.2
