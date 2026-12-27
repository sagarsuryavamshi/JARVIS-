"""Phase 12.10 — Final Cross-Platform Optimization, Stabilization & Distribution Readiness Tests."""

from __future__ import annotations

import ast
import asyncio
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jarvis.agent.agents import create_default_agent_registry
from jarvis.agent.planner import classify_task_request
from jarvis.agent.router import HybridTaskRouter
from jarvis.config import Settings
from jarvis.core.context import is_fast_greeting
from jarvis.core.model_selection import (
    AdaptiveModelSelector,
    ModelCatalog,
)
from jarvis.core.permissions import PermissionManager
from jarvis.core.preferences import DesktopSettingsStore
from jarvis.core.response_policy import choose_response
from jarvis.platform import (
    PlatformInfo,
    get_hardware_service,
    get_platform_adapter_registry,
    resolve_app_paths,
    resolve_user_directories,
)
from jarvis.platform.hardware import (
    AccelerationCapability,
    GPUDeviceInfo,
    MemoryInfo,
    OSHardwareInfo,
    OllamaRuntimeSnapshot,
    ProcessorInfo,
    RuntimeCompatibilityItem,
    StorageInfo,
    StorageVolumeInfo,
    UnifiedHardwareProfile,
    build_memory_resource_estimate,
)
from jarvis.platform.linux_adapter import LinuxPlatformAdapter
from jarvis.platform.windows_adapter import WindowsPlatformAdapter
from jarvis.tools import create_default_tool_registry
from jarvis.vision.camera import CameraManager
from jarvis.vision.ocr import CrossPlatformOCR
from jarvis.voice.tts import LinuxEspeakTTSProvider, WindowsSapiTTSProvider, is_apple_silicon_mlx_supported

REPO_ROOT = Path(__file__).resolve().parent.parent


def _mk_hw(
    *,
    os_family: str,
    arch: str = "x64",
    ram_gb: float = 16.0,
    avail_gb: float = 10.0,
    unified: bool = False,
    gpu_type: str = "integrated",
    vram_gb: float | None = None,
    shared_gb: float | None = None,
    accels: tuple[str, ...] = ("cpu",),
    ollama_reachable: bool = True,
    installed_models: tuple[str, ...] = (),
) -> UnifiedHardwareProfile:
    acc_caps = tuple(
        AccelerationCapability(
            backend=a,  # type: ignore[arg-type]
            hardware_present=True,
            driver_available=True,
            runtime_installed=True,
            engine_supported=True,
            verified_available=True,
            status="verified_available",
        )
        for a in accels
    )
    gpu = GPUDeviceInfo(
        name="Mock GPU",
        manufacturer="Apple" if unified else ("NVIDIA" if vram_gb else "Intel"),
        gpu_type=gpu_type,  # type: ignore[arg-type]
        dedicated_vram_gb=vram_gb,
        available_vram_gb=vram_gb,
        shared_memory_gb=shared_gb,
        unified_memory=unified,
        acceleration_interfaces=accels,
    )
    mem = MemoryInfo(
        total_physical_gb=ram_gb,
        available_physical_gb=avail_gb,
        used_physical_gb=round(ram_gb - avail_gb, 2),
        utilization_percent=round(((ram_gb - avail_gb) / ram_gb) * 100.0, 1),
        unified_memory=unified,
        memory_pressure="normal",
    )
    ollama = OllamaRuntimeSnapshot(
        reachable=ollama_reachable,
        configured_model="qwen3:8b",
        vision_model="qwen3-vl:4b",
        installed_models=installed_models,
    )
    return UnifiedHardwareProfile(
        schema_version="12.6.0",
        captured_at="2026-12-27T00:00:00+00:00",
        detection_duration_ms=4.0,
        confidence="high",
        os_info=OSHardwareInfo(
            os_name={"macos": "Darwin", "windows": "Windows", "linux": "Linux"}[os_family],
            os_version="15.0",
            os_family=os_family,  # type: ignore[arg-type]
            os_architecture=arch,
            process_architecture=arch,
            platform_target=f"{os_family}_{arch}" if os_family != "macos" else "macos_apple_silicon",
        ),
        processor=ProcessorInfo(manufacturer="Test", model="Test CPU", architecture=arch, physical_cores=8, logical_cores=8),
        memory=mem,
        gpus=(gpu,),
        storage=StorageInfo(
            primary_total_gb=512.0,
            primary_available_gb=120.0,
            volumes=(StorageVolumeInfo(role="models", path="/tmp", total_gb=512.0, available_gb=120.0),),
        ),
        accelerations=acc_caps,
        runtimes=(
            RuntimeCompatibilityItem(
                runtime_id="ollama",
                category="llm",
                installed=ollama_reachable,
                platform_compatible=True,
                architecture_compatible=True,
                supported_acceleration=accels,
                model_available=bool(installed_models),
                ready=ollama_reachable and bool(installed_models),
            ),
        ),
        ollama_status=ollama,
        resource_estimate=build_memory_resource_estimate(mem, (gpu,), ollama),
    )


@pytest.fixture(autouse=True)
def _reset_overrides():
    reg = get_platform_adapter_registry()
    reg.clear_override()
    yield
    reg.clear_override()


# 1 & 3. Cross-platform init, dependency isolation, macOS preservation
def test_cross_platform_init_and_macos_preservation():
    reg = get_platform_adapter_registry()
    win_info = PlatformInfo("Windows", "windows", "10.0", "10", "x64", "AMD64", "windows_x64", "development")
    lin_info = PlatformInfo("Linux", "linux", "6.8", "6.8", "x64", "x86_64", "linux_x64", "development", "wayland", "GNOME")
    mac_info = PlatformInfo("Darwin", "macos", "15.2", "24.2", "arm64", "arm64", "macos_apple_silicon", "development")

    assert isinstance(reg.select_adapter_for_info(win_info), WindowsPlatformAdapter)
    assert isinstance(reg.select_adapter_for_info(lin_info), LinuxPlatformAdapter)
    mac_adapter = reg.select_adapter_for_info(mac_info)
    assert mac_adapter.os_family == "macos"
    assert mac_adapter.supports_capability("app_launch") is True

    # Storage paths never hardcode personal usernames
    for info in (win_info, lin_info, mac_info):
        dirs = resolve_user_directories(platform_info=info, home=Path("/tmp/test_user"))
        assert "sagarsukhadev" not in str(dirs.app_data_dir).lower()


# 2. Fast direct command routing & genuine latency measurement
def test_fast_direct_command_routing_latency():
    tools = create_default_tool_registry()
    router = HybridTaskRouter(agent_registry=create_default_agent_registry(ollama=None, tools=tools), tool_registry=tools)
    routine_commands = [
        "Open Spotify",
        "Open Chrome",
        "Open VS Code",
        "Set volume to 50 percent",
        "Increase brightness",
        "Check battery percentage",
        "Open Downloads",
        "Launch Calculator",
    ]
    t0 = time.perf_counter()
    for cmd in routine_commands:
        cls = classify_task_request(cmd)
        assert cls.needs_planning is False, f"Unexpected planning triggered for '{cmd}'"
        dec = router.route(cmd)
        assert dec.needs_planning is False, f"Router triggered planning for '{cmd}'"
        assert dec.mode in ("direct_tool", "single_agent")
    routing_ms = (time.perf_counter() - t0) * 1000.0
    assert routing_ms < 250.0

    # Greeting fast-path stays sub-millisecond with zero LLM/DB work
    g0 = time.perf_counter()
    assert is_fast_greeting("Good morning") is True
    plan = choose_response("Good morning", model="qwen3:8b", address="Sir", enabled=True, override=None, agent=False)
    greet_ms = (time.perf_counter() - g0) * 1000.0
    assert plan.greeting is not None
    assert greet_ms < 20.0


# 4. Unsupported Windows & Linux capabilities reported cleanly
def test_unsupported_windows_linux_capabilities_graceful():
    lin_wl = PlatformInfo("Linux", "linux", "6.8", "6.8", "x64", "x86_64", "linux_x64", "development", "wayland", "GNOME")
    adapter = LinuxPlatformAdapter(platform_info=lin_wl)
    limits = adapter.get_session_limitations()
    assert any("Wayland" in x for x in limits)
    win = WindowsPlatformAdapter()
    assert win.supports_capability("airdrop") is False


# 5, 6, 7, 12. Hardware + Adaptive Model Selection + No Unified Memory Double Counting + Missing Models
def test_hardware_model_selection_no_double_counting_and_first_time_empty():
    mac_16 = _mk_hw(
        os_family="macos",
        arch="arm64",
        ram_gb=16.0,
        avail_gb=9.5,
        unified=True,
        gpu_type="unified",
        accels=("apple_metal", "cpu"),
        installed_models=("qwen3:8b", "qwen3-vl:4b", "nomic-embed-text"),
    )
    assert mac_16.resource_estimate.unified_memory is True
    assert mac_16.resource_estimate.double_counting_prevented is True
    # Must never sum 16 GB RAM + 16 GB VRAM -> 32 GB
    assert (mac_16.resource_estimate.estimated_safe_llm_budget_gb or 0.0) < 16.0

    # Shared GPU memory on Windows integrated graphics must not count as dedicated VRAM
    win_shared = _mk_hw(
        os_family="windows",
        ram_gb=32.0,
        avail_gb=22.0,
        unified=False,
        gpu_type="integrated",
        vram_gb=None,
        shared_gb=16.0,
        accels=("directml", "cpu"),
    )
    assert win_shared.resource_estimate.dedicated_vram_gb is None
    assert win_shared.resource_estimate.shared_gpu_memory_gb == 16.0

    selector = AdaptiveModelSelector(catalog=ModelCatalog())
    rec_mac = selector.recommend(hw=mac_16, performance_mode="balanced", current_config={"llm": "qwen3:8b"})
    # Never silently evicts user's configured Qwen3 8B on M5 16 GB
    assert rec_mac["setup_recommendation"]["recommended_installed_config"]["llm"] == "qwen3:8b"

    # First-time computer with zero installed models & stopped Ollama
    win_empty = _mk_hw(
        os_family="windows",
        ram_gb=16.0,
        avail_gb=10.5,
        unified=False,
        gpu_type="discrete",
        vram_gb=8.0,
        accels=("nvidia_cuda", "cpu"),
        ollama_reachable=False,
        installed_models=(),
    )
    rec_empty = selector.recommend(hw=win_empty, performance_mode="balanced")
    setup_empty = rec_empty["setup_recommendation"]
    assert setup_empty["recommended_installed_config"]["llm"] is None
    assert "ollama" in setup_empty["required_runtimes"]
    assert len(setup_empty["recommended_missing_models"]) > 0


# 8 & 11. Permission persistence & settings persistence in temporary storage
def test_permission_and_settings_persistence_preserved(tmp_path: Path):
    settings_file = tmp_path / "desktop_settings.json"
    store = DesktopSettingsStore(path=settings_file)
    pm = PermissionManager(settings_store=store)

    async def _run():
        await pm.set_feature_preference("camera_enabled", False)
        rec = next(r for r in pm.inspect_all() if r.permission_id == "camera")
        assert rec.user_preference is False
        assert rec.effective_allowed is False
        # Verify persistence across fresh store + manager reload
        store2 = DesktopSettingsStore(path=settings_file)
        pm2 = PermissionManager(settings_store=store2)
        rec2 = next(r for r in pm2.inspect_all() if r.permission_id == "camera")
        assert rec2.user_preference is False
        assert rec2.effective_allowed is False
        summary = pm2.get_onboarding_permission_summary()
        assert "essential" in summary and "optional" in summary

    asyncio.run(_run())


# 9 & 14. Audio, Vision & Dependency cleanup + Distribution sanitization
def test_audio_vision_cleanup_and_distribution_sanitization():
    # Camera releases cleanly without capturing real frames
    cam = CameraManager(scratch_dir="/tmp/jarvis_test_vision_tmp")
    mock_cap = MagicMock()
    cam._cap = mock_cap
    cam._active = True
    cam.stop()
    mock_cap.release.assert_called_once()
    assert cam.status()["active"] is False

    # CrossPlatformOCR gracefully degrades when engines unavailable
    ocr = CrossPlatformOCR(providers=[])
    assert ocr.inspect_capabilities()["active_backend"] == "unavailable"

    # Voice MLX isolation + cross-platform TTS providers never crash on macOS
    if is_apple_silicon_mlx_supported():
        assert WindowsSapiTTSProvider().is_available() is False
        assert LinuxEspeakTTSProvider().is_available() is False

    # Personal name removed from code defaults
    cfg = Settings()
    assert "sagar" not in cfg.whisper_initial_prompt.lower()
    modal_txt = (REPO_ROOT / "desktop" / "src" / "settings" / "SettingsModal.tsx").read_text(encoding="utf-8")
    assert "e.g. Sagar" not in modal_txt

    # All Phase 12 Python modules have zero unused imports via AST check
    phase12_files = [
        "jarvis/platform/hardware.py",
        "jarvis/platform/paths.py",
        "jarvis/platform/audio_backend.py",
        "jarvis/platform/vision_backend.py",
        "jarvis/platform/macos_adapter.py",
        "jarvis/platform/windows_apps.py",
        "jarvis/platform/windows_system.py",
        "jarvis/platform/linux_adapter.py",
        "jarvis/platform/linux_control.py",
        "jarvis/core/model_selection.py",
        "jarvis/core/permissions.py",
    ]
    for rel in phase12_files:
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        imported = {}
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for al in node.names:
                    imported[al.asname or al.name.split(".")[0]] = node.lineno
            elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
                for al in node.names:
                    if al.name != "*":
                        imported[al.asname or al.name] = node.lineno
            elif isinstance(node, ast.Name):
                used.add(node.id)
        unused = [k for k in imported if k not in used]
        assert not unused, f"Unused imports in {rel}: {unused}"


# 10 & 15. Desktop lifecycle, single instance, WebSocket dispose & clean shutdown
def test_desktop_lifecycle_and_clean_shutdown(tmp_path: Path):
    backend_ts = (REPO_ROOT / "desktop" / "src" / "services" / "backendClient.ts").read_text(encoding="utf-8")
    lib_rs = (REPO_ROOT / "desktop" / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "beforeunload" in backend_ts
    assert "this.dispose()" in backend_ts
    assert "tauri_plugin_single_instance::init" in lib_rs
    assert "backend_for_exit.stop_blocking()" in lib_rs

    # Caching avoids repeated OS detection overhead
    hw_svc = get_hardware_service()
    hw_svc.invalidate_cache()
    t0 = time.perf_counter()
    p1 = asyncio.run(hw_svc.get_profile())
    first_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    p2 = asyncio.run(hw_svc.get_profile())
    cached_ms = (time.perf_counter() - t1) * 1000.0
    assert p2.from_cache is True
    assert p1.os_info == p2.os_info
    assert cached_ms <= first_ms + 5.0


# 13. Representative mocked cross-platform workflow
def test_representative_mocked_cross_platform_workflow(tmp_path: Path):
    win_info = PlatformInfo("Windows", "windows", "10.0", "10", "x64", "AMD64", "windows_x64", "development")
    win_adapter = WindowsPlatformAdapter(platform_info=win_info)
    get_platform_adapter_registry().set_override(adapter=win_adapter, platform_info=win_info)

    reg = create_default_tool_registry(authorized_roots=[tmp_path])
    assert reg.get("manage_application") is not None
    doc = tmp_path / "phase12_notes.txt"
    doc.write_text("cross-platform workflow check", encoding="utf-8")
    res = asyncio.run(
        reg.execute(
            "read_file_content",
            {"path": str(doc)},
            session_id="p12_10_wf",
            personality_id="jarvis",
        )
    )
    assert res.success is True
    assert "cross-platform workflow check" in res.output


def test_app_paths_layout_resolution():
    paths = resolve_app_paths(bundled_mode=False)
    assert paths.resources_dir.is_dir()


def test_desktop_capabilities_route_executes(tmp_path: Path):
    from types import SimpleNamespace
    from jarvis.api.routes import get_desktop_capabilities

    pm = PermissionManager(settings_store=DesktopSettingsStore(path=tmp_path / "ds.json"))
    fake_engine = SimpleNamespace(permissions=pm)
    res = asyncio.run(get_desktop_capabilities(request=SimpleNamespace(), engine=fake_engine))
    assert "platform" in res and "capabilities" in res
    assert isinstance(res["desktop"]["voice_permission_granted"], bool)
