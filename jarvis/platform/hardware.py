"""Centralized Cross-Platform Hardware Intelligence Service (Phase 12.6)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import platform as _platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import psutil

from jarvis.platform.detection import OSFamily, PlatformInfo, detect_platform_info

logger = logging.getLogger("jarvis.platform.hardware")

HARDWARE_PROFILE_SCHEMA_VERSION = "12.6.0"

_PRIVACY_STRIP_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(?:serial(?:\s+number)?|uuid|guid|mac(?:\s+address)?|product\s+key)\b\s*[:=]\s*\S+"), "[REDACTED]"),
    (re.compile(r"/Users/[^/\s]+"), "/Users/[user]"),
    (re.compile(r"C:\\Users\\[^\\\s]+", re.IGNORECASE), r"C:\\Users\\[user]"),
    (re.compile(r"/home/[^/\s]+"), "/home/[user]"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_text(raw: Optional[str]) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    for pat, repl in _PRIVACY_STRIP_PATTERNS:
        txt = pat.sub(repl, txt)
    return " ".join(txt.split())


def _module_exists(dotted_name: str) -> bool:
    try:
        return importlib.util.find_spec(dotted_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Backwards-compatible legacy summary dataclass (Phase 12.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HardwareProfile:
    """Detected host hardware capabilities (legacy summary preserved for compatibility)."""

    os_name: str
    os_version: str
    architecture: str
    cpu_cores: int
    total_ram_gb: float
    available_disk_gb: float
    recommended_llm: str
    recommended_num_ctx: int
    recommended_whisper: str
    os_family: str = "unknown"
    platform_target: str = "unknown"


# ---------------------------------------------------------------------------
# Phase 12.6 Typed Versioned Hardware Profile
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OSHardwareInfo:
    os_name: str
    os_version: str
    os_family: OSFamily
    os_architecture: str
    process_architecture: str
    platform_target: str
    native_execution: Optional[bool] = True
    translated_execution: Optional[bool] = False
    translation_layer: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProcessorInfo:
    manufacturer: str = "Unknown"
    model: str = "Unknown"
    architecture: str = "unknown"
    physical_cores: Optional[int] = None
    logical_cores: Optional[int] = None
    instruction_sets: Tuple[str, ...] = ()
    detection_source: str = "platform"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["instruction_sets"] = list(self.instruction_sets)
        return d


@dataclass(frozen=True)
class MemoryInfo:
    total_physical_gb: Optional[float] = None
    available_physical_gb: Optional[float] = None
    used_physical_gb: Optional[float] = None
    utilization_percent: Optional[float] = None
    unified_memory: bool = False
    memory_pressure: Literal["normal", "warning", "critical", "unknown"] = "unknown"
    swap_total_gb: Optional[float] = None
    detection_source: str = "psutil"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GPUDeviceInfo:
    name: str
    manufacturer: str = "Unknown"
    gpu_type: Literal["integrated", "discrete", "unified", "virtual", "unknown"] = "unknown"
    dedicated_vram_gb: Optional[float] = None
    available_vram_gb: Optional[float] = None
    shared_memory_gb: Optional[float] = None
    unified_memory: bool = False
    recommended_working_set_gb: Optional[float] = None
    driver_version: Optional[str] = None
    acceleration_interfaces: Tuple[str, ...] = ()
    detection_source: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["acceleration_interfaces"] = list(self.acceleration_interfaces)
        return d


@dataclass(frozen=True)
class StorageVolumeInfo:
    role: str
    path: str
    total_gb: Optional[float] = None
    available_gb: Optional[float] = None
    used_percent: Optional[float] = None
    volume_key: str = ""
    separate_from_app_volume: bool = False
    exists: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StorageInfo:
    primary_total_gb: Optional[float] = None
    primary_available_gb: Optional[float] = None
    volumes: Tuple[StorageVolumeInfo, ...] = ()
    separate_model_volume: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_total_gb": self.primary_total_gb,
            "primary_available_gb": self.primary_available_gb,
            "separate_model_volume": self.separate_model_volume,
            "volumes": [v.to_dict() for v in self.volumes],
        }


@dataclass(frozen=True)
class AccelerationCapability:
    backend: Literal["cpu", "apple_metal", "nvidia_cuda", "amd_rocm", "vulkan", "directml", "onnx_cpu"]
    hardware_present: bool
    driver_available: Optional[bool]
    runtime_installed: bool
    engine_supported: bool
    verified_available: bool
    inference_verified: bool = False
    status: Literal[
        "verified_available",
        "hardware_only",
        "driver_missing",
        "runtime_missing",
        "unsupported",
        "unknown",
    ] = "unknown"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeCompatibilityItem:
    runtime_id: str
    category: Literal["llm", "asr", "tts", "vision", "embeddings"]
    installed: bool
    platform_compatible: bool
    architecture_compatible: bool
    supported_acceleration: Tuple[str, ...] = ()
    execution_providers: Tuple[str, ...] = ()
    model_available: Optional[bool] = None
    currently_running: Optional[bool] = None
    ready: bool = False
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["supported_acceleration"] = list(self.supported_acceleration)
        d["execution_providers"] = list(self.execution_providers)
        return d


@dataclass(frozen=True)
class OllamaRuntimeSnapshot:
    reachable: bool = False
    configured_model: str = ""
    vision_model: str = ""
    installed_models: Tuple[str, ...] = ()
    running_models: Tuple[Dict[str, Any], ...] = ()
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reachable": self.reachable,
            "configured_model": self.configured_model,
            "vision_model": self.vision_model,
            "installed_models": list(self.installed_models),
            "running_models": list(self.running_models),
            "error": self.error,
        }


@dataclass(frozen=True)
class MemoryResourceEstimate:
    total_physical_ram_gb: Optional[float]
    available_system_ram_gb: Optional[float]
    dedicated_vram_gb: Optional[float]
    available_vram_gb: Optional[float]
    shared_gpu_memory_gb: Optional[float]
    unified_memory: bool
    os_reserve_gb: float
    desktop_rendering_reserve_gb: float
    voice_vision_reserve_gb: float
    kv_cache_headroom_gb: float
    active_ollama_vram_gb: float
    estimated_safe_llm_budget_gb: Optional[float]
    double_counting_prevented: bool = True
    notes: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["notes"] = list(self.notes)
        return d


@dataclass(frozen=True)
class UnifiedHardwareProfile:
    schema_version: str
    captured_at: str
    detection_duration_ms: float
    confidence: Literal["high", "medium", "low"]
    os_info: OSHardwareInfo
    processor: ProcessorInfo
    memory: MemoryInfo
    gpus: Tuple[GPUDeviceInfo, ...]
    storage: StorageInfo
    accelerations: Tuple[AccelerationCapability, ...]
    runtimes: Tuple[RuntimeCompatibilityItem, ...]
    ollama_status: OllamaRuntimeSnapshot
    resource_estimate: MemoryResourceEstimate
    missing_fields: Tuple[str, ...] = ()
    limitations: Tuple[str, ...] = ()
    detection_sources: Tuple[str, ...] = ()
    from_cache: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "captured_at": self.captured_at,
            "detection_duration_ms": self.detection_duration_ms,
            "confidence": self.confidence,
            "from_cache": self.from_cache,
            "os_info": self.os_info.to_dict(),
            "processor": self.processor.to_dict(),
            "memory": self.memory.to_dict(),
            "gpus": [g.to_dict() for g in self.gpus],
            "storage": self.storage.to_dict(),
            "accelerations": [a.to_dict() for a in self.accelerations],
            "runtimes": [r.to_dict() for r in self.runtimes],
            "ollama_status": self.ollama_status.to_dict(),
            "resource_estimate": self.resource_estimate.to_dict(),
            "missing_fields": list(self.missing_fields),
            "limitations": list(self.limitations),
            "detection_sources": list(self.detection_sources),
        }


# ---------------------------------------------------------------------------
# Helpers & Low-Level Read-Only OS Probes
# ---------------------------------------------------------------------------


def _run_readonly_cmd(cmd: Sequence[str], timeout_s: float = 1.5) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except Exception as exc:
        return 1, "", str(exc)


def _sysctl_str(key: str) -> str:
    if sys.platform != "darwin":
        return ""
    rc, out, _ = _run_readonly_cmd(["sysctl", "-n", key], timeout_s=0.6)
    return out.strip() if rc == 0 else ""


def _infer_cpu_manufacturer(model_str: str, arch: str) -> str:
    low = (model_str or "").lower()
    if "apple" in low or arch == "arm64" and sys.platform == "darwin":
        return "Apple"
    if "intel" in low:
        return "Intel"
    if "amd" in low or "ryzen" in low or "epyc" in low or "athlon" in low:
        return "AMD"
    if "qualcomm" in low or "snapdragon" in low:
        return "Qualcomm"
    return "Unknown"


def _infer_gpu_manufacturer(name: str, vendor_hex: Optional[str] = None) -> str:
    low = (name or "").lower()
    v = (vendor_hex or "").lower()
    if "apple" in low:
        return "Apple"
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low or "quadro" in low or v == "0x10de":
        return "NVIDIA"
    if "amd" in low or "radeon" in low or "ryzen" in low or v == "0x1002":
        return "AMD"
    if "intel" in low or "iris" in low or "uhd" in low or "arc" in low or v == "0x8086":
        return "Intel"
    if "qualcomm" in low or "adreno" in low:
        return "Qualcomm"
    if "microsoft" in low or "basic display" in low:
        return "Microsoft"
    return "Unknown"


def _classify_gpu_type(name: str, manufacturer: str, unified: bool, dedicated_vram_gb: Optional[float]) -> Literal["integrated", "discrete", "unified", "virtual", "unknown"]:
    if unified:
        return "unified"
    low = (name or "").lower()
    if any(k in low for k in ("basic display", "virtual", "llvmpipe", "vmware", "virtualbox", "qxl")):
        return "virtual"
    if manufacturer == "NVIDIA":
        return "discrete"
    if any(k in low for k in ("iris", "uhd graphics", "hd graphics", "radeon(tm) graphics", "vega", "adreno", "integrated")):
        return "integrated"
    if dedicated_vram_gb is not None and dedicated_vram_gb >= 1.5 and manufacturer in ("AMD", "Intel", "NVIDIA"):
        return "discrete"
    return "integrated" if manufacturer in ("Intel", "Qualcomm") else "unknown"


def _detect_os_hardware(pinfo: PlatformInfo) -> OSHardwareInfo:
    native_exec: Optional[bool] = True
    translated: Optional[bool] = False
    layer: Optional[str] = None

    if pinfo.os_family == "macos" and sys.platform == "darwin":
        rosetta = _sysctl_str("sysctl.proc_translated")
        if rosetta == "1":
            translated = True
            native_exec = False
            layer = "Rosetta 2"
    elif pinfo.os_family == "windows" and sys.platform == "win32":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            if hasattr(kernel32, "IsWow64Process2"):
                proc_m = ctypes.c_ushort(0)
                native_m = ctypes.c_ushort(0)
                h = kernel32.GetCurrentProcess()
                if kernel32.IsWow64Process2(h, ctypes.byref(proc_m), ctypes.byref(native_m)):
                    # IMAGE_FILE_MACHINE_UNKNOWN (0) for proc_m means not running under WOW64
                    if proc_m.value != 0:
                        translated = True
                        native_exec = False
                        layer = "Windows WOW64/x64 emulation"
        except Exception:
            pass

    return OSHardwareInfo(
        os_name=pinfo.os_name,
        os_version=pinfo.os_release or pinfo.os_version,
        os_family=pinfo.os_family,
        os_architecture=pinfo.architecture,
        process_architecture=pinfo.raw_architecture,
        platform_target=pinfo.platform_target,
        native_execution=native_exec,
        translated_execution=translated,
        translation_layer=layer,
    )


def _probe_cpu_macos(pinfo: PlatformInfo) -> ProcessorInfo:
    model = _sysctl_str("machdep.cpu.brand_string") or _platform.processor() or pinfo.raw_architecture
    phys = psutil.cpu_count(logical=False)
    log = psutil.cpu_count(logical=True)
    if phys is None:
        raw_p = _sysctl_str("hw.physicalcpu")
        if raw_p.isdigit():
            phys = int(raw_p)
    if log is None:
        raw_l = _sysctl_str("hw.logicalcpu")
        if raw_l.isdigit():
            log = int(raw_l)

    isas: List[str] = []
    if pinfo.architecture == "arm64":
        isas.extend(["arm64", "NEON"])
        if _sysctl_str("hw.optional.arm.FEAT_FP16") == "1":
            isas.append("FP16")
        if _sysctl_str("hw.optional.arm.FEAT_DotProd") == "1":
            isas.append("DotProd")
    else:
        feats = (_sysctl_str("machdep.cpu.features") + " " + _sysctl_str("machdep.cpu.leaf7_features")).upper()
        for isa in ("AVX2", "AVX", "FMA", "SSE4.2"):
            if isa in feats:
                isas.append(isa)

    return ProcessorInfo(
        manufacturer=_infer_cpu_manufacturer(model, pinfo.architecture),
        model=_sanitize_text(model) or "Unknown Apple Mac CPU",
        architecture=pinfo.architecture,
        physical_cores=phys,
        logical_cores=log,
        instruction_sets=tuple(isas),
        detection_source="macos_sysctl",
    )


def _probe_cpu_windows(pinfo: PlatformInfo) -> ProcessorInfo:
    model = ""
    mfg = "Unknown"
    phys = psutil.cpu_count(logical=False)
    log = psutil.cpu_count(logical=True)
    if sys.platform == "win32":
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                val, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                model = str(val or "").strip()
                try:
                    v_id, _ = winreg.QueryValueEx(k, "VendorIdentifier")
                    mfg = _infer_cpu_manufacturer(f"{v_id} {model}", pinfo.architecture)
                except OSError:
                    pass
        except Exception:
            pass
    if not model:
        model = _platform.processor() or f"Windows {pinfo.architecture} CPU"
    if mfg == "Unknown":
        mfg = _infer_cpu_manufacturer(model, pinfo.architecture)

    isas: Tuple[str, ...] = ("arm64", "NEON") if pinfo.architecture == "arm64" else ("x64",)
    return ProcessorInfo(
        manufacturer=mfg,
        model=_sanitize_text(model),
        architecture=pinfo.architecture,
        physical_cores=phys,
        logical_cores=log,
        instruction_sets=isas,
        detection_source="windows_registry" if sys.platform == "win32" else "platform",
    )


def _probe_cpu_linux(pinfo: PlatformInfo) -> ProcessorInfo:
    model = ""
    flags_set: List[str] = []
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" not in line:
                    continue
                k, v = [p.strip() for p in line.split(":", 1)]
                if not model and k in ("model name", "Model", "Hardware", "Processor"):
                    model = v
                if k in ("flags", "Features") and not flags_set:
                    raw_f = set(v.lower().split())
                    for tag in ("avx512f", "avx2", "avx", "fma", "neon", "asimd", "sve"):
                        if tag in raw_f:
                            flags_set.append(tag.upper())
        except Exception:
            pass
    if not model:
        model = _platform.processor() or f"Linux {pinfo.architecture} CPU"
    return ProcessorInfo(
        manufacturer=_infer_cpu_manufacturer(model, pinfo.architecture),
        model=_sanitize_text(model),
        architecture=pinfo.architecture,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(logical=True),
        instruction_sets=tuple(flags_set) if flags_set else ((pinfo.architecture,) if pinfo.architecture != "unknown" else ()),
        detection_source="linux_proc_cpuinfo" if cpuinfo_path.is_file() else "platform",
    )


def _probe_memory(pinfo: PlatformInfo) -> MemoryInfo:
    mem = psutil.virtual_memory()
    total_gb = round(mem.total / (1024 ** 3), 2)
    avail_gb = round(mem.available / (1024 ** 3), 2)
    used_gb = round(max(0, mem.total - mem.available) / (1024 ** 3), 2)
    pct = round(float(mem.percent), 1)
    swap_gb: Optional[float] = None
    try:
        sw = psutil.swap_memory()
        swap_gb = round(sw.total / (1024 ** 3), 2)
    except Exception:
        pass

    unified = (pinfo.os_family == "macos" and pinfo.architecture == "arm64")
    if pct >= 90.0:
        pressure: Literal["normal", "warning", "critical", "unknown"] = "critical"
    elif pct >= 78.0:
        pressure = "warning"
    else:
        pressure = "normal"

    return MemoryInfo(
        total_physical_gb=total_gb,
        available_physical_gb=avail_gb,
        used_physical_gb=used_gb,
        utilization_percent=pct,
        unified_memory=unified,
        memory_pressure=pressure,
        swap_total_gb=swap_gb,
        detection_source="psutil",
    )


def _query_nvidia_smi() -> List[GPUDeviceInfo]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    rc, out, _ = _run_readonly_cmd(
        [smi, "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
        timeout_s=1.5,
    )
    if rc != 0 or not out.strip():
        return []
    gpus: List[GPUDeviceInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if not parts:
            continue
        name = _sanitize_text(parts[0])
        driver = parts[1] if len(parts) > 1 and parts[1] else None
        tot_gb: Optional[float] = None
        free_gb: Optional[float] = None
        try:
            if len(parts) > 2 and parts[2] and parts[2].lower() not in ("[n/a]", "unknown"):
                tot_gb = round(float(parts[2]) / 1024.0, 2)
        except ValueError:
            pass
        try:
            if len(parts) > 3 and parts[3] and parts[3].lower() not in ("[n/a]", "unknown"):
                free_gb = round(float(parts[3]) / 1024.0, 2)
        except ValueError:
            pass
        gpus.append(
            GPUDeviceInfo(
                name=name or "NVIDIA GPU",
                manufacturer="NVIDIA",
                gpu_type="discrete",
                dedicated_vram_gb=tot_gb,
                available_vram_gb=free_gb,
                shared_memory_gb=None,
                unified_memory=False,
                driver_version=driver,
                acceleration_interfaces=("cuda", "vulkan", "directml") if sys.platform == "win32" else ("cuda", "vulkan"),
                detection_source="nvidia_smi",
            )
        )
    return gpus


def _probe_gpus_macos(pinfo: PlatformInfo, total_ram_gb: Optional[float]) -> List[GPUDeviceInfo]:
    gpus: List[GPUDeviceInfo] = []
    unified_flag = (pinfo.os_family == "macos" and pinfo.architecture == "arm64")
    metal_name: Optional[str] = None
    rec_work_gb: Optional[float] = None
    metal_ok = False

    if sys.platform == "darwin" and _module_exists("Metal"):
        try:
            import Metal  # type: ignore

            dev = Metal.MTLCreateSystemDefaultDevice()
            if dev is not None:
                metal_ok = True
                metal_name = str(dev.name())
                if hasattr(dev, "hasUnifiedMemory"):
                    unified_flag = bool(dev.hasUnifiedMemory())
                if hasattr(dev, "recommendedMaxWorkingSetSize"):
                    raw_ws = int(dev.recommendedMaxWorkingSetSize() or 0)
                    if raw_ws > 0:
                        rec_work_gb = round(raw_ws / (1024 ** 3), 2)
        except Exception:
            pass

    rc, sp_out, _ = _run_readonly_cmd(["system_profiler", "SPDisplaysDataType", "-json"], timeout_s=2.0)
    if rc == 0 and sp_out.strip():
        try:
            data = json.loads(sp_out)
            for item in data.get("SPDisplaysDataType", []) or []:
                gname = _sanitize_text(item.get("sppci_model") or metal_name or "Apple GPU")
                mfg = _infer_gpu_manufacturer(gname, item.get("spdisplays_vendor-id"))
                is_uni = unified_flag or (mfg == "Apple" and pinfo.architecture == "arm64")
                vram_dedicated: Optional[float] = None
                if not is_uni:
                    v_raw = str(item.get("spdisplays_vram") or "")
                    m_v = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB)", v_raw, re.IGNORECASE)
                    if m_v:
                        val = float(m_v.group(1))
                        vram_dedicated = round(val if m_v.group(2).upper() == "GB" else val / 1024.0, 2)
                has_metal = metal_ok or ("metal" in str(item.get("spdisplays_metal") or "").lower()) or mfg == "Apple"
                gpus.append(
                    GPUDeviceInfo(
                        name=metal_name or gname,
                        manufacturer=mfg,
                        gpu_type=_classify_gpu_type(gname, mfg, is_uni, vram_dedicated),
                        dedicated_vram_gb=None if is_uni else vram_dedicated,
                        available_vram_gb=None,
                        shared_memory_gb=None,
                        unified_memory=is_uni,
                        recommended_working_set_gb=rec_work_gb if is_uni else None,
                        acceleration_interfaces=("apple_metal",) if has_metal else (),
                        detection_source="metal+system_profiler" if metal_ok else "system_profiler",
                    )
                )
        except Exception:
            pass

    if not gpus and metal_ok and metal_name:
        gpus.append(
            GPUDeviceInfo(
                name=_sanitize_text(metal_name),
                manufacturer=_infer_gpu_manufacturer(metal_name),
                gpu_type="unified" if unified_flag else "unknown",
                dedicated_vram_gb=None,
                unified_memory=unified_flag,
                recommended_working_set_gb=rec_work_gb,
                acceleration_interfaces=("apple_metal",),
                detection_source="metal_api",
            )
        )
    elif not gpus and pinfo.architecture == "arm64":
        gpus.append(
            GPUDeviceInfo(
                name="Apple Silicon Integrated GPU",
                manufacturer="Apple",
                gpu_type="unified",
                dedicated_vram_gb=None,
                unified_memory=True,
                recommended_working_set_gb=round(total_ram_gb * 0.66, 2) if total_ram_gb else None,
                acceleration_interfaces=("apple_metal",),
                detection_source="macos_fallback",
            )
        )
    return gpus


def _read_windows_registry_64bit_vram() -> Dict[str, Tuple[float, Optional[str]]]:
    """Read 64-bit `HardwareInformation.qwMemorySize` from Windows Video class registry without overflow."""
    results: Dict[str, Tuple[float, Optional[str]]] = {}
    if sys.platform != "win32":
        return results
    try:
        import winreg  # type: ignore

        cls_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, cls_path) as root_k:
            idx = 0
            while idx < 16:
                try:
                    sub = winreg.EnumKey(root_k, idx)
                    idx += 1
                except OSError:
                    break
                if not sub.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root_k, sub) as sub_k:
                        desc, _ = winreg.QueryValueEx(sub_k, "DriverDesc")
                        qw_mem = None
                        try:
                            qw_val, _ = winreg.QueryValueEx(sub_k, "HardwareInformation.qwMemorySize")
                            if isinstance(qw_val, int) and qw_val > 0:
                                qw_mem = round(qw_val / (1024 ** 3), 2)
                            elif isinstance(qw_val, bytes) and len(qw_val) >= 8:
                                qw_int = int.from_bytes(qw_val[:8], "little", signed=False)
                                if qw_int > 0:
                                    qw_mem = round(qw_int / (1024 ** 3), 2)
                        except OSError:
                            pass
                        drv_ver = None
                        try:
                            dv, _ = winreg.QueryValueEx(sub_k, "DriverVersion")
                            drv_ver = str(dv or "").strip() or None
                        except OSError:
                            pass
                        if desc and qw_mem is not None:
                            results[str(desc).strip().lower()] = (qw_mem, drv_ver)
                except OSError:
                    continue
    except Exception:
        pass
    return results


def _probe_gpus_windows(total_ram_gb: Optional[float]) -> List[GPUDeviceInfo]:
    nv_gpus = _query_nvidia_smi()
    if sys.platform != "win32":
        return nv_gpus

    reg_vram = _read_windows_registry_64bit_vram()
    gpus: List[GPUDeviceInfo] = []
    ps = shutil.which("powershell.exe") or shutil.which("powershell")
    cim_items: List[Dict[str, Any]] = []
    if ps:
        rc, out, _ = _run_readonly_cmd(
            [
                ps,
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,DriverVersion | ConvertTo-Json -Compress",
            ],
            timeout_s=2.0,
        )
        if rc == 0 and out.strip():
            try:
                parsed = json.loads(out)
                cim_items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            except Exception:
                cim_items = []

    nv_map = {g.name.lower(): g for g in nv_gpus}
    seen_names: set[str] = set()
    for item in cim_items:
        raw_name = _sanitize_text(item.get("Name"))
        if not raw_name:
            continue
        low = raw_name.lower()
        seen_names.add(low)
        # Prefer exact 64-bit nvidia-smi data if matching NVIDIA adapter
        matched_nv = next((g for n_k, g in nv_map.items() if n_k in low or low in n_k), None)
        if matched_nv is not None:
            gpus.append(matched_nv)
            continue

        mfg = _infer_gpu_manufacturer(f"{item.get('AdapterCompatibility') or ''} {raw_name}")
        vram_64, reg_drv = reg_vram.get(low, (None, None))
        driver = _sanitize_text(item.get("DriverVersion")) or reg_drv or None
        gtype = _classify_gpu_type(raw_name, mfg, False, vram_64)

        # Shared system memory estimate for Windows integrated graphics (WDDM exposes up to ~50% RAM; never added to RAM!)
        shared_gb = round(total_ram_gb * 0.5, 2) if (gtype == "integrated" and total_ram_gb) else None
        # Do not rely on 32-bit AdapterRAM; use 64-bit registry VRAM when discrete
        dedicated = vram_64 if gtype == "discrete" else (0.0 if gtype == "integrated" else vram_64)
        ifaces: Tuple[str, ...] = ("directml", "vulkan") if gtype != "virtual" else ()
        gpus.append(
            GPUDeviceInfo(
                name=raw_name,
                manufacturer=mfg,
                gpu_type=gtype,
                dedicated_vram_gb=dedicated,
                available_vram_gb=None,
                shared_memory_gb=shared_gb,
                unified_memory=False,
                driver_version=driver,
                acceleration_interfaces=ifaces,
                detection_source="winreg_64bit+cim" if vram_64 is not None else "windows_cim",
            )
        )

    for g in nv_gpus:
        if g.name.lower() not in seen_names:
            gpus.append(g)
    return gpus


def _probe_gpus_linux() -> List[GPUDeviceInfo]:
    nv_gpus = _query_nvidia_smi()
    gpus: List[GPUDeviceInfo] = list(nv_gpus)
    nv_names = {g.name.lower() for g in nv_gpus}

    drm = Path("/sys/class/drm")
    if drm.is_dir():
        for card in sorted(drm.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev_dir = card / "device"
            if not dev_dir.is_dir():
                continue
            vendor = ""
            v_file = dev_dir / "vendor"
            if v_file.is_file():
                vendor = v_file.read_text(encoding="utf-8", errors="ignore").strip()
            mfg = _infer_gpu_manufacturer("", vendor)
            if mfg == "NVIDIA" and nv_gpus:
                continue
            vram_gb: Optional[float] = None
            vram_used_gb: Optional[float] = None
            tot_f = dev_dir / "mem_info_vram_total"
            used_f = dev_dir / "mem_info_vram_used"
            if tot_f.is_file():
                try:
                    vram_gb = round(int(tot_f.read_text().strip()) / (1024 ** 3), 2)
                except Exception:
                    pass
            if used_f.is_file():
                try:
                    vram_used_gb = round(int(used_f.read_text().strip()) / (1024 ** 3), 2)
                except Exception:
                    pass
            avail_gb = round(max(0.0, vram_gb - vram_used_gb), 2) if (vram_gb is not None and vram_used_gb is not None) else None
            gname = f"{mfg} Graphics ({card.name})" if mfg != "Unknown" else f"Linux DRM Adapter ({card.name})"
            if gname.lower() in nv_names:
                continue
            ifaces: List[str] = ["vulkan"]
            if mfg == "AMD" and Path("/dev/kfd").exists():
                ifaces.insert(0, "rocm")
            gpus.append(
                GPUDeviceInfo(
                    name=gname,
                    manufacturer=mfg,
                    gpu_type=_classify_gpu_type(gname, mfg, False, vram_gb),
                    dedicated_vram_gb=vram_gb,
                    available_vram_gb=avail_gb,
                    shared_memory_gb=None,
                    unified_memory=False,
                    acceleration_interfaces=tuple(ifaces),
                    detection_source="linux_sysfs_drm",
                )
            )
    return gpus


def _volume_key_for_path(p: Path) -> str:
    s = str(p.resolve()) if p.exists() else str(p)
    if sys.platform == "win32":
        return os.path.splitdrive(s)[0].upper() or s[:2].upper()
    try:
        target = p if p.exists() else p.parent
        while target and not target.exists() and target != target.parent:
            target = target.parent
        return str(os.stat(target).st_dev)
    except Exception:
        return "/"


def detect_storage_intelligence(
    *,
    app_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
    speech_models_dir: Optional[Path] = None,
    vision_models_dir: Optional[Path] = None,
    data_dir: Optional[Path] = None,
    temp_dir: Optional[Path] = None,
    disk_usage_fn: Any = None,
) -> StorageInfo:
    """Measure available space at app, model, data, and temporary locations without scanning personal dirs."""
    du = disk_usage_fn or psutil.disk_usage
    cwd = Path.cwd()
    app_p = (app_dir or cwd)
    mod_p = (models_dir or (cwd / "models"))
    sp_p = (speech_models_dir or (mod_p / "whisper"))
    vis_p = (vision_models_dir or mod_p)
    dat_p = (data_dir or (cwd / "data"))
    tmp_p = (temp_dir or Path(tempfile.gettempdir()))

    def _existing_anchor(p: Path) -> Path:
        cur = p
        while not cur.exists() and cur != cur.parent:
            cur = cur.parent
        return cur if cur.exists() else Path("/")

    app_vol_key = _volume_key_for_path(app_p)
    roles = (
        ("application", app_p),
        ("models", mod_p),
        ("speech_models", sp_p),
        ("vision_models", vis_p),
        ("data", dat_p),
        ("temp", tmp_p),
    )

    vols: List[StorageVolumeInfo] = []
    for role, target in roles:
        anchor = _existing_anchor(target)
        vkey = _volume_key_for_path(anchor)
        try:
            usage = du(str(anchor))
            vols.append(
                StorageVolumeInfo(
                    role=role,
                    path=_sanitize_text(str(anchor)),
                    total_gb=round(usage.total / (1024 ** 3), 2),
                    available_gb=round(usage.free / (1024 ** 3), 2),
                    used_percent=round(float(usage.percent), 1),
                    volume_key=vkey,
                    separate_from_app_volume=(vkey != app_vol_key),
                    exists=target.exists(),
                )
            )
        except Exception:
            vols.append(
                StorageVolumeInfo(
                    role=role,
                    path=_sanitize_text(str(target)),
                    total_gb=None,
                    available_gb=None,
                    used_percent=None,
                    volume_key=vkey,
                    separate_from_app_volume=(vkey != app_vol_key),
                    exists=False,
                )
            )

    app_v = vols[0] if vols else None
    sep = any(v.separate_from_app_volume for v in vols if v.role in ("models", "speech_models", "vision_models"))
    return StorageInfo(
        primary_total_gb=app_v.total_gb if app_v else None,
        primary_available_gb=app_v.available_gb if app_v else None,
        volumes=tuple(vols),
        separate_model_volume=sep,
    )


def detect_onnx_execution_providers() -> Tuple[str, ...]:
    if not _module_exists("onnxruntime"):
        return ()
    try:
        import onnxruntime as ort  # type: ignore

        return tuple(str(p) for p in ort.get_available_providers())
    except Exception:
        return ()


def detect_acceleration_capabilities(
    pinfo: PlatformInfo,
    gpus: Sequence[GPUDeviceInfo],
    onnx_providers: Sequence[str],
    *,
    pywhisper_installed: Optional[bool] = None,
    onnxruntime_installed: Optional[bool] = None,
) -> Tuple[AccelerationCapability, ...]:
    """Distinguish physical GPU presence from driver availability and AI runtime support."""
    has_pw = _module_exists("pywhispercpp") if pywhisper_installed is None else pywhisper_installed
    has_ort = (_module_exists("onnxruntime") if onnxruntime_installed is None else onnxruntime_installed) and bool(onnx_providers)
    gpu_names_ifaces = {iface for g in gpus for iface in g.acceleration_interfaces}
    gpu_mfgs = {g.manufacturer for g in gpus}

    caps: List[AccelerationCapability] = [
        AccelerationCapability(
            backend="cpu",
            hardware_present=True,
            driver_available=True,
            runtime_installed=True,
            engine_supported=True,
            verified_available=True,
            inference_verified=False,
            status="verified_available",
            notes=f"Portable {pinfo.architecture} CPU execution available.",
        )
    ]

    # Apple Metal
    if pinfo.os_family == "macos":
        metal_hw = "apple_metal" in gpu_names_ifaces or pinfo.architecture == "arm64"
        caps.append(
            AccelerationCapability(
                backend="apple_metal",
                hardware_present=metal_hw,
                driver_available=True if metal_hw else False,
                runtime_installed=metal_hw,
                engine_supported=metal_hw,
                verified_available=metal_hw,
                inference_verified=False,
                status="verified_available" if metal_hw else "unsupported",
                notes="Apple Metal GPU/unified acceleration via macOS frameworks and Ollama." if metal_hw else "No Metal GPU detected.",
            )
        )

    # NVIDIA CUDA
    nv_hw = ("NVIDIA" in gpu_mfgs) or ("cuda" in gpu_names_ifaces)
    if nv_hw or pinfo.os_family != "macos":
        nv_driver = any(g.manufacturer == "NVIDIA" and bool(g.driver_version) for g in gpus)
        cuda_rt = ("CUDAExecutionProvider" in onnx_providers) or ("TensorrtExecutionProvider" in onnx_providers)
        if not nv_hw:
            nv_status: Any = "unsupported"
            nv_note = "No NVIDIA GPU detected."
        elif not nv_driver:
            nv_status = "driver_missing"
            nv_note = "NVIDIA hardware detected, but nvidia-smi/driver status could not be verified."
        elif not (cuda_rt or has_pw):
            nv_status = "runtime_missing"
            nv_note = "NVIDIA GPU and driver present, but CUDA ONNX/ASR runtime libraries are not installed."
        else:
            nv_status = "verified_available" if cuda_rt else "hardware_only"
            nv_note = (
                "NVIDIA GPU + CUDA ONNX execution provider ready."
                if cuda_rt
                else "NVIDIA GPU + driver detected; runtime uses CUDA only where compiled (e.g., Ollama)."
            )
        caps.append(
            AccelerationCapability(
                backend="nvidia_cuda",
                hardware_present=nv_hw,
                driver_available=nv_driver if nv_hw else False,
                runtime_installed=cuda_rt,
                engine_supported=nv_hw and cuda_rt,
                verified_available=bool(nv_hw and nv_driver and cuda_rt),
                inference_verified=False,
                status=nv_status,
                notes=nv_note,
            )
        )

    # DirectML (Windows)
    if pinfo.os_family == "windows":
        dml_hw = len(gpus) > 0 and any(g.gpu_type != "virtual" for g in gpus)
        dml_rt = "DmlExecutionProvider" in onnx_providers
        caps.append(
            AccelerationCapability(
                backend="directml",
                hardware_present=dml_hw,
                driver_available=dml_hw,
                runtime_installed=dml_rt,
                engine_supported=dml_rt,
                verified_available=bool(dml_hw and dml_rt),
                inference_verified=False,
                status="verified_available" if (dml_hw and dml_rt) else ("runtime_missing" if dml_hw else "unsupported"),
                notes="DirectML GPU acceleration via onnxruntime-directml." if dml_rt else "DirectML GPU execution provider not installed.",
            )
        )

    # AMD ROCm (Linux)
    if pinfo.os_family == "linux":
        amd_hw = ("AMD" in gpu_mfgs) or ("rocm" in gpu_names_ifaces)
        rocm_rt = ("ROCMExecutionProvider" in onnx_providers) or Path("/dev/kfd").exists()
        caps.append(
            AccelerationCapability(
                backend="amd_rocm",
                hardware_present=amd_hw,
                driver_available=Path("/dev/kfd").exists() if amd_hw else False,
                runtime_installed="ROCMExecutionProvider" in onnx_providers,
                engine_supported=amd_hw and rocm_rt,
                verified_available=bool(amd_hw and "ROCMExecutionProvider" in onnx_providers),
                inference_verified=False,
                status="verified_available" if (amd_hw and "ROCMExecutionProvider" in onnx_providers) else ("hardware_only" if amd_hw else "unsupported"),
                notes="AMD GPU / ROCm inspection via sysfs & ONNX Runtime.",
            )
        )

    # ONNX Runtime CPU baseline
    caps.append(
        AccelerationCapability(
            backend="onnx_cpu",
            hardware_present=True,
            driver_available=True,
            runtime_installed=has_ort,
            engine_supported=has_ort,
            verified_available=("CPUExecutionProvider" in onnx_providers) or has_ort,
            inference_verified=False,
            status="verified_available" if has_ort else "runtime_missing",
            notes=f"ONNX providers: {', '.join(onnx_providers) or 'none'}",
        )
    )

    return tuple(caps)


def inspect_ai_runtimes(
    *,
    pinfo: PlatformInfo,
    ollama_status: OllamaRuntimeSnapshot,
    accelerations: Sequence[AccelerationCapability],
    onnx_providers: Sequence[str],
    whisper_model: str = "vaani-1-asr",
    whisper_models_dir: str = "models/whisper",
    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx",
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin",
    qwen3_tts_path: str = "models/tts/qwen3-tts-0.6b-customvoice-8bit",
    chatterbox_path: str = "models/tts/chatterbox-multilingual-v3-8bit",
    tts_worker_python: str = ".venv-tts/bin/python",
    vision_model: str = "qwen3-vl:4b",
    embedding_model: str = "nomic-embed-text",
) -> Tuple[RuntimeCompatibilityItem, ...]:
    """Reuse Phases 12.4 and 12.5 runtime inspectors without loading models or starting stopped services."""
    from jarvis.voice.stt import inspect_asr_runtime_compatibility
    from jarvis.voice.tts import is_apple_silicon_mlx_supported

    verified_accels = tuple(a.backend for a in accelerations if a.verified_available)
    running_names = {str(m.get("name", "")).lower() for m in ollama_status.running_models}
    installed_lower = [m.lower() for m in ollama_status.installed_models]

    def _has_ollama_model(target: str) -> Optional[bool]:
        if not ollama_status.reachable:
            return None
        t = target.strip().lower()
        base = t.split(":", 1)[0]
        return any(m == t or m.startswith(t) or m.split(":", 1)[0] == base for m in installed_lower)

    def _is_running(target: str) -> Optional[bool]:
        if not ollama_status.reachable:
            return None
        t = target.strip().lower()
        base = t.split(":", 1)[0]
        return any(m == t or m.split(":", 1)[0] == base for m in running_names)

    # 1. Ollama LLM
    ollama_bin = shutil.which("ollama") is not None or ollama_status.reachable
    cfg_installed = _has_ollama_model(ollama_status.configured_model)
    items: List[RuntimeCompatibilityItem] = [
        RuntimeCompatibilityItem(
            runtime_id="ollama-llm",
            category="llm",
            installed=ollama_bin,
            platform_compatible=pinfo.os_family in ("macos", "windows", "linux"),
            architecture_compatible=pinfo.architecture in ("arm64", "x64"),
            supported_acceleration=verified_accels,
            model_available=cfg_installed,
            currently_running=_is_running(ollama_status.configured_model),
            ready=bool(ollama_status.reachable and cfg_installed),
            detail=(
                f"Service running; {len(ollama_status.installed_models)} model(s) installed"
                if ollama_status.reachable
                else (ollama_status.error or "Ollama service is not currently running.")
            ),
        )
    ]

    # 2. Vaani-1 ASR / pywhispercpp (reusing Phase 12.4 inspector)
    gpu_hint = "nvidia" if "nvidia_cuda" in verified_accels else ""
    asr_desc = inspect_asr_runtime_compatibility(
        model_name=whisper_model,
        models_dir=whisper_models_dir,
        os_family=pinfo.os_family,
        architecture=pinfo.architecture,
        gpu_vendor=gpu_hint,
    )
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="vaani-1-asr",
            category="asr",
            installed=asr_desc.pywhispercpp_available,
            platform_compatible=True,
            architecture_compatible=pinfo.architecture in ("arm64", "x64"),
            supported_acceleration=(asr_desc.preferred_compute_backend,),
            model_available=asr_desc.model_exists,
            currently_running=None,
            ready=asr_desc.vaani_multilingual_ready,
            detail=asr_desc.notes,
        )
    )

    # 3. Kokoro-82M ONNX TTS (portable)
    kokoro_files = Path(kokoro_model_path).is_file() and Path(kokoro_voices_path).is_file()
    kokoro_pkg = _module_exists("kokoro_onnx")
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="kokoro-82m",
            category="tts",
            installed=kokoro_pkg,
            platform_compatible=True,
            architecture_compatible=pinfo.architecture in ("arm64", "x64"),
            supported_acceleration=("onnx_cpu",),
            execution_providers=tuple(onnx_providers),
            model_available=kokoro_files,
            currently_running=None,
            ready=bool(kokoro_pkg and kokoro_files),
            detail="Portable ONNX TTS engine.",
        )
    )

    # 4. Qwen3-TTS & Chatterbox MLX (Apple Silicon macOS only)
    mlx_platform_ok = (pinfo.os_family == "macos" and pinfo.architecture == "arm64") and (
        sys.platform != "darwin" or is_apple_silicon_mlx_supported()
    )
    worker_py = Path(tts_worker_python).is_file()
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="qwen3-tts-mlx",
            category="tts",
            installed=worker_py,
            platform_compatible=mlx_platform_ok,
            architecture_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            supported_acceleration=("apple_metal",) if mlx_platform_ok else (),
            model_available=Path(qwen3_tts_path).exists(),
            currently_running=None,
            ready=bool(mlx_platform_ok and worker_py and Path(qwen3_tts_path).exists()),
            detail="Apple Silicon MLX TTS worker." if mlx_platform_ok else "Unsupported on non-Apple-Silicon hosts.",
        )
    )
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="chatterbox-mlx",
            category="tts",
            installed=worker_py,
            platform_compatible=mlx_platform_ok,
            architecture_compatible=(pinfo.os_family == "macos" and pinfo.architecture == "arm64"),
            supported_acceleration=("apple_metal",) if mlx_platform_ok else (),
            model_available=Path(chatterbox_path).exists(),
            currently_running=None,
            ready=bool(mlx_platform_ok and worker_py and Path(chatterbox_path).exists()),
            detail="Apple Silicon MLX Hindi/Hinglish TTS." if mlx_platform_ok else "Unsupported on non-Apple-Silicon hosts.",
        )
    )

    # 5. Native OS Speech Fallback
    if pinfo.os_family == "macos":
        nat_ready = shutil.which("say") is not None
        nat_id = "macos-say"
    elif pinfo.os_family == "windows":
        nat_ready = (sys.platform == "win32")
        nat_id = "windows-sapi"
    else:
        nat_ready = False
        nat_id = "native-tts"
    items.append(
        RuntimeCompatibilityItem(
            runtime_id=nat_id,
            category="tts",
            installed=nat_ready,
            platform_compatible=pinfo.os_family in ("macos", "windows"),
            architecture_compatible=True,
            supported_acceleration=("cpu",),
            model_available=nat_ready,
            ready=nat_ready,
            detail="Built-in OS speech synthesis fallback.",
        )
    )

    # 6. Vision LLM + OCR (Phase 12.5)
    vis_installed = _has_ollama_model(vision_model)
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="vision-llm",
            category="vision",
            installed=ollama_bin,
            platform_compatible=True,
            architecture_compatible=pinfo.architecture in ("arm64", "x64"),
            supported_acceleration=verified_accels,
            model_available=vis_installed,
            currently_running=_is_running(vision_model),
            ready=bool(ollama_status.reachable and vis_installed),
            detail=f"Vision model '{vision_model}' via Ollama.",
        )
    )

    # 7. Embeddings (Ollama)
    emb_installed = _has_ollama_model(embedding_model)
    items.append(
        RuntimeCompatibilityItem(
            runtime_id="ollama-embeddings",
            category="embeddings",
            installed=ollama_bin,
            platform_compatible=True,
            architecture_compatible=pinfo.architecture in ("arm64", "x64"),
            supported_acceleration=tuple(dict.fromkeys(("cpu", *verified_accels))),
            model_available=emb_installed,
            currently_running=_is_running(embedding_model),
            ready=bool(ollama_status.reachable and emb_installed),
            detail=f"Embedding model '{embedding_model}' via local Ollama.",
        )
    )
    return tuple(items)


def build_memory_resource_estimate(
    memory: MemoryInfo,
    gpus: Sequence[GPUDeviceInfo],
    ollama_status: OllamaRuntimeSnapshot,
) -> MemoryResourceEstimate:
    """Compute conservative headroom estimates without double-counting unified, shared, or swap memory."""
    notes: List[str] = []
    tot_ram = memory.total_physical_gb
    avail_ram = memory.available_physical_gb

    # Pick single primary discrete/unified GPU capacity (never sum multiple GPUs blindly!)
    primary_discrete = max(
        (g for g in gpus if not g.unified_memory and g.dedicated_vram_gb is not None),
        key=lambda g: float(g.dedicated_vram_gb or 0.0),
        default=None,
    )
    shared_gpu_gb = max((g.shared_memory_gb for g in gpus if g.shared_memory_gb is not None), default=None)

    ded_vram = primary_discrete.dedicated_vram_gb if primary_discrete else None
    avail_vram = primary_discrete.available_vram_gb if primary_discrete else None

    os_reserve = 2.8 if (tot_ram is None or tot_ram >= 12.0) else 2.0
    desktop_reserve = 0.8
    voice_vision_reserve = 1.4  # Vaani-1 ASR + Kokoro/TTS + VAD reserves when active
    kv_headroom = 1.2

    active_vram_gb = round(
        sum(float(m.get("size_vram_gb", 0.0) or 0.0) for m in ollama_status.running_models),
        2,
    )

    safe_budget: Optional[float] = None
    if memory.unified_memory and tot_ram is not None:
        # Apple Silicon unified memory shares CPU + GPU pool; do not double-count RAM + VRAM.
        pool_basis = avail_ram if avail_ram is not None else max(0.0, tot_ram - os_reserve)
        usable = max(0.0, (avail_ram if avail_ram is not None else tot_ram) - desktop_reserve - voice_vision_reserve - kv_headroom)
        # Keep conservative ceiling against total physical unified pool (leaving OS reserve intact)
        max_pool_cap = max(0.0, tot_ram - os_reserve - desktop_reserve - voice_vision_reserve)
        safe_budget = round(min(max_pool_cap, usable + active_vram_gb), 2)
        notes.append("Unified memory treated as one shared pool; GPU memory not added to system RAM.")
    elif ded_vram is not None and ded_vram >= 2.0:
        # Dedicated GPU VRAM governs GPU-offloaded LLM headroom separately from shared host RAM
        vram_headroom = max(0.0, (avail_vram if avail_vram is not None else ded_vram) - 0.6)
        safe_budget = round(vram_headroom, 2)
        notes.append("Discrete VRAM budget tracked separately from host system RAM and shared GPU memory.")
        if shared_gpu_gb is not None:
            notes.append("Windows/integrated shared graphics memory is excluded from dedicated VRAM and total RAM.")
    elif avail_ram is not None:
        usable = max(0.0, avail_ram - desktop_reserve - voice_vision_reserve - kv_headroom)
        safe_budget = round(usable, 2)
        notes.append("CPU/integrated-GPU execution uses available physical RAM (excluding swap and shared graphics overlap).")

    return MemoryResourceEstimate(
        total_physical_ram_gb=tot_ram,
        available_system_ram_gb=avail_ram,
        dedicated_vram_gb=ded_vram,
        available_vram_gb=avail_vram,
        shared_gpu_memory_gb=shared_gpu_gb,
        unified_memory=memory.unified_memory,
        os_reserve_gb=os_reserve,
        desktop_rendering_reserve_gb=desktop_reserve,
        voice_vision_reserve_gb=voice_vision_reserve,
        kv_cache_headroom_gb=kv_headroom,
        active_ollama_vram_gb=active_vram_gb,
        estimated_safe_llm_budget_gb=safe_budget,
        double_counting_prevented=True,
        notes=tuple(notes),
    )


# ---------------------------------------------------------------------------
# Centralized Hardware Intelligence Service (Lifecycle Cache + Singleflight)
# ---------------------------------------------------------------------------


@dataclass
class _StableHardwareCache:
    os_info: OSHardwareInfo
    processor: ProcessorInfo
    gpus: Tuple[GPUDeviceInfo, ...]
    onnx_providers: Tuple[str, ...]
    accelerations: Tuple[AccelerationCapability, ...]
    detection_sources: Tuple[str, ...]
    captured_at_mono: float


class HardwareIntelligenceService:
    """Thread/async-safe hardware service caching stable specs while refreshing dynamic metrics cleanly."""

    def __init__(self, *, dynamic_ttl_seconds: float = 15.0) -> None:
        self._lock = threading.Lock()
        self._dynamic_ttl = max(1.0, float(dynamic_ttl_seconds))
        self._stable_cache: Optional[_StableHardwareCache] = None
        self._last_profile: Optional[UnifiedHardwareProfile] = None
        self._last_profile_mono: float = 0.0

    def invalidate_cache(self) -> None:
        with self._lock:
            self._stable_cache = None
            self._last_profile = None
            self._last_profile_mono = 0.0

    def _collect_stable_sync(self, pinfo: PlatformInfo) -> _StableHardwareCache:
        os_info = _detect_os_hardware(pinfo)
        if pinfo.os_family == "macos":
            cpu = _probe_cpu_macos(pinfo)
        elif pinfo.os_family == "windows":
            cpu = _probe_cpu_windows(pinfo)
        else:
            cpu = _probe_cpu_linux(pinfo)

        mem_init = _probe_memory(pinfo)
        if pinfo.os_family == "macos":
            gpus = tuple(_probe_gpus_macos(pinfo, mem_init.total_physical_gb))
        elif pinfo.os_family == "windows":
            gpus = tuple(_probe_gpus_windows(mem_init.total_physical_gb))
        else:
            gpus = tuple(_probe_gpus_linux())

        onnx_p = detect_onnx_execution_providers()
        accels = detect_acceleration_capabilities(pinfo, gpus, onnx_p)
        sources = tuple(
            dict.fromkeys(
                [cpu.detection_source, mem_init.detection_source, *(g.detection_source for g in gpus)]
            )
        )
        return _StableHardwareCache(
            os_info=os_info,
            processor=cpu,
            gpus=gpus,
            onnx_providers=onnx_p,
            accelerations=accels,
            detection_sources=sources,
            captured_at_mono=time.monotonic(),
        )

    async def get_profile(
        self,
        *,
        force_refresh: bool = False,
        ollama_client: Any = None,
        settings: Any = None,
    ) -> UnifiedHardwareProfile:
        """Return sanitized hardware intelligence without blocking startup or invoking heavy benchmarks."""
        now = time.monotonic()
        with self._lock:
            if (
                not force_refresh
                and self._last_profile is not None
                and (now - self._last_profile_mono) <= self._dynamic_ttl
            ):
                p = self._last_profile
                return UnifiedHardwareProfile(
                    schema_version=p.schema_version,
                    captured_at=p.captured_at,
                    detection_duration_ms=0.0,
                    confidence=p.confidence,
                    os_info=p.os_info,
                    processor=p.processor,
                    memory=p.memory,
                    gpus=p.gpus,
                    storage=p.storage,
                    accelerations=p.accelerations,
                    runtimes=p.runtimes,
                    ollama_status=p.ollama_status,
                    resource_estimate=p.resource_estimate,
                    missing_fields=p.missing_fields,
                    limitations=p.limitations,
                    detection_sources=p.detection_sources,
                    from_cache=True,
                )

        t0 = time.perf_counter()
        pinfo = detect_platform_info()

        def _stable_sync() -> _StableHardwareCache:
            with self._lock:
                if not force_refresh and self._stable_cache is not None:
                    return self._stable_cache
            st = self._collect_stable_sync(pinfo)
            with self._lock:
                self._stable_cache = st
            return st

        stable = await asyncio.to_thread(_stable_sync)

        # Dynamic probes (non-blocking)
        def _dynamic_sync() -> Tuple[MemoryInfo, StorageInfo]:
            mem = _probe_memory(pinfo)
            mod_dir = Path(getattr(settings, "whisper_models_dir", "models/whisper")).parent if settings else None
            sp_dir = Path(getattr(settings, "whisper_models_dir", "models/whisper")) if settings else None
            dat_dir = Path(getattr(settings, "conversations_db_path", "data/conversations.db")).parent if settings else None
            stor = detect_storage_intelligence(
                models_dir=mod_dir,
                speech_models_dir=sp_dir,
                vision_models_dir=mod_dir,
                data_dir=dat_dir,
            )
            return mem, stor

        mem_task = asyncio.to_thread(_dynamic_sync)

        async def _ollama_probe() -> OllamaRuntimeSnapshot:
            cfg_model = str(getattr(settings, "ollama_model", "qwen3:8b")) if settings else "qwen3:8b"
            vis_model = str(getattr(settings, "vision_model", "qwen3-vl:4b")) if settings else "qwen3-vl:4b"
            if ollama_client is None:
                return OllamaRuntimeSnapshot(
                    reachable=False,
                    configured_model=cfg_model,
                    vision_model=vis_model,
                    error="Ollama client not initialized.",
                )
            try:
                st = await asyncio.wait_for(ollama_client.check_health(), timeout=1.2)
                running: List[Dict[str, Any]] = []
                if st.reachable and hasattr(ollama_client, "list_running_models"):
                    try:
                        running = await ollama_client.list_running_models(timeout_seconds=0.8)
                    except Exception:
                        running = []
                return OllamaRuntimeSnapshot(
                    reachable=bool(st.reachable),
                    configured_model=cfg_model,
                    vision_model=vis_model,
                    installed_models=tuple(getattr(st, "available_models", None) or []),
                    running_models=tuple(running),
                    error=_sanitize_text(getattr(st, "error", None)) or None,
                )
            except Exception as exc:
                return OllamaRuntimeSnapshot(
                    reachable=False,
                    configured_model=cfg_model,
                    vision_model=vis_model,
                    error=_sanitize_text(str(exc)),
                )

        (memory, storage), ollama_snap = await asyncio.gather(mem_task, _ollama_probe())

        runtimes = inspect_ai_runtimes(
            pinfo=pinfo,
            ollama_status=ollama_snap,
            accelerations=stable.accelerations,
            onnx_providers=stable.onnx_providers,
            whisper_model=str(getattr(settings, "whisper_model", "vaani-1-asr")) if settings else "vaani-1-asr",
            whisper_models_dir=str(getattr(settings, "whisper_models_dir", "models/whisper")) if settings else "models/whisper",
            kokoro_model_path=str(getattr(settings, "kokoro_model_path", "models/kokoro/kokoro-v1.0.onnx")) if settings else "models/kokoro/kokoro-v1.0.onnx",
            kokoro_voices_path=str(getattr(settings, "kokoro_voices_path", "models/kokoro/voices-v1.0.bin")) if settings else "models/kokoro/voices-v1.0.bin",
            qwen3_tts_path=str(getattr(settings, "qwen3_tts_model_path", "models/tts/qwen3-tts-0.6b-customvoice-8bit")) if settings else "models/tts/qwen3-tts-0.6b-customvoice-8bit",
            chatterbox_path=str(getattr(settings, "chatterbox_model_path", "models/tts/chatterbox-multilingual-v3-8bit")) if settings else "models/tts/chatterbox-multilingual-v3-8bit",
            tts_worker_python=str(getattr(settings, "tts_worker_python", ".venv-tts/bin/python")) if settings else ".venv-tts/bin/python",
            vision_model=ollama_snap.vision_model,
            embedding_model=str(getattr(settings, "memory_embedding_model", "nomic-embed-text")) if settings else "nomic-embed-text",
        )

        res_est = build_memory_resource_estimate(memory, stable.gpus, ollama_snap)

        missing: List[str] = []
        limitations: List[str] = []
        if stable.processor.model == "Unknown":
            missing.append("processor.model")
        if memory.total_physical_gb is None:
            missing.append("memory.total_physical_gb")
        if not stable.gpus:
            missing.append("gpus")
            limitations.append("No dedicated or integrated GPU details could be enumerated reliably.")
        if not ollama_snap.reachable:
            limitations.append("Local Ollama service is not running; installed models could not be queried.")

        confidence: Literal["high", "medium", "low"] = (
            "high" if not missing else ("medium" if len(missing) <= 2 else "low")
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        profile = UnifiedHardwareProfile(
            schema_version=HARDWARE_PROFILE_SCHEMA_VERSION,
            captured_at=_utc_now_iso(),
            detection_duration_ms=elapsed_ms,
            confidence=confidence,
            os_info=stable.os_info,
            processor=stable.processor,
            memory=memory,
            gpus=stable.gpus,
            storage=storage,
            accelerations=stable.accelerations,
            runtimes=runtimes,
            ollama_status=ollama_snap,
            resource_estimate=res_est,
            missing_fields=tuple(missing),
            limitations=tuple(limitations),
            detection_sources=stable.detection_sources,
            from_cache=False,
        )

        with self._lock:
            self._last_profile = profile
            self._last_profile_mono = time.monotonic()
        return profile


_DEFAULT_HARDWARE_SERVICE = HardwareIntelligenceService()


def get_hardware_service() -> HardwareIntelligenceService:
    return _DEFAULT_HARDWARE_SERVICE


def format_hardware_answer(profile: UnifiedHardwareProfile, *, focus: str = "all") -> str:
    """Build deterministic, conversational answers for hardware queries without claiming model benchmarks."""
    f = (focus or "all").strip().lower()
    cpu = profile.processor
    mem = profile.memory
    gpus = profile.gpus
    stor = profile.storage
    ol = profile.ollama_status

    if f == "processor":
        cores = f"{cpu.physical_cores} physical / {cpu.logical_cores} logical cores" if cpu.physical_cores and cpu.logical_cores else f"{cpu.logical_cores or 'unknown'} cores"
        return f"Your system has a {cpu.model} ({cpu.architecture}, {cores})."

    if f in ("memory", "ram"):
        uni = " unified memory" if mem.unified_memory else " RAM"
        return (
            f"Your system has {mem.total_physical_gb} GB{uni}, with {mem.available_physical_gb} GB currently available "
            f"({mem.utilization_percent}% used)."
        )

    if f == "gpu":
        if not gpus:
            return "No dedicated or integrated GPU was reported on this system."
        parts = []
        for g in gpus:
            if g.unified_memory:
                est = f", recommended Metal working set ~{g.recommended_working_set_gb} GB" if g.recommended_working_set_gb else ""
                parts.append(f"{g.name} (unified memory shared with {mem.total_physical_gb} GB RAM{est})")
            elif g.dedicated_vram_gb is not None:
                shared = f", {g.shared_memory_gb} GB shared" if g.shared_memory_gb else ""
                parts.append(f"{g.name} ({g.gpu_type}, {g.dedicated_vram_gb} GB dedicated VRAM{shared})")
            else:
                parts.append(f"{g.name} ({g.gpu_type})")
        return "Detected graphics processor(s): " + "; ".join(parts) + "."

    if f == "acceleration":
        verified = [a.backend for a in profile.accelerations if a.verified_available and a.backend not in ("cpu", "onnx_cpu")]
        hw_only = [a.backend for a in profile.accelerations if a.hardware_present and not a.verified_available]
        if verified:
            msg = f"Verified GPU/hardware acceleration available: {', '.join(verified)}."
            if hw_only:
                msg += f" Detected hardware without complete runtime support: {', '.join(hw_only)}."
            return msg
        return "No verified GPU acceleration runtime is currently active; CPU execution is available."

    if f == "ollama":
        if ol.reachable:
            cnt = len(ol.installed_models)
            run_cnt = len(ol.running_models)
            return f"Local Ollama service is running with {cnt} installed model(s) ({run_cnt} currently loaded in memory)."
        return f"Local Ollama service is not running ({ol.error or 'unreachable'})."

    if f == "storage":
        app_v = stor.volumes[0] if stor.volumes else None
        if app_v and app_v.available_gb is not None:
            return f"Primary storage has {app_v.available_gb} GB free out of {app_v.total_gb} GB."
        return f"Available storage: {stor.primary_available_gb} GB free of {stor.primary_total_gb} GB."

    gpu_label = gpus[0].name if gpus else "CPU-only"
    return (
        f"System: {profile.os_info.os_name} {profile.os_info.os_version} ({cpu.architecture}) | "
        f"CPU: {cpu.model} | RAM: {mem.available_physical_gb}/{mem.total_physical_gb} GB"
        f"{' unified' if mem.unified_memory else ''} | GPU: {gpu_label} | "
        f"Storage: {stor.primary_available_gb} GB free"
    )


def detect_hardware_profile() -> HardwareProfile:
    """Inspect local CPU, RAM, OS, and disk to populate the legacy `HardwareProfile` summary."""
    pinfo = detect_platform_info()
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
        os_name=pinfo.os_name,
        os_version=pinfo.os_release or pinfo.os_version,
        architecture=pinfo.raw_architecture,
        cpu_cores=psutil.cpu_count(logical=True) or 4,
        total_ram_gb=total_ram_gb,
        available_disk_gb=avail_disk_gb,
        recommended_llm=rec_llm,
        recommended_num_ctx=rec_ctx,
        recommended_whisper=rec_whisper,
        os_family=pinfo.os_family,
        platform_target=pinfo.platform_target,
    )
