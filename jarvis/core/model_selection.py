"""Phase 12.7 — Centralized AI Model Catalog & Hardware-Aware Adaptive Model Selection Engine."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from jarvis.platform.hardware import UnifiedHardwareProfile

logger = logging.getLogger("jarvis.core.model_selection")

PerformanceProfileMode = Literal["fast", "balanced", "maximum_intelligence"]
SelectionMode = Literal["automatic", "manual"]
ComponentKind = Literal["llm", "asr", "tts", "vision", "embeddings"]
StatusBadge = Literal[
    "Recommended",
    "Active",
    "Installed",
    "Available for future download",
    "Compatible with limitations",
    "Requires runtime",
    "Requires validation",
    "Incompatible",
    "Insufficient resources",
]
PracticalityTier = Literal[
    "recommended",
    "practical",
    "loadable_slow",
    "insufficient_resources",
    "incompatible",
]


@dataclass(frozen=True)
class ModelCatalogEntry:
    """Verified/estimated metadata describing one local AI model across components."""

    model_id: str
    runtime_name: str
    component: ComponentKind
    family: str
    provider: str
    supported_os: Tuple[str, ...]
    supported_arch: Tuple[str, ...]
    supported_accelerations: Tuple[str, ...]
    supported_languages: Tuple[str, ...]
    quantization: str
    weight_size_gb: float
    min_ram_gb: float
    recommended_ram_gb: float
    min_vram_gb: Optional[float] = None
    recommended_num_ctx: int = 8192
    max_num_ctx: int = 32768
    kv_cache_per_8k_gb: float = 0.8
    embedding_dim: Optional[int] = None
    resident_by_default: bool = True
    requires_mlx_apple_silicon: bool = False
    required_dependencies: Tuple[str, ...] = ()
    workloads: Tuple[str, ...] = ()
    license_info: str = "Apache-2.0"
    restrictions: Tuple[str, ...] = ()
    metadata_basis: str = "verified_default"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in (
            "supported_os",
            "supported_arch",
            "supported_accelerations",
            "supported_languages",
            "required_dependencies",
            "workloads",
            "restrictions",
        ):
            d[k] = list(d[k])
        return d


# Default extensible catalog (never triggers downloads; preserves existing models)
DEFAULT_MODEL_CATALOG: Tuple[ModelCatalogEntry, ...] = (
    # ---- Language Models (Ollama local) ----
    ModelCatalogEntry(
        model_id="qwen3:1.7b",
        runtime_name="qwen3:1.7b",
        component="llm",
        family="qwen3",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "directml", "amd_rocm", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=1.4,
        min_ram_gb=6.0,
        recommended_ram_gb=8.0,
        min_vram_gb=2.0,
        recommended_num_ctx=4096,
        max_num_ctx=16384,
        kv_cache_per_8k_gb=0.45,
        required_dependencies=("ollama",),
        workloads=("fast_chat", "direct_commands", "lightweight_tasks"),
        license_info="Apache-2.0",
        restrictions=("Lighter reasoning depth on complex multi-step coding.",),
    ),
    ModelCatalogEntry(
        model_id="qwen3:4b",
        runtime_name="qwen3:4b",
        component="llm",
        family="qwen3",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "directml", "amd_rocm", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=2.6,
        min_ram_gb=8.0,
        recommended_ram_gb=12.0,
        min_vram_gb=3.5,
        recommended_num_ctx=8192,
        max_num_ctx=32768,
        kv_cache_per_8k_gb=0.65,
        required_dependencies=("ollama",),
        workloads=("everyday_chat", "coding", "tool_calling", "fast_mode"),
        license_info="Apache-2.0",
    ),
    ModelCatalogEntry(
        model_id="qwen3:8b",
        runtime_name="qwen3:8b",
        component="llm",
        family="qwen3",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "directml", "amd_rocm", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=5.2,
        min_ram_gb=12.0,
        recommended_ram_gb=16.0,
        min_vram_gb=6.0,
        recommended_num_ctx=8192,
        max_num_ctx=40960,
        kv_cache_per_8k_gb=0.95,
        required_dependencies=("ollama",),
        workloads=("everyday_chat", "reasoning", "coding", "planning", "multi_agent"),
        license_info="Apache-2.0",
        metadata_basis="verified_mac_production_baseline",
    ),
    ModelCatalogEntry(
        model_id="qwen3:14b",
        runtime_name="qwen3:14b",
        component="llm",
        family="qwen3",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "amd_rocm", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=9.3,
        min_ram_gb=20.0,
        recommended_ram_gb=24.0,
        min_vram_gb=10.5,
        recommended_num_ctx=16384,
        max_num_ctx=40960,
        kv_cache_per_8k_gb=1.5,
        required_dependencies=("ollama",),
        workloads=("deep_research", "complex_coding", "maximum_intelligence"),
        license_info="Apache-2.0",
        restrictions=("Slow without >=11 GB discrete VRAM or >=24 GB Apple Silicon unified memory.",),
    ),
    ModelCatalogEntry(
        model_id="qwen3:32b",
        runtime_name="qwen3:32b",
        component="llm",
        family="qwen3",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "amd_rocm"),
        supported_languages=("en", "hi", "hinglish", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=19.8,
        min_ram_gb=36.0,
        recommended_ram_gb=48.0,
        min_vram_gb=22.0,
        recommended_num_ctx=16384,
        max_num_ctx=40960,
        kv_cache_per_8k_gb=2.4,
        required_dependencies=("ollama",),
        workloads=("workstation_reasoning", "maximum_intelligence"),
        license_info="Apache-2.0",
        restrictions=("Requires >=48 GB RAM or >=22 GB dedicated VRAM for interactive speed.",),
    ),
    # ---- Speech Recognition (ASR) ----
    ModelCatalogEntry(
        model_id="vaani-1-asr",
        runtime_name="vaani-1-asr",
        component="asr",
        family="whisper-ggml",
        provider="pywhispercpp",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish"),
        quantization="GGML FP16/Q",
        weight_size_gb=0.95,
        min_ram_gb=4.0,
        recommended_ram_gb=8.0,
        recommended_num_ctx=1024,
        max_num_ctx=1024,
        kv_cache_per_8k_gb=0.25,
        required_dependencies=("pywhispercpp",),
        workloads=("voice_recognition", "indian_english", "hindi", "hinglish"),
        license_info="Open weights / local GGML",
        metadata_basis="verified_mac_production_baseline",
    ),
    ModelCatalogEntry(
        model_id="whisper:base.en",
        runtime_name="base.en",
        component="asr",
        family="whisper-ggml",
        provider="pywhispercpp",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "vulkan", "cpu"),
        supported_languages=("en",),
        quantization="GGML",
        weight_size_gb=0.14,
        min_ram_gb=4.0,
        recommended_ram_gb=6.0,
        required_dependencies=("pywhispercpp",),
        workloads=("english_only_fallback",),
        license_info="MIT",
        restrictions=("English only: loses Hindi and Hinglish accuracy compared to Vaani-1.",),
    ),
    # ---- Text-to-Speech (TTS) ----
    ModelCatalogEntry(
        model_id="qwen3-tts-mlx",
        runtime_name="qwen3-tts-0.6b-customvoice-8bit",
        component="tts",
        family="qwen3-tts",
        provider="mlx_audio",
        supported_os=("macos",),
        supported_arch=("arm64",),
        supported_accelerations=("apple_metal",),
        supported_languages=("en",),
        quantization="8-bit MLX",
        weight_size_gb=0.75,
        min_ram_gb=12.0,
        recommended_ram_gb=16.0,
        resident_by_default=False,
        requires_mlx_apple_silicon=True,
        required_dependencies=("mlx_audio", ".venv-tts"),
        workloads=("expressive_english_tts",),
        license_info="Apache-2.0",
        restrictions=("Apple Silicon macOS only (MLX runtime).",),
    ),
    ModelCatalogEntry(
        model_id="chatterbox-mlx",
        runtime_name="chatterbox-multilingual-v3-8bit",
        component="tts",
        family="chatterbox",
        provider="mlx_audio",
        supported_os=("macos",),
        supported_arch=("arm64",),
        supported_accelerations=("apple_metal",),
        supported_languages=("en", "hi", "hinglish"),
        quantization="8-bit MLX",
        weight_size_gb=0.9,
        min_ram_gb=12.0,
        recommended_ram_gb=16.0,
        resident_by_default=False,
        requires_mlx_apple_silicon=True,
        required_dependencies=("mlx_audio", ".venv-tts"),
        workloads=("hindi_hinglish_tts",),
        license_info="MIT",
        restrictions=("Apple Silicon macOS only (MLX runtime).",),
    ),
    ModelCatalogEntry(
        model_id="kokoro-82m",
        runtime_name="kokoro-v1.0.onnx",
        component="tts",
        family="kokoro",
        provider="onnxruntime",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("onnx_cpu", "cpu"),
        supported_languages=("en", "hi", "hinglish"),
        quantization="ONNX FP32/INT8",
        weight_size_gb=0.35,
        min_ram_gb=4.0,
        recommended_ram_gb=8.0,
        required_dependencies=("kokoro_onnx", "onnxruntime"),
        workloads=("cross_platform_neural_tts", "low_latency_tts"),
        license_info="Apache-2.0",
        metadata_basis="verified_cross_platform",
    ),
    ModelCatalogEntry(
        model_id="macos-say",
        runtime_name="macos-say",
        component="tts",
        family="system-tts",
        provider="macos",
        supported_os=("macos",),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("cpu",),
        supported_languages=("en", "hi"),
        quantization="OS built-in",
        weight_size_gb=0.0,
        min_ram_gb=2.0,
        recommended_ram_gb=4.0,
        workloads=("native_fallback_tts",),
        license_info="OS built-in",
    ),
    ModelCatalogEntry(
        model_id="windows-sapi",
        runtime_name="windows-sapi",
        component="tts",
        family="system-tts",
        provider="windows",
        supported_os=("windows",),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("cpu",),
        supported_languages=("en", "hi"),
        quantization="OS built-in",
        weight_size_gb=0.0,
        min_ram_gb=2.0,
        recommended_ram_gb=4.0,
        workloads=("native_fallback_tts",),
        license_info="OS built-in",
    ),
    # ---- Vision Models (On-Demand) ----
    ModelCatalogEntry(
        model_id="qwen3-vl:4b",
        runtime_name="qwen3-vl:4b",
        component="vision",
        family="qwen3-vl",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "directml", "amd_rocm", "vulkan", "cpu"),
        supported_languages=("en", "hi", "hinglish"),
        quantization="Q4_K_M",
        weight_size_gb=3.3,
        min_ram_gb=10.0,
        recommended_ram_gb=14.0,
        min_vram_gb=4.5,
        recommended_num_ctx=4096,
        max_num_ctx=16384,
        kv_cache_per_8k_gb=0.6,
        resident_by_default=False,
        required_dependencies=("ollama",),
        workloads=("visual_reasoning", "diagram_analysis", "camera_vqa"),
        license_info="Apache-2.0",
        metadata_basis="verified_mac_production_baseline",
    ),
    ModelCatalogEntry(
        model_id="qwen2.5vl:7b",
        runtime_name="qwen2.5vl:7b",
        component="vision",
        family="qwen2.5-vl",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "amd_rocm", "cpu"),
        supported_languages=("en", "hi", "multilingual"),
        quantization="Q4_K_M",
        weight_size_gb=5.9,
        min_ram_gb=16.0,
        recommended_ram_gb=24.0,
        min_vram_gb=8.0,
        recommended_num_ctx=4096,
        max_num_ctx=16384,
        kv_cache_per_8k_gb=0.9,
        resident_by_default=False,
        required_dependencies=("ollama",),
        workloads=("high_detail_visual_reasoning",),
        license_info="Apache-2.0",
    ),
    # ---- Embeddings ----
    ModelCatalogEntry(
        model_id="nomic-embed-text",
        runtime_name="nomic-embed-text",
        component="embeddings",
        family="nomic-embed",
        provider="ollama",
        supported_os=("macos", "windows", "linux"),
        supported_arch=("arm64", "x64"),
        supported_accelerations=("apple_metal", "nvidia_cuda", "cpu"),
        supported_languages=("en",),
        quantization="F16/Q8",
        weight_size_gb=0.27,
        min_ram_gb=4.0,
        recommended_ram_gb=8.0,
        min_vram_gb=0.5,
        embedding_dim=768,
        resident_by_default=False,
        required_dependencies=("ollama",),
        workloads=("semantic_memory", "rag_embeddings"),
        license_info="Apache-2.0",
        metadata_basis="verified_mac_production_baseline",
    ),
)


class ModelCatalog:
    """Extensible local model registry combining verified defaults with custom user/Ollama entries."""

    def __init__(self, entries: Sequence[ModelCatalogEntry] = DEFAULT_MODEL_CATALOG) -> None:
        self._entries: Dict[str, ModelCatalogEntry] = {e.model_id: e for e in entries}

    def register(self, entry: ModelCatalogEntry) -> None:
        self._entries[entry.model_id] = entry

    def register_custom_models(self, entries: Sequence[ModelCatalogEntry]) -> None:
        for e in entries:
            self.register(e)

    def get(self, model_id: str) -> Optional[ModelCatalogEntry]:
        if model_id in self._entries:
            return self._entries[model_id]
        base = model_id.split(":", 1)[0]
        for entry in self._entries.values():
            if entry.runtime_name == model_id or entry.runtime_name == f"{base}:latest":
                return entry
        return None

    def list_by_component(self, component: ComponentKind) -> List[ModelCatalogEntry]:
        return [e for e in self._entries.values() if e.component == component]

    def all_entries(self) -> List[ModelCatalogEntry]:
        return list(self._entries.values())


# ---------------------------------------------------------------------------
# Evaluation & Selection Result Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelEvaluation:
    entry: ModelCatalogEntry
    installed: bool
    active: bool
    compatible: bool
    runtime_ready: bool
    practicality: PracticalityTier
    status_label: StatusBadge
    estimated_runtime_memory_gb: float
    acceleration_used: str
    explanation: str
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.entry.model_id,
            "runtime_name": self.entry.runtime_name,
            "component": self.entry.component,
            "family": self.entry.family,
            "provider": self.entry.provider,
            "quantization": self.entry.quantization,
            "weight_size_gb": self.entry.weight_size_gb,
            "estimated_runtime_memory_gb": self.estimated_runtime_memory_gb,
            "recommended_num_ctx": self.entry.recommended_num_ctx,
            "installed": self.installed,
            "active": self.active,
            "compatible": self.compatible,
            "runtime_ready": self.runtime_ready,
            "practicality": self.practicality,
            "status_label": self.status_label,
            "acceleration_used": self.acceleration_used,
            "explanation": self.explanation,
            "warnings": list(self.warnings),
            "license_info": self.entry.license_info,
            "restrictions": list(self.entry.restrictions),
        }


@dataclass(frozen=True)
class WorkloadBudgetBreakdown:
    resident_os_and_app_gb: float
    resident_llm_gb: float
    resident_asr_tts_gb: float
    peak_on_demand_vision_embed_gb: float
    kv_cache_overhead_gb: float
    safety_headroom_gb: float
    estimated_peak_total_gb: float
    fits_unified_or_system_ram: bool
    fits_dedicated_vram: Optional[bool]
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddingCompatibilityReport:
    configured_model: str
    configured_dim: int
    index_total_vectors: int
    index_models: Tuple[Dict[str, Any], ...]
    compatible_without_migration: bool
    migration_required: bool
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "configured_model": self.configured_model,
            "configured_dim": self.configured_dim,
            "index_total_vectors": self.index_total_vectors,
            "index_models": list(self.index_models),
            "compatible_without_migration": self.compatible_without_migration,
            "migration_required": self.migration_required,
            "message": self.message,
        }


@dataclass(frozen=True)
class SetupRecommendation:
    """Structured first-time / upgrade plan consumable by Phase 13 without downloading anything now."""

    recommended_installed_config: Dict[str, Optional[str]]
    recommended_missing_models: Tuple[Dict[str, Any], ...]
    optional_alternative_models: Tuple[Dict[str, Any], ...]
    required_runtimes: Tuple[str, ...]
    estimated_download_gb: float
    estimated_install_storage_gb: float
    estimated_runtime_memory_gb: float
    recommended_acceleration: str
    setup_actions: Tuple[str, ...]
    limitations: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "recommended_installed_config": dict(self.recommended_installed_config),
            "recommended_missing_models": list(self.recommended_missing_models),
            "optional_alternative_models": list(self.optional_alternative_models),
            "required_runtimes": list(self.required_runtimes),
            "estimated_download_gb": self.estimated_download_gb,
            "estimated_install_storage_gb": self.estimated_install_storage_gb,
            "estimated_runtime_memory_gb": self.estimated_runtime_memory_gb,
            "recommended_acceleration": self.recommended_acceleration,
            "setup_actions": list(self.setup_actions),
            "limitations": list(self.limitations),
        }


# ---------------------------------------------------------------------------
# Adaptive Selection Logic
# ---------------------------------------------------------------------------


def _match_ollama_installed(runtime_name: str, installed_list: Sequence[str]) -> bool:
    t = runtime_name.strip().lower()
    for m in installed_list:
        ml = m.strip().lower()
        if ml == t or (":" not in t and ml == f"{t}:latest"):
            return True
    return False


def _choose_effective_vram(hw: UnifiedHardwareProfile) -> Tuple[Optional[float], Optional[str], bool]:
    """Return (primary_dedicated_vram_gb, gpu_accel_label, has_verified_discrete_gpu)."""
    verified = {a.backend for a in hw.accelerations if a.verified_available}
    discrete = [g for g in hw.gpus if g.gpu_type == "discrete" and g.dedicated_vram_gb is not None]
    if discrete:
        best = max(discrete, key=lambda g: float(g.dedicated_vram_gb or 0.0))
        if best.manufacturer == "NVIDIA" and "nvidia_cuda" in verified:
            return best.dedicated_vram_gb, "nvidia_cuda", True
        if best.manufacturer == "NVIDIA":
            # Hardware present but CUDA runtime not verified -> Ollama may use GPU driver separately or CPU
            has_driver = any(a.backend == "nvidia_cuda" and a.driver_available for a in hw.accelerations)
            return best.dedicated_vram_gb, ("nvidia_driver" if has_driver else "cpu"), has_driver
        if "amd_rocm" in verified:
            return best.dedicated_vram_gb, "amd_rocm", True
        if "directml" in verified:
            return best.dedicated_vram_gb, "directml", True
        return best.dedicated_vram_gb, "cpu", False

    if hw.os_info.os_family == "macos" and "apple_metal" in verified:
        return None, "apple_metal", True
    if "directml" in verified:
        return None, "directml", False
    return None, "cpu", False


def _compute_llm_practicality(
    entry: ModelCatalogEntry,
    *,
    hw: UnifiedHardwareProfile,
    perf_mode: PerformanceProfileMode,
) -> Tuple[PracticalityTier, float, str, Tuple[str, ...]]:
    """Evaluate loadability vs interactive usability across unified, discrete VRAM, and integrated/CPU."""
    warnings: List[str] = []
    tot_ram = hw.memory.total_physical_gb
    est_runtime_mem = round(entry.weight_size_gb + (entry.kv_cache_per_8k_gb * (entry.recommended_num_ctx / 8192.0)) + 0.5, 2)

    if hw.os_info.os_family not in entry.supported_os or hw.os_info.os_architecture not in entry.supported_arch:
        return "incompatible", est_runtime_mem, "cpu", ("Unsupported OS or CPU architecture.",)

    if tot_ram is None:
        tier: PracticalityTier = "practical" if entry.weight_size_gb <= 3.0 else "insufficient_resources"
        return tier, est_runtime_mem, "cpu", ("System RAM could not be detected; using conservative estimate.",)

    ded_vram, accel_label, has_gpu_accel = _choose_effective_vram(hw)
    unified = hw.memory.unified_memory

    # Apple Silicon unified memory pool
    if unified:
        if tot_ram + 0.5 < entry.min_ram_gb:
            return "insufficient_resources", est_runtime_mem, accel_label or "apple_metal", (
                f"Requires ~{entry.min_ram_gb} GB unified memory (system has {tot_ram} GB).",
            )
        if tot_ram >= 30.0:
            if entry.model_id in ("qwen3:14b", "qwen3:32b") and perf_mode == "maximum_intelligence" and tot_ram >= 48.0:
                return "recommended", est_runtime_mem, "apple_metal", tuple(warnings)
            if entry.model_id == "qwen3:14b" and tot_ram >= 30.0:
                return "recommended", est_runtime_mem, "apple_metal", tuple(warnings)
            if entry.model_id == "qwen3:8b":
                return ("recommended" if perf_mode == "fast" else "practical"), est_runtime_mem, "apple_metal", tuple(warnings)
            if entry.weight_size_gb > 12.0 and tot_ram < 40.0:
                warnings.append("Large 32B weights leave tight headroom on 32 GB unified memory.")
                return "loadable_slow", est_runtime_mem, "apple_metal", tuple(warnings)
            return "practical", est_runtime_mem, "apple_metal", tuple(warnings)

        # 16 GB unified memory Mac (user's M5 16 GB baseline)
        if entry.model_id == "qwen3:8b":
            return ("practical" if perf_mode == "fast" else "recommended"), est_runtime_mem, "apple_metal", tuple(warnings)
        if entry.model_id == "qwen3:4b":
            return ("recommended" if perf_mode == "fast" else "practical"), est_runtime_mem, "apple_metal", tuple(warnings)
        if entry.model_id == "qwen3:1.7b":
            return "practical", est_runtime_mem, "apple_metal", tuple(warnings)
        if entry.model_id == "qwen3:14b":
            warnings.append("14B leaves minimal headroom when combined with voice/vision on 16 GB unified memory.")
            return "insufficient_resources", est_runtime_mem, "apple_metal", tuple(warnings)
        if entry.model_id == "qwen3:32b":
            return "insufficient_resources", est_runtime_mem, "apple_metal", ("Requires >=36 GB memory.",)
        return ("recommended" if tot_ram >= entry.recommended_ram_gb else "practical"), est_runtime_mem, "apple_metal", tuple(warnings)

    # Windows / Linux non-unified: discrete VRAM vs integrated CPU
    if ded_vram is not None and ded_vram >= 2.0 and has_gpu_accel:
        if entry.min_vram_gb is not None and ded_vram + 0.3 < entry.min_vram_gb:
            # Exceeds dedicated VRAM -> falls back to slow system RAM/CPU split
            if tot_ram >= entry.recommended_ram_gb and entry.weight_size_gb <= tot_ram * 0.45:
                warnings.append(f"Model exceeds {ded_vram} GB dedicated VRAM and would spill onto slower system RAM.")
                return "loadable_slow", est_runtime_mem, "cpu", tuple(warnings)
            return "insufficient_resources", est_runtime_mem, "cpu", (
                f"Needs ~{entry.min_vram_gb} GB VRAM or larger system RAM headroom.",
            )
        # Fits cleanly in discrete VRAM
        if ded_vram >= 10.5 and tot_ram >= 24.0:
            if entry.model_id == "qwen3:14b":
                return "recommended", est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)
            if entry.model_id == "qwen3:8b":
                return ("recommended" if perf_mode == "fast" else "practical"), est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)
        if ded_vram >= 6.0 and tot_ram >= 15.0:
            if entry.model_id == "qwen3:8b":
                return ("practical" if perf_mode == "fast" else "recommended"), est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)
            if entry.model_id == "qwen3:4b":
                return ("recommended" if perf_mode == "fast" else "practical"), est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)
        if ded_vram >= 3.5 and entry.model_id == "qwen3:4b":
            return "recommended", est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)
        return "practical", est_runtime_mem, accel_label or "nvidia_cuda", tuple(warnings)

    # Integrated GPU or CPU-only system: CPU speed constrains large dense models even when RAM is 32 GB!
    if tot_ram + 0.3 < entry.min_ram_gb:
        return "insufficient_resources", est_runtime_mem, "cpu", (
            f"System has {tot_ram} GB RAM; requires at least {entry.min_ram_gb} GB.",
        )
    if entry.weight_size_gb > 6.5:
        warnings.append("Running >7B parameters without discrete GPU VRAM results in slow CPU token throughput.")
        if tot_ram >= entry.recommended_ram_gb and perf_mode == "maximum_intelligence" and entry.weight_size_gb <= 10.5:
            return "loadable_slow", est_runtime_mem, "cpu", tuple(warnings)
        return "insufficient_resources" if entry.weight_size_gb > 12.0 else "loadable_slow", est_runtime_mem, "cpu", tuple(warnings)

    if tot_ram < 12.0:
        # 8 GB Windows laptop -> prefer 1.7B or 4B (4B tight with browser/OS)
        if entry.model_id == "qwen3:1.7b":
            return ("recommended" if perf_mode == "fast" else "practical"), est_runtime_mem, "cpu", tuple(warnings)
        if entry.model_id == "qwen3:4b":
            if hw.memory.available_physical_gb is not None and hw.memory.available_physical_gb < 3.4:
                warnings.append("Available RAM is currently tight; close unused apps or use 1.7B for smoother chat.")
                return "loadable_slow", est_runtime_mem, "cpu", tuple(warnings)
            return "recommended", est_runtime_mem, "cpu", tuple(warnings)
        return "insufficient_resources", est_runtime_mem, "cpu", tuple(warnings)

    # 16 GB or 32 GB Windows/Linux integrated GPU / CPU-only
    if entry.model_id == "qwen3:4b":
        return "recommended", est_runtime_mem, "cpu", ("Balanced CPU latency without dedicated GPU VRAM.",)
    if entry.model_id == "qwen3:8b":
        if tot_ram >= 24.0:
            if perf_mode in ("balanced", "maximum_intelligence"):
                warnings.append("CPU inference without discrete GPU VRAM is slower than GPU-offloaded systems.")
                return "practical", est_runtime_mem, "cpu", tuple(warnings)
            return "practical", est_runtime_mem, "cpu", tuple(warnings)
        warnings.append("On 16 GB integrated-GPU systems, 4B is faster on CPU while 8B runs with slower response latency.")
        return ("loadable_slow" if perf_mode == "fast" else "practical"), est_runtime_mem, "cpu", tuple(warnings)
    return "practical", est_runtime_mem, "cpu", tuple(warnings)


def evaluate_catalog_entry(
    entry: ModelCatalogEntry,
    *,
    hw: UnifiedHardwareProfile,
    perf_mode: PerformanceProfileMode,
    current_config: Dict[str, Optional[str]],
    embedding_index: Optional[Dict[str, Any]] = None,
) -> ModelEvaluation:
    """Evaluate compatibility, install state, and practicality of one catalog model on `hw`."""
    rt_map = {r.runtime_id: r for r in hw.runtimes}
    installed_ollama = hw.ollama_status.installed_models
    os_ok = hw.os_info.os_family in entry.supported_os
    arch_ok = hw.os_info.os_architecture in entry.supported_arch
    warnings: List[str] = []

    if entry.requires_mlx_apple_silicon and not (hw.os_info.os_family == "macos" and hw.os_info.os_architecture == "arm64"):
        return ModelEvaluation(
            entry=entry,
            installed=False,
            active=False,
            compatible=False,
            runtime_ready=False,
            practicality="incompatible",
            status_label="Incompatible",
            estimated_runtime_memory_gb=round(entry.weight_size_gb + 0.3, 2),
            acceleration_used="none",
            explanation=f"{entry.model_id} requires Apple Silicon MLX and is incompatible with {hw.os_info.os_name}.",
            warnings=entry.restrictions,
        )

    if not os_ok or not arch_ok:
        return ModelEvaluation(
            entry=entry,
            installed=False,
            active=False,
            compatible=False,
            runtime_ready=False,
            practicality="incompatible",
            status_label="Incompatible",
            estimated_runtime_memory_gb=round(entry.weight_size_gb + 0.3, 2),
            acceleration_used="none",
            explanation=f"Unsupported on {hw.os_info.os_name}/{hw.os_info.os_architecture}.",
        )

    active = (
        current_config.get(entry.component) == entry.runtime_name
        or current_config.get(entry.component) == entry.model_id
    )

    if entry.component == "llm":
        installed = hw.ollama_status.reachable and _match_ollama_installed(entry.runtime_name, installed_ollama)
        runtime_ready = hw.ollama_status.reachable
        tier, est_mem, accel, w_list = _compute_llm_practicality(entry, hw=hw, perf_mode=perf_mode)
        warnings.extend(w_list)
        if not hw.ollama_status.reachable:
            status: StatusBadge = "Requires runtime" if tier in ("recommended", "practical") else "Insufficient resources"
            exp = f"{entry.model_id} estimated compatible ({accel}), but local Ollama service is not reachable."
        elif tier == "insufficient_resources":
            status = "Insufficient resources"
            exp = warnings[0] if warnings else "Insufficient physical RAM or dedicated VRAM."
        elif not installed:
            status = "Available for future download" if tier in ("recommended", "practical") else "Compatible with limitations"
            exp = f"{entry.model_id} fits ({accel}, ~{est_mem} GB) cleanly when downloaded locally."
        elif active:
            status = "Active"
            exp = f"Active local model (~{est_mem} GB estimated memory via {accel})."
        elif tier == "recommended":
            status = "Recommended"
            exp = f"{entry.model_id} is recommended for {perf_mode.replace('_', ' ')} mode on your hardware ({accel})."
        elif tier == "loadable_slow":
            status = "Compatible with limitations"
            exp = warnings[0] if warnings else "Installed, but may respond slowly under current memory/compute."
        else:
            status = "Installed"
            exp = f"Installed locally ({accel}, ~{est_mem} GB runtime memory)."
        return ModelEvaluation(
            entry=entry,
            installed=installed,
            active=active,
            compatible=(tier != "incompatible"),
            runtime_ready=runtime_ready and installed,
            practicality=tier,
            status_label=status,
            estimated_runtime_memory_gb=est_mem,
            acceleration_used=accel,
            explanation=exp,
            warnings=tuple(warnings),
        )

    if entry.component == "asr":
        vaani_rt = rt_map.get("vaani-1-asr")
        has_pyw = bool(vaani_rt.installed) if vaani_rt else False
        if entry.model_id == "vaani-1-asr":
            installed = bool(vaani_rt and vaani_rt.model_available)
            runtime_ready = bool(vaani_rt and vaani_rt.ready)
            accel = (vaani_rt.supported_acceleration[0] if vaani_rt and vaani_rt.supported_acceleration else "cpu")
            tier = "recommended" if (has_pyw and (hw.memory.total_physical_gb or 8.0) >= 4.0) else "practical"
            if not has_pyw:
                status = "Requires runtime"
                exp = "Vaani-1 ASR requires pywhispercpp for local Indian English, Hindi, and Hinglish speech recognition."
            elif not installed:
                status = "Available for future download"
                exp = f"Vaani-1 GGML weights not yet present locally (compatible via {accel})."
            else:
                status = "Active" if active else "Recommended"
                exp = f"Vaani-1 preserves English, Hindi, and Hinglish recognition locally via {accel}."
        else:
            installed = False
            runtime_ready = has_pyw
            accel = "cpu"
            tier = "practical"
            status = "Compatible with limitations"
            exp = "English-only fallback; loses Hindi and Hinglish speech accuracy compared to Vaani-1."
        return ModelEvaluation(
            entry=entry,
            installed=installed,
            active=active,
            compatible=True,
            runtime_ready=runtime_ready,
            practicality=tier,
            status_label=status,
            estimated_runtime_memory_gb=round(entry.weight_size_gb + 0.35, 2),
            acceleration_used=accel,
            explanation=exp,
            warnings=tuple(entry.restrictions),
        )

    if entry.component == "tts":
        rt = rt_map.get(entry.model_id)
        installed = bool(rt and rt.model_available)
        runtime_ready = bool(rt and rt.ready)
        accel = (rt.supported_acceleration[0] if rt and rt.supported_acceleration else (entry.supported_accelerations[0]))
        if hw.os_info.os_family == "macos" and hw.os_info.os_architecture == "arm64":
            tier = "recommended" if entry.model_id in ("qwen3-tts-mlx", "chatterbox-mlx", "kokoro-82m") else "practical"
        else:
            tier = "recommended" if entry.model_id == "kokoro-82m" else "practical"
        if perf_mode == "fast" and entry.model_id == "kokoro-82m":
            tier = "recommended"
        if not runtime_ready:
            status = "Requires runtime" if not (rt and rt.installed) else "Available for future download"
            exp = rt.detail if rt else "TTS runtime not installed."
        else:
            status = "Active" if active else ("Recommended" if tier == "recommended" else "Installed")
            exp = rt.detail if rt else "Ready locally."
        return ModelEvaluation(
            entry=entry,
            installed=installed,
            active=active,
            compatible=True,
            runtime_ready=runtime_ready,
            practicality=tier,
            status_label=status,
            estimated_runtime_memory_gb=round(entry.weight_size_gb + 0.25, 2),
            acceleration_used=accel,
            explanation=exp,
            warnings=tuple(entry.restrictions),
        )

    if entry.component == "vision":
        installed = hw.ollama_status.reachable and _match_ollama_installed(entry.runtime_name, installed_ollama)
        est_mem = round(entry.weight_size_gb + 0.7, 2)
        tot_ram = hw.memory.total_physical_gb or 8.0
        ded_vram, accel, _ = _choose_effective_vram(hw)
        fits = tot_ram >= entry.min_ram_gb and (ded_vram is None or entry.min_vram_gb is None or ded_vram + 0.5 >= entry.min_vram_gb or tot_ram >= entry.recommended_ram_gb)
        tier = ("recommended" if entry.model_id == "qwen3-vl:4b" else "practical") if fits else "insufficient_resources"
        if not hw.ollama_status.reachable:
            status = "Requires runtime" if fits else "Insufficient resources"
            exp = "Vision model unavailable while Ollama is stopped; local OCR remains available."
        elif not fits:
            status = "Insufficient resources"
            exp = f"Requires ~{entry.min_ram_gb} GB RAM; OCR-only visual mode remains active."
        elif not installed:
            status = "Available for future download"
            exp = f"On-demand visual model (~{est_mem} GB via {accel}); OCR handles plain text first."
        else:
            status = "Active" if active else ("Recommended" if tier == "recommended" else "Installed")
            exp = f"Loaded on demand via {accel} (~{est_mem} GB); OCR runs first for text extraction."
        return ModelEvaluation(
            entry=entry,
            installed=installed,
            active=active,
            compatible=True,
            runtime_ready=hw.ollama_status.reachable and installed,
            practicality=tier,
            status_label=status,
            estimated_runtime_memory_gb=est_mem,
            acceleration_used=accel or "cpu",
            explanation=exp,
        )

    # embeddings
    installed = hw.ollama_status.reachable and _match_ollama_installed(entry.runtime_name, installed_ollama)
    idx_models = (embedding_index or {}).get("models") or []
    mismatch = any(str(m.get("model", "")).split(":")[0] != entry.model_id.split(":")[0] for m in idx_models)
    if mismatch and idx_models:
        warnings.append("Switching embedding model requires re-indexing existing permanent memories.")
    tier = "recommended" if (hw.memory.total_physical_gb or 8.0) >= entry.min_ram_gb else "practical"
    if not hw.ollama_status.reachable:
        status = "Requires runtime"
        exp = "Local Ollama offline; offline deterministic hash embedding fallback preserves memory access."
    elif not installed:
        status = "Available for future download"
        exp = "Compatible semantic embedding model (~0.27 GB, 768 dims)."
    else:
        status = "Active" if active else "Recommended"
        exp = f"Preserves existing vector index compatibility ({entry.embedding_dim or 768} dimensions)."
    return ModelEvaluation(
        entry=entry,
        installed=installed,
        active=active,
        compatible=True,
        runtime_ready=hw.ollama_status.reachable and installed,
        practicality=tier,
        status_label=status,
        estimated_runtime_memory_gb=round(entry.weight_size_gb + 0.15, 2),
        acceleration_used="cpu",
        explanation=exp,
        warnings=tuple(warnings),
    )


def compute_concurrent_budget(
    *,
    hw: UnifiedHardwareProfile,
    llm_eval: Optional[ModelEvaluation],
    asr_eval: Optional[ModelEvaluation],
    tts_eval: Optional[ModelEvaluation],
    vision_eval: Optional[ModelEvaluation],
) -> WorkloadBudgetBreakdown:
    """Compute realistic peak concurrent memory budget without double-counting unified/shared/swap."""
    os_app = hw.resource_estimate.os_reserve_gb + hw.resource_estimate.desktop_rendering_reserve_gb
    llm_mem = llm_eval.entry.weight_size_gb if llm_eval else 0.0
    kv_mem = round((llm_eval.entry.kv_cache_per_8k_gb * (llm_eval.entry.recommended_num_ctx / 8192.0)), 2) if llm_eval else 0.8
    asr_tts_mem = round(
        (asr_eval.entry.weight_size_gb * 0.8 if asr_eval else 0.0)
        + (tts_eval.entry.weight_size_gb if (tts_eval and tts_eval.entry.resident_by_default) else 0.3),
        2,
    )
    peak_on_demand = round(
        max(
            vision_eval.entry.weight_size_gb if vision_eval else 0.0,
            0.35,  # embedding / temp inference scratch buffer
        ),
        2,
    )
    safety = 1.2
    peak_total = round(os_app + llm_mem + kv_mem + asr_tts_mem + peak_on_demand + safety, 2)
    tot_ram = hw.memory.total_physical_gb
    fits_ram = True if tot_ram is None else (peak_total <= tot_ram + 0.5)
    ded_vram = hw.resource_estimate.dedicated_vram_gb
    fits_vram = None if ded_vram is None else ((llm_mem + kv_mem + 0.4) <= ded_vram + 0.2)

    pool_desc = (
        f"unified pool ({tot_ram} GB)"
        if hw.memory.unified_memory
        else (f"RAM ({tot_ram} GB) + discrete VRAM ({ded_vram} GB)" if ded_vram else f"RAM ({tot_ram} GB)")
    )
    return WorkloadBudgetBreakdown(
        resident_os_and_app_gb=round(os_app, 2),
        resident_llm_gb=round(llm_mem, 2),
        resident_asr_tts_gb=asr_tts_mem,
        peak_on_demand_vision_embed_gb=peak_on_demand,
        kv_cache_overhead_gb=kv_mem,
        safety_headroom_gb=safety,
        estimated_peak_total_gb=peak_total,
        fits_unified_or_system_ram=fits_ram,
        fits_dedicated_vram=fits_vram,
        explanation=f"Estimated peak concurrent footprint {peak_total} GB within {pool_desc}.",
    )


def inspect_embedding_compatibility(
    *,
    configured_model: str,
    catalog: ModelCatalog,
    embedding_index: Optional[Dict[str, Any]],
) -> EmbeddingCompatibilityReport:
    idx = embedding_index or {"total_vectors": 0, "models": []}
    total_vecs = int(idx.get("total_vectors", 0) or 0)
    models = tuple(idx.get("models") or ())
    entry = catalog.get(configured_model)
    cfg_dim = int(entry.embedding_dim or 768) if entry else 768

    if total_vecs == 0 or not models:
        return EmbeddingCompatibilityReport(
            configured_model=configured_model,
            configured_dim=cfg_dim,
            index_total_vectors=total_vecs,
            index_models=models,
            compatible_without_migration=True,
            migration_required=False,
            message=f"Embedding model '{configured_model}' ({cfg_dim}D) is ready for local semantic memory.",
        )

    base_cfg = configured_model.split("ollama:", 1)[-1].split(":", 1)[0].lower()
    primary_stored = [
        m for m in models
        if str(m.get("model", "")).lower() != "offline-hash-fallback"
    ]
    mismatch = any(
        str(m.get("model", "")).split("ollama:", 1)[-1].split(":", 1)[0].lower() != base_cfg
        or int(m.get("dim", cfg_dim)) != cfg_dim
        for m in primary_stored
    )
    return EmbeddingCompatibilityReport(
        configured_model=configured_model,
        configured_dim=cfg_dim,
        index_total_vectors=total_vecs,
        index_models=models,
        compatible_without_migration=not mismatch,
        migration_required=mismatch,
        message=(
            f"Compatible with all {total_vecs} stored memory vector(s) ({cfg_dim}D)."
            if not mismatch
            else f"Stored {total_vecs} memory vector(s) use another embedding model/dimension; automatic switching is blocked to prevent invalidating memories."
        ),
    )


class AdaptiveModelSelector:
    """Hardware-aware recommender and safe configuration lifecycle manager (Phase 12.7)."""

    def __init__(
        self,
        catalog: Optional[ModelCatalog] = None,
        *,
        switch_cooldown_seconds: float = 30.0,
        failure_cooldown_seconds: float = 120.0,
    ) -> None:
        self.catalog = catalog or ModelCatalog()
        self._lock = threading.Lock()
        self._switch_cooldown_s = max(0.0, float(switch_cooldown_seconds))
        self._failure_cooldown_s = max(0.0, float(failure_cooldown_seconds))
        self._last_applied_at: float = 0.0
        self._failed_models_until: Dict[str, float] = {}
        self._last_working_config: Optional[Dict[str, Any]] = None

    def mark_model_load_failed(self, model_id: str) -> None:
        with self._lock:
            self._failed_models_until[model_id] = time.monotonic() + self._failure_cooldown_s

    def _is_in_failure_cooldown(self, model_id: str) -> bool:
        with self._lock:
            until = self._failed_models_until.get(model_id, 0.0)
            return time.monotonic() < until

    @staticmethod
    def _rank_llm_candidates(
        evals: Sequence[ModelEvaluation],
        perf_mode: PerformanceProfileMode,
    ) -> List[ModelEvaluation]:
        tier_rank = {
            "recommended": 0,
            "practical": 1,
            "loadable_slow": 2,
            "insufficient_resources": 3,
            "incompatible": 4,
        }

        def _score(ev: ModelEvaluation) -> Tuple[int, float]:
            base = tier_rank.get(ev.practicality, 5)
            # In fast mode prefer smaller practical models; in maximum_intelligence prefer larger practical models
            size = ev.entry.weight_size_gb
            if perf_mode == "fast":
                tie = size
            elif perf_mode == "maximum_intelligence":
                tie = -size
            else:
                # balanced favors 4B-8B sweet spot
                tie = abs(size - 5.2)
            return (base, tie)

        return sorted(evals, key=_score)

    def recommend(
        self,
        *,
        hw: UnifiedHardwareProfile,
        performance_mode: PerformanceProfileMode = "balanced",
        selection_mode: SelectionMode = "manual",
        current_config: Optional[Dict[str, Optional[str]]] = None,
        embedding_index: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate hardware-aware, non-destructive model recommendations + setup plan."""
        cfg = dict(
            current_config
            or {
                "llm": hw.ollama_status.configured_model or "qwen3:8b",
                "asr": "vaani-1-asr",
                "tts": "qwen3-tts" if (hw.os_info.os_family == "macos" and hw.os_info.os_architecture == "arm64") else "kokoro",
                "vision": hw.ollama_status.vision_model or "qwen3-vl:4b",
                "embeddings": "nomic-embed-text",
            }
        )

        # Dynamically include any custom user-pulled Ollama tags not in default catalog
        existing_ids = {e.runtime_name.lower() for e in self.catalog.all_entries()}
        dynamic_custom: List[ModelCatalogEntry] = []
        for tag in hw.ollama_status.installed_models:
            tl = tag.strip().lower()
            if tl and tl not in existing_ids and tl.split(":")[0] not in {e.split(":")[0] for e in existing_ids if ":" not in e}:
                is_vis = any(k in tl for k in ("vl", "vision", "llava"))
                is_emb = "embed" in tl
                comp: ComponentKind = "vision" if is_vis else ("embeddings" if is_emb else "llm")
                dynamic_custom.append(
                    ModelCatalogEntry(
                        model_id=tag,
                        runtime_name=tag,
                        component=comp,
                        family=tag.split(":")[0],
                        provider="ollama",
                        supported_os=("macos", "windows", "linux"),
                        supported_arch=("arm64", "x64"),
                        supported_accelerations=("apple_metal", "nvidia_cuda", "directml", "amd_rocm", "cpu"),
                        supported_languages=("en", "multilingual"),
                        quantization="Custom",
                        weight_size_gb=4.5,
                        min_ram_gb=8.0,
                        recommended_ram_gb=12.0,
                        metadata_basis="custom_ollama_tag",
                    )
                )

        all_evals: Dict[ComponentKind, List[ModelEvaluation]] = {
            "llm": [],
            "asr": [],
            "tts": [],
            "vision": [],
            "embeddings": [],
        }
        for entry in (*self.catalog.all_entries(), *dynamic_custom):
            ev = evaluate_catalog_entry(
                entry,
                hw=hw,
                perf_mode=performance_mode,
                current_config=cfg,
                embedding_index=embedding_index,
            )
            all_evals[entry.component].append(ev)

        # Pick ideal hardware-aware model vs best currently installed/ready model per component
        llm_ranked = self._rank_llm_candidates(all_evals["llm"], performance_mode)
        ideal_llm = next((e for e in llm_ranked if not self._is_in_failure_cooldown(e.entry.model_id) and e.practicality in ("recommended", "practical", "loadable_slow")), llm_ranked[0])
        installed_llm = next(
            (e for e in llm_ranked if e.installed and not self._is_in_failure_cooldown(e.entry.model_id) and e.practicality in ("recommended", "practical", "loadable_slow")),
            None,
        )

        # ASR: Always prefer Vaani-1 wherever compatible; fall back to English-only only when incompatible/unready
        vaani_ev = next((e for e in all_evals["asr"] if e.entry.model_id == "vaani-1-asr"), all_evals["asr"][0])
        ideal_asr = vaani_ev
        installed_asr = vaani_ev if vaani_ev.runtime_ready else next((e for e in all_evals["asr"] if e.runtime_ready), None)

        # TTS: Qwen3/Chatterbox on Apple Silicon (unless fast mode favors Kokoro), Kokoro primary portable elsewhere, native fallback last
        tts_order = (
            ("kokoro-82m", "qwen3-tts-mlx", "chatterbox-mlx", "macos-say")
            if (hw.os_info.os_family == "macos" and performance_mode == "fast")
            else ("qwen3-tts-mlx", "kokoro-82m", "chatterbox-mlx", "macos-say", "windows-sapi")
        )
        tts_by_id = {e.entry.model_id: e for e in all_evals["tts"]}
        ideal_tts = next((tts_by_id[k] for k in tts_order if k in tts_by_id and tts_by_id[k].compatible), all_evals["tts"][0])
        installed_tts = next((tts_by_id[k] for k in tts_order if k in tts_by_id and tts_by_id[k].runtime_ready), None)

        # Vision: preserve qwen3-vl:4b where resources allow, degrade gracefully to OCR-only
        vis_ranked = sorted(all_evals["vision"], key=lambda e: (0 if e.practicality == "recommended" else (1 if e.practicality == "practical" else 2), e.entry.weight_size_gb))
        ideal_vis = next((e for e in vis_ranked if e.practicality in ("recommended", "practical")), vis_ranked[0])
        installed_vis = next((e for e in vis_ranked if e.installed and e.practicality in ("recommended", "practical")), None)

        # Embeddings: always preserve configured index compatibility
        emb_report = inspect_embedding_compatibility(
            configured_model=cfg.get("embeddings") or "nomic-embed-text",
            catalog=self.catalog,
            embedding_index=embedding_index,
        )
        emb_eval = all_evals["embeddings"][0]
        installed_emb = emb_eval if emb_eval.installed else None

        active_llm_eval = next((e for e in all_evals["llm"] if e.active), installed_llm or ideal_llm)
        rec_llm_for_budget = installed_llm or ideal_llm
        budget = compute_concurrent_budget(
            hw=hw,
            llm_eval=rec_llm_for_budget,
            asr_eval=installed_asr or ideal_asr,
            tts_eval=installed_tts or ideal_tts,
            vision_eval=installed_vis or ideal_vis,
        )

        # Missing / setup preparation (Phase 13 handoff, zero downloads performed here)
        missing_models: List[Dict[str, Any]] = []
        optional_alts: List[Dict[str, Any]] = []
        req_runtimes: List[str] = []
        dl_gb = 0.0
        if not hw.ollama_status.reachable:
            req_runtimes.append("ollama")
        for target_ev in (ideal_llm, ideal_asr, ideal_tts, ideal_vis, emb_eval):
            if target_ev.compatible and not target_ev.installed and target_ev.entry.weight_size_gb > 0:
                missing_models.append(target_ev.to_dict())
                dl_gb += target_ev.entry.weight_size_gb
            for dep in target_ev.entry.required_dependencies:
                if dep not in req_runtimes:
                    req_runtimes.append(dep)
        for ev in llm_ranked[1:3]:
            if ev.entry.model_id != ideal_llm.entry.model_id and ev.practicality in ("recommended", "practical"):
                optional_alts.append(ev.to_dict())

        # Storage verification against model volume
        mod_vol = next((v for v in hw.storage.volumes if v.role == "models"), hw.storage.volumes[0] if hw.storage.volumes else None)
        avail_storage = mod_vol.available_gb if mod_vol else hw.storage.primary_available_gb
        # Extraction/temp headroom (~1.4x download weights + 3 GB safety)
        needed_storage_gb = round(dl_gb * 1.4 + (3.0 if dl_gb > 0 else 0.0), 2)
        setup_actions: List[str] = []
        limitations = list(hw.limitations)
        if not hw.ollama_status.reachable:
            setup_actions.append("Start or install local Ollama runtime.")
        for m in missing_models:
            setup_actions.append(f"Optional future pull/setup: {m['runtime_name']} (~{m['weight_size_gb']} GB).")
        if avail_storage is not None and dl_gb > 0 and avail_storage < needed_storage_gb:
            limitations.append(f"Insufficient storage on model volume ({avail_storage} GB free, needs ~{needed_storage_gb} GB).")

        _, accel_label, _ = _choose_effective_vram(hw)
        setup_rec = SetupRecommendation(
            recommended_installed_config={
                "llm": installed_llm.entry.runtime_name if installed_llm else None,
                "asr": installed_asr.entry.runtime_name if installed_asr else None,
                "tts": installed_tts.entry.model_id if installed_tts else None,
                "vision": installed_vis.entry.runtime_name if installed_vis else None,
                "embeddings": installed_emb.entry.runtime_name if installed_emb else None,
            },
            recommended_missing_models=tuple(missing_models),
            optional_alternative_models=tuple(optional_alts),
            required_runtimes=tuple(req_runtimes),
            estimated_download_gb=round(dl_gb, 2),
            estimated_install_storage_gb=needed_storage_gb,
            estimated_runtime_memory_gb=budget.estimated_peak_total_gb,
            recommended_acceleration=accel_label or "cpu",
            setup_actions=tuple(setup_actions),
            limitations=tuple(limitations),
        )

        # Preserve user's existing selection in manual mode
        preserve_existing = (selection_mode == "manual")
        applied_or_suggested = (
            cfg
            if preserve_existing
            else {
                "llm": installed_llm.entry.runtime_name if installed_llm else cfg["llm"],
                "asr": installed_asr.entry.runtime_name if installed_asr else cfg["asr"],
                "tts": installed_tts.entry.model_id if installed_tts else cfg["tts"],
                "vision": installed_vis.entry.runtime_name if installed_vis else cfg["vision"],
                "embeddings": cfg["embeddings"],  # never silently switch embedding index
            }
        )

        return {
            "selection_mode": selection_mode,
            "performance_profile": performance_mode,
            "preserves_existing_configuration": preserve_existing,
            "current_configuration": cfg,
            "recommended_configuration": {
                "llm": ideal_llm.entry.runtime_name,
                "asr": ideal_asr.entry.runtime_name,
                "tts": ideal_tts.entry.model_id,
                "vision": ideal_vis.entry.runtime_name,
                "embeddings": emb_eval.entry.runtime_name,
            },
            "effective_configuration": applied_or_suggested,
            "active_llm_status": active_llm_eval.to_dict(),
            "recommended_llm_status": ideal_llm.to_dict(),
            "components": {
                k: [item.to_dict() for item in items]
                for k, items in all_evals.items()
            },
            "memory_budget": budget.to_dict(),
            "embedding_compatibility": emb_report.to_dict(),
            "setup_recommendation": setup_rec.to_dict(),
            "limitations": limitations,
        }

    def validate_and_prepare_apply(
        self,
        *,
        requested: Dict[str, Any],
        hw: UnifiedHardwareProfile,
        current_snapshot: Dict[str, Any],
        embedding_index: Optional[Dict[str, Any]] = None,
        allow_cooldown_bypass: bool = True,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate requested model changes before touching runtime; prevent unsafe or incompatible switches."""
        now = time.monotonic()
        with self._lock:
            if not allow_cooldown_bypass and (now - self._last_applied_at) < self._switch_cooldown_s:
                return False, "Recent model configuration change is in stability cooldown; keeping current setup.", {}

        llm_target = str(requested.get("active_model") or current_snapshot.get("active_model") or "qwen3:8b").strip()
        vis_target = str(requested.get("vision_model") or current_snapshot.get("vision_model") or "qwen3-vl:4b").strip()
        emb_target = str(requested.get("embedding_model") or current_snapshot.get("embedding_model") or "nomic-embed-text").strip()
        perf_mode: PerformanceProfileMode = requested.get("performance_profile") or current_snapshot.get("performance_profile") or "balanced"
        sel_mode: SelectionMode = requested.get("selection_mode") or current_snapshot.get("selection_mode") or "manual"

        # Embedding safety check: block silent switch if existing vector index would break
        cur_emb = str(current_snapshot.get("embedding_model") or "nomic-embed-text")
        if emb_target.split(":")[0].lower() != cur_emb.split(":")[0].lower():
            rep = inspect_embedding_compatibility(
                configured_model=emb_target,
                catalog=self.catalog,
                embedding_index=embedding_index,
            )
            if rep.migration_required:
                return False, rep.message, {}

        # Validate LLM against hardware & install status
        llm_entry = self.catalog.get(llm_target)
        if llm_entry is not None:
            ev = evaluate_catalog_entry(
                llm_entry,
                hw=hw,
                perf_mode=perf_mode,
                current_config={"llm": llm_target},
                embedding_index=embedding_index,
            )
            if not ev.compatible:
                return False, ev.explanation, {}
            if ev.practicality == "insufficient_resources":
                return False, f"Blocked incompatible/unsafe LLM selection '{llm_target}': {ev.explanation}", {}
            if hw.ollama_status.reachable and not ev.installed:
                return False, f"Model '{llm_target}' is not installed in local Ollama (no automatic downloads enabled).", {}
        elif hw.ollama_status.reachable and not _match_ollama_installed(llm_target, hw.ollama_status.installed_models):
            return False, f"Model '{llm_target}' is not installed in local Ollama.", {}

        # Validate Vision model if explicitly changed
        if vis_target != current_snapshot.get("vision_model"):
            vis_entry = self.catalog.get(vis_target)
            if vis_entry is not None:
                vev = evaluate_catalog_entry(
                    vis_entry,
                    hw=hw,
                    perf_mode=perf_mode,
                    current_config={"vision": vis_target},
                )
                if not vev.compatible:
                    return False, vev.explanation, {}

        with self._lock:
            self._last_working_config = dict(current_snapshot)
            self._last_applied_at = now

        next_cfg = {
            "active_model": llm_target,
            "vision_model": vis_target,
            "embedding_model": emb_target,
            "performance_profile": perf_mode,
            "selection_mode": sel_mode,
            "last_working_config": dict(current_snapshot),
        }
        return True, "Configuration validated cleanly.", next_cfg


_DEFAULT_MODEL_SELECTOR = AdaptiveModelSelector()


def get_model_selector() -> AdaptiveModelSelector:
    return _DEFAULT_MODEL_SELECTOR
