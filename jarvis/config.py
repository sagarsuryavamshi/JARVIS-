"""Configuration settings for J.A.R.V.I.S. Phase 1.

Defaults are tuned for macOS Apple Silicon with 16 GB unified memory running
Qwen3:8b (Q4_K_M, ~5.2 GB weights) via local Ollama.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Union

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from jarvis.platform.paths import ensure_standalone_layout, is_standalone_runtime, resolve_app_paths


class Settings(BaseSettings):
    """Application settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="JARVIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    identity_config_path: str = "config/identity.json"
    personalities_config_path: str = "config/personalities.json"

    # Local Ollama API
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen3:8b"
    ollama_timeout_seconds: float = Field(default=120.0, gt=0.0)
    ollama_keep_alive: str = "10m"

    # Model generation & 16 GB unified memory parameters
    ollama_num_ctx: int = Field(default=8192, ge=1024, le=40960)
    ollama_num_predict: int = Field(default=1024, ge=64, le=8192)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    top_k: int = Field(default=40, ge=1, le=200)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    think: bool = False
    adaptive_thinking: bool = True
    response_timings: bool = False

    # Conversation context & session limits
    max_history_tokens: int = Field(default=6000, ge=512, le=32768)
    max_history_messages: int = Field(default=40, ge=2, le=200)
    session_ttl_seconds: int = Field(default=3600, ge=60)
    max_sessions: int = Field(default=50, ge=1, le=1000)

    # Phase 2: Local Voice Interaction (16 GB unified memory optimized)
    whisper_model: str = "vaani-1-asr"
    whisper_models_dir: str = "models/whisper"
    whisper_threads: int = Field(default=4, ge=1, le=16)
    whisper_initial_prompt: str = (
        "JARVIS, FRIDAY, Hey Jarvis, Hey Friday, Bluetooth, Wi-Fi, "
        "Spotify, Google Chrome, YouTube, chalu karo, band karo."
    )

    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx"
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin"
    kokoro_voice_override: Optional[str] = None
    tts_fallback_macos_voice: str = "Daniel"

    # Phase 9.12: Natural & Expressive Local TTS Engines
    tts_engine: str = "auto"  # auto | qwen3-tts | chatterbox | kokoro | macos
    tts_performance_mode: str = "balanced"  # balanced | max_quality | low_latency | low_memory
    tts_expression_intensity: float = Field(default=0.55, ge=0.0, le=1.0)
    tts_natural_expressions: bool = True
    tts_auto_language: bool = True
    qwen3_tts_model_path: str = "models/tts/qwen3-tts-0.6b-customvoice-8bit"
    chatterbox_model_path: str = "models/tts/chatterbox-multilingual-v3-8bit"
    tts_worker_python: str = ".venv-tts/bin/python"
    tts_idle_unload_seconds: float = Field(default=180.0, ge=15.0, le=3600.0)
    tts_refs_dir: str = "data/tts_refs"

    silero_vad_model_path: str = "models/vad/silero_vad.onnx"
    vad_threshold: float = Field(default=0.5, ge=0.05, le=0.95)
    silence_duration_ms: int = Field(default=900, ge=200, le=5000)
    min_speech_duration_ms: int = Field(default=250, ge=50, le=2000)
    pre_speech_buffer_ms: int = Field(default=300, ge=0, le=1500)
    max_utterance_seconds: float = Field(default=30.0, ge=3.0, le=120.0)

    voice_sample_rate: int = Field(default=16000)
    voice_chunk_samples: int = Field(default=512)
    mic_device: Optional[Union[int, str]] = None
    output_device: Optional[Union[int, str]] = None
    auto_fallback_device: bool = False

    allow_interruption: bool = True
    enable_shift_interrupt: bool = True
    interruption_vad_threshold: float = Field(default=0.72, ge=0.1, le=0.99)
    interruption_rms_threshold: float = Field(default=0.05, ge=0.001, le=1.0)
    interruption_consecutive_frames: int = Field(default=5, ge=2, le=30)
    post_speech_echo_guard_ms: int = Field(default=350, ge=0, le=2000)

    # Phase 3: Wake-Word Detection & Standby Operation
    kws_model_dir: str = "models/kws/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
    kws_keywords_score: float = Field(default=2.2, ge=0.1, le=5.0)
    kws_keywords_threshold: float = Field(default=0.12, ge=0.01, le=1.0)
    kws_num_threads: int = Field(default=2, ge=1, le=8)
    wake_cooldown_seconds: float = Field(default=2.0, ge=0.5, le=10.0)
    standby_timeout_seconds: float = Field(default=120.0, ge=5.0, le=1800.0)
    hands_free_mode: bool = False
    standby_cue_enabled: bool = True
    play_activation_chime: bool = True
    speak_wake_greeting: bool = True

    # Phase 3.5: Speaker Verification & Acoustic Intelligence
    speaker_model_path: str = "models/speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx"
    speaker_profile_path: str = "data/speaker_profile.json"
    speaker_similarity_threshold: float = Field(default=0.52, ge=0.2, le=0.95)
    speaker_uncertain_margin: float = Field(default=0.05, ge=0.0, le=0.3)
    speaker_overlap_threshold: float = Field(default=0.25, ge=0.1, le=0.9)
    speaker_num_threads: int = Field(default=2, ge=1, le=8)
    owner_only_mode: bool = True
    guest_mode: bool = False
    strict_enrolled_only: bool = False
    enable_noise_suppression: bool = True
    enable_echo_cancellation: bool = True

    # Phase 5: Permanent Memory & Personal Intelligence
    memory_enabled: bool = True
    memory_db_path: str = "data/memory.db"
    memory_embedding_model: str = "nomic-embed-text"
    memory_auto_extract: bool = True
    memory_max_retrieved: int = Field(default=6, ge=1, le=20)
    memory_min_relevance: float = Field(default=0.35, ge=0.0, le=1.0)
    memory_dedup_threshold: float = Field(default=0.90, ge=0.5, le=0.99)
    memory_summarize_after_messages: int = Field(default=16, ge=6, le=100)

    # Phase 6 / 11.1: Autonomous Agent & Advanced Task Planning
    autonomy_mode: Literal["assisted", "intelligent", "autonomous"] = "intelligent"
    agent_db_path: str = "data/agent_tasks.db"
    agent_max_steps: int = Field(default=10, ge=1, le=20)
    agent_max_tool_calls: int = Field(default=14, ge=1, le=30)
    agent_max_replans: int = Field(default=2, ge=0, le=5)
    agent_max_plan_repairs: int = Field(default=1, ge=0, le=3)
    agent_max_concurrent_readonly: int = Field(default=3, ge=1, le=6)
    agent_max_context_chars: int = Field(default=12000, ge=2000, le=40000)
    agent_step_timeout_seconds: float = Field(default=35.0, ge=5.0, le=180.0)
    agent_max_step_retries: int = Field(default=1, ge=0, le=3)

    # Phase 7: Computer Vision, Screen Awareness & Visual Intelligence
    vision_model: str = "qwen3-vl:4b"
    vision_keep_alive: str = "2m"
    vision_num_ctx: int = Field(default=4096, ge=1024, le=16384)
    vision_num_predict: int = Field(default=512, ge=64, le=2048)
    vision_timeout_seconds: float = Field(default=90.0, gt=0.0)
    vision_max_image_dim: int = Field(default=1280, ge=320, le=2560)
    vision_ocr_confidence_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    vision_change_threshold: float = Field(default=0.03, ge=0.001, le=0.5)
    screen_observation_max_seconds: float = Field(default=120.0, ge=5.0, le=600.0)
    screen_sample_interval_seconds: float = Field(default=2.0, ge=0.5, le=30.0)
    camera_enabled: bool = False
    camera_device_index: int = Field(default=0, ge=0, le=10)
    gesture_enabled: bool = False
    gesture_cursor_enabled: bool = False
    gesture_confidence_threshold: float = Field(default=0.72, ge=0.1, le=0.99)
    gesture_stabilization_frames: int = Field(default=3, ge=1, le=15)
    gesture_cooldown_seconds: float = Field(default=1.2, ge=0.2, le=10.0)
    excluded_sensitive_apps: list[str] = Field(
        default_factory=lambda: [
            "1Password",
            "Passwords",
            "Keychain Access",
            "Bitwarden",
            "KeePassXC",
            "LastPass",
            "Dashlane",
        ]
    )

    # Phase 9.6 / 10.1: Desktop Multi-Conversation Storage, Attachments & Isolated Browser Profile
    conversations_db_path: str = "data/conversations.db"
    attachments_dir: str = "data/attachments"
    desktop_settings_path: str = "data/desktop_settings.json"
    browser_profile_dir: str = "data/browser_profile"
    max_attachment_size_mb: int = Field(default=15, ge=1, le=100)
    max_attachment_text_chars: int = Field(default=14000, ge=1000, le=60000)

    @field_validator("ollama_base_url")
    @classmethod
    def _validate_local_ollama_url(cls, value: str) -> str:
        """Ensure Ollama URL is normalized and strictly local."""
        normalized = value.rstrip("/")
        if not normalized.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]")):
            raise ValueError(
                "JARVIS_OLLAMA_BASE_URL must point to a local address "
                "(localhost, 127.0.0.1, or [::1]) to guarantee zero external API dependencies."
            )
        return normalized

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        upper = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return upper

    @model_validator(mode="after")
    def _resolve_standalone_paths(self) -> "Settings":
        """When running standalone (`JARVIS_USE_OS_DIRS=1` or bundled Resources), map default relative paths cleanly."""
        if not is_standalone_runtime():
            return self
        paths = resolve_app_paths(bundled_mode=True)
        ensure_standalone_layout(paths)

        def _remap(cur: str, prefix: str, target_root: Path) -> str:
            if cur.startswith(prefix) and not Path(cur).is_absolute():
                return str(target_root / cur[len(prefix) :])
            return cur

        self.identity_config_path = _remap(self.identity_config_path, "config/", paths.config_dir)
        self.personalities_config_path = _remap(self.personalities_config_path, "config/", paths.config_dir)

        for attr in (
            "whisper_models_dir",
            "kokoro_model_path",
            "kokoro_voices_path",
            "silero_vad_model_path",
            "kws_model_dir",
            "speaker_model_path",
            "qwen3_tts_model_path",
            "chatterbox_model_path",
        ):
            setattr(self, attr, _remap(getattr(self, attr), "models/", paths.models_dir))

        for attr in (
            "speaker_profile_path",
            "memory_db_path",
            "agent_db_path",
            "conversations_db_path",
            "attachments_dir",
            "desktop_settings_path",
            "browser_profile_dir",
            "tts_refs_dir",
        ):
            setattr(self, attr, _remap(getattr(self, attr), "data/", paths.data_dir))

        return self

    def ollama_options(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Build the `options` dictionary passed to Ollama's `/api/chat` endpoint."""
        opts: Dict[str, Any] = {
            "num_ctx": self.ollama_num_ctx,
            "num_predict": self.ollama_num_predict,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
        }
        if overrides:
            for key, val in overrides.items():
                if val is not None and key in opts:
                    opts[key] = val
        return opts


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
