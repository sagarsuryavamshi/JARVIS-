"""Centralized, versioned, atomic local preferences store for Phase 9.9."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

logger = logging.getLogger("jarvis.preferences")

SCHEMA_VERSION = 1

HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def _clamp_float(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


class StarlightThemeSettings(BaseModel):
    preset: Literal["off", "minimal", "balanced", "cinematic", "custom"] = "balanced"
    enabled: bool = True
    star_density: float = Field(default=1.0, ge=0.0, le=2.0)
    star_brightness: float = Field(default=1.0, ge=0.1, le=2.0)
    star_size: float = Field(default=1.0, ge=0.4, le=2.2)
    twinkle_intensity: float = Field(default=1.0, ge=0.0, le=2.0)
    movement_speed: float = Field(default=1.0, ge=0.0, le=2.5)
    particle_density: float = Field(default=1.0, ge=0.0, le=2.0)
    ambient_glow: float = Field(default=1.0, ge=0.0, le=2.0)
    cursor_interaction: bool = True
    parallax_intensity: float = Field(default=1.0, ge=0.0, le=2.5)


class GeneralSettings(BaseModel):
    launch_at_login: bool = False
    start_minimized: bool = False
    startup_mode: Literal["remember", "desktop", "floating", "background"] = "desktop"
    last_app_mode: Literal["desktop", "floating", "background"] = "desktop"
    default_personality: Literal["jarvis", "friday"] = "jarvis"
    remember_last_personality: bool = True
    restore_last_conversation: bool = True
    close_behavior: Literal["minimize_to_tray", "quit"] = "quit"
    opening_animation: bool = True
    startup_greeting: bool = True
    personal_chrome_youtube: bool = True
    download_directories: List[str] = Field(default_factory=list)
    max_download_mb: int = Field(default=50, ge=5, le=200)
    display_name: str = Field(default="", max_length=64)


class AppearanceSettings(BaseModel):
    theme: Literal["midnight_black", "warm_ivory", "soft_grey", "winter_charcoal", "system"] = "midnight_black"
    reduced_motion: Literal["auto", "reduced", "full"] = "auto"
    dark_starlight: StarlightThemeSettings = Field(default_factory=StarlightThemeSettings)
    light_starlight: StarlightThemeSettings = Field(
        default_factory=lambda: StarlightThemeSettings(
            preset="minimal",
            enabled=True,
            star_density=0.45,
            star_brightness=0.55,
            star_size=0.85,
            twinkle_intensity=0.5,
            movement_speed=0.65,
            particle_density=0.55,
            ambient_glow=0.65,
            cursor_interaction=True,
            parallax_intensity=0.6,
        )
    )


class OrbColorConfig(BaseModel):
    preset: str = "arctic_blue"
    primary: str = "#071FFF"
    secondary: str = "#06A4FF"
    highlight: str = "#91E0FF"
    energy: str = "#218CFF"
    glow: str = "#38BDF8"
    particle: str = "#6FC9FF"
    brightness: float = Field(default=1.0, ge=0.4, le=1.8)
    saturation: float = Field(default=1.0, ge=0.2, le=1.8)
    glow_intensity: float = Field(default=1.0, ge=0.0, le=2.0)
    aura_intensity: float = Field(default=1.0, ge=0.0, le=2.0)
    transparency: float = Field(default=1.0, ge=0.35, le=1.0)
    color_blend: float = Field(default=0.5, ge=0.0, le=1.0)
    edge_illumination: float = Field(default=1.0, ge=0.2, le=2.0)
    internal_luminosity: float = Field(default=1.0, ge=0.3, le=2.0)


def default_friday_orb_colors() -> OrbColorConfig:
    return OrbColorConfig(
        preset="rose_pink",
        primary="#E80B75",
        secondary="#FF4F85",
        highlight="#FFE0FF",
        energy="#FF6EB5",
        glow="#F472B6",
        particle="#FF9BD4",
    )


class CustomOrbPreset(BaseModel):
    id: str
    name: str
    colors: OrbColorConfig


class OrbAnimationSettings(BaseModel):
    preset: Literal["minimal", "balanced", "dynamic", "custom"] = "balanced"
    orb_size: float = Field(default=1.0, ge=0.7, le=1.35)
    idle_breathing: float = Field(default=1.0, ge=0.0, le=2.0)
    deformation_strength: float = Field(default=1.0, ge=0.2, le=1.8)
    energy_speed: float = Field(default=1.0, ge=0.2, le=2.2)
    floating_movement: float = Field(default=1.0, ge=0.0, le=2.0)
    audio_sensitivity: float = Field(default=1.0, ge=0.2, le=2.2)
    speaking_intensity: float = Field(default=1.0, ge=0.2, le=2.0)
    listening_intensity: float = Field(default=1.0, ge=0.2, le=2.0)
    executing_intensity: float = Field(default=1.0, ge=0.2, le=2.0)
    particle_quantity: float = Field(default=1.0, ge=0.0, le=2.0)
    transition_speed: float = Field(default=1.0, ge=0.4, le=2.0)


class OrbCustomizationSettings(BaseModel):
    jarvis: OrbColorConfig = Field(default_factory=OrbColorConfig)
    friday: OrbColorConfig = Field(default_factory=default_friday_orb_colors)
    animation: OrbAnimationSettings = Field(default_factory=OrbAnimationSettings)
    custom_presets: List[CustomOrbPreset] = Field(default_factory=list)


class AISettings(BaseModel):
    active_model: str = "qwen3:8b"
    default_model: str = "qwen3:8b"
    selection_mode: Literal["manual", "automatic"] = "manual"
    performance_profile: Literal["fast", "balanced", "maximum_intelligence"] = "balanced"
    vision_model: Optional[str] = None
    embedding_model: Optional[str] = None
    last_working_config: Optional[Dict[str, Any]] = None
    num_ctx: int = Field(default=8192, ge=1024, le=40960)
    temperature: float = Field(default=0.6, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.05, le=1.0)
    num_predict: int = Field(default=1024, ge=64, le=8192)
    response_style: Literal["concise", "balanced", "detailed", "technical", "custom"] = "balanced"
    response_language: Literal["auto", "en", "hi", "hinglish"] = "auto"
    custom_instructions: str = Field(default="", max_length=2000)


class VoiceAudioSettings(BaseModel):
    tts_engine: Literal["auto", "qwen3-tts", "chatterbox", "kokoro", "macos", "windows-sapi"] = "auto"
    performance_mode: Literal["balanced", "max_quality", "low_latency", "low_memory"] = "balanced"
    expression_intensity: float = Field(default=0.55, ge=0.0, le=1.0)
    natural_expressions: bool = True
    auto_language_detection: bool = True
    jarvis_voice: str = "bm_george"
    jarvis_speed: float = Field(default=1.0, ge=0.6, le=1.8)
    jarvis_volume: float = Field(default=1.0, ge=0.0, le=1.0)
    friday_voice: str = "af_heart"
    friday_speed: float = Field(default=1.0, ge=0.6, le=1.8)
    friday_volume: float = Field(default=1.0, ge=0.0, le=1.0)
    output_device: Optional[str] = None
    auto_fallback_device: bool = False
    auto_speak_replies: bool = False
    speak_typed_replies: bool = False
    startup_greeting_text: str = Field(default="", max_length=200)


class MicWakeWordSettings(BaseModel):
    input_device: Optional[str] = None
    auto_fallback_device: bool = False
    vad_threshold: float = Field(default=0.5, ge=0.1, le=0.95)
    noise_suppression: bool = True
    echo_cancellation: bool = True
    wake_word_enabled: bool = True
    kws_threshold: float = Field(default=0.12, ge=0.02, le=0.8)
    shift_interrupt_enabled: bool = True
    owner_only_mode: bool = True
    guest_mode: bool = False


class FloatingAssistantSettings(BaseModel):
    enabled: bool = True
    orb_size: Literal["small", "medium", "large", "xlarge"] = "medium"
    orb_opacity: float = Field(default=1.0, ge=0.45, le=1.0)
    always_on_top: bool = True
    position_locked: bool = False
    edge_snap: bool = True
    remember_position: bool = True
    auto_hide_fullscreen: bool = False
    response_bubbles_enabled: bool = True
    response_bubble_seconds: float = Field(default=9.0, ge=3.0, le=30.0)
    quick_chat_scale: Literal["compact", "standard", "large"] = "standard"
    exclude_from_capture: bool = True


class ChatSettings(BaseModel):
    default_mode: Literal["immersive", "chat"] = "immersive"
    font_size: Literal["sm", "md", "lg"] = "md"
    message_spacing: Literal["compact", "comfortable", "spacious"] = "comfortable"
    conversation_width: Literal["narrow", "medium", "wide"] = "medium"
    show_timestamps: bool = False
    auto_scroll: bool = True
    auto_titles: bool = True
    syntax_highlighting: bool = True
    code_line_wrap: bool = False
    enter_to_send: bool = True
    restore_drafts: bool = True
    temporary_default: bool = False


class PrivacySecuritySettings(BaseModel):
    memory_enabled: bool = True
    memory_auto_extract: bool = True
    conversation_retention_days: int = Field(default=0, ge=0, le=3650)
    task_retention_days: int = Field(default=30, ge=0, le=3650)
    autonomy_mode: Literal["assisted", "intelligent", "autonomous"] = "intelligent"
    voice_enabled: bool = True
    camera_enabled: bool = True
    screen_understanding_enabled: bool = True
    browser_integration_enabled: bool = True
    clipboard_enabled: bool = False
    authorized_folders: List[Dict[str, str]] = Field(default_factory=list)
    denied_prompt_acknowledged: Dict[str, str] = Field(default_factory=dict)


class VisionSettings(BaseModel):
    default_camera: int = Field(default=0, ge=0, le=10)
    default_display: int = Field(default=0, ge=0, le=8)
    auto_fallback_camera: bool = False
    camera_resolution: Literal["480p", "720p", "1080p"] = "720p"
    mirror_preview: bool = True
    analysis_quality: Literal["fast", "balanced", "high"] = "balanced"
    ocr_threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    exclude_overlay_from_captures: bool = True
    camera_indicator: bool = True
    transient_screenshots_only: bool = True


DEFAULT_SHORTCUTS: Dict[str, str] = {
    "toggle_floating": "Alt+KeyJ",
    "open_desktop": "Alt+Shift+KeyJ",
    "toggle_mic": "Alt+KeyM",
    "new_chat": "Meta+KeyN",
    "search_conversations": "Meta+KeyK",
    "open_settings": "Meta+Comma",
    "open_memory": "Meta+Shift+KeyM",
    "capture_screenshot": "Alt+Shift+KeyS",
    "switch_personality": "Alt+Shift+KeyP",
    "hide_assistant": "Alt+KeyH",
}


class ShortcutsSettings(BaseModel):
    bindings: Dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_SHORTCUTS))


class PerformanceSettings(BaseModel):
    profile: Literal["maximum", "balanced", "battery", "custom"] = "balanced"
    graphics_quality: Literal["high", "medium", "low"] = "high"
    max_fps: int = Field(default=60, ge=20, le=120)
    idle_fps: int = Field(default=30, ge=10, le=60)
    resolution_scale: float = Field(default=1.0, ge=0.5, le=1.5)
    particle_density: float = Field(default=1.0, ge=0.0, le=1.5)
    shader_quality: Literal["high", "standard"] = "high"
    pause_when_hidden: bool = True
    gpu_heavy_effects: bool = True


class NotificationsSettings(BaseModel):
    enabled: bool = True
    task_completed: bool = True
    task_failed: bool = True
    permission_required: bool = True
    backend_disconnected: bool = True
    timer_completed: bool = True


class BrowserIntelligenceSettings(BaseModel):
    preferred_browser_source: Literal["auto", "personal_chrome", "managed"] = "auto"
    managed_browser_enabled: bool = True
    http_only_webpage_reading: bool = False
    idle_browser_cleanup_seconds: int = Field(default=300, ge=60, le=3600)
    allow_personal_chrome_tabs: bool = False
    allow_personal_chrome_reading: bool = False
    allow_multi_tab_comparison: bool = True
    max_comparison_tabs: int = Field(default=4, ge=2, le=4)
    allow_browser_screen_analysis: bool = False
    blocked_domains: List[str] = Field(default_factory=list)
    web_search_enabled: bool = True
    preferred_search_provider: Literal["auto", "duckduckgo_lite", "duckduckgo_html", "bing_rss", "bing_news_rss", "wikipedia", "playwright_ddg"] = "auto"
    search_cache_enabled: bool = True
    default_research_mode: Literal["quick", "standard", "detailed"] = "standard"
    research_max_sources: int = Field(default=5, ge=2, le=5)
    research_reports_dir: str = Field(default="", max_length=500)
    downloads_enabled: bool = True
    default_download_dir: str = Field(default="", max_length=500)
    allowed_download_formats: List[str] = Field(
        default_factory=lambda: [".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md", ".json", ".png", ".jpg", ".webp"]
    )
    confirm_before_download: bool = False
    diagnostics_enabled: bool = True
    diagnostics_retention_days: int = Field(default=14, ge=1, le=90)

    @field_validator("allowed_download_formats", mode="before")
    @classmethod
    def _sanitize_download_formats(cls, v: Any) -> List[str]:
        from jarvis.tools.browser_policy import SAFE_DOWNLOAD_EXTENSION_ALLOWLIST

        allow = set(SAFE_DOWNLOAD_EXTENSION_ALLOWLIST)
        if not isinstance(v, list):
            return [".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".md", ".json", ".png", ".jpg", ".webp"]
        out: List[str] = []
        for item in v:
            ext = str(item).strip().lower()
            if not ext.startswith("."):
                ext = f".{ext}"
            if ext in allow and ext not in out:
                out.append(ext)
        return out or [".pdf", ".docx", ".txt"]


class DeveloperSettings(BaseModel):
    debug_mode: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


class AppSettings(BaseModel):
    schema_version: int = SCHEMA_VERSION
    general: GeneralSettings = Field(default_factory=GeneralSettings)
    appearance: AppearanceSettings = Field(default_factory=AppearanceSettings)
    orb: OrbCustomizationSettings = Field(default_factory=OrbCustomizationSettings)
    ai: AISettings = Field(default_factory=AISettings)
    voice: VoiceAudioSettings = Field(default_factory=VoiceAudioSettings)
    mic: MicWakeWordSettings = Field(default_factory=MicWakeWordSettings)
    floating: FloatingAssistantSettings = Field(default_factory=FloatingAssistantSettings)
    chat: ChatSettings = Field(default_factory=ChatSettings)
    privacy: PrivacySecuritySettings = Field(default_factory=PrivacySecuritySettings)
    browser: BrowserIntelligenceSettings = Field(default_factory=BrowserIntelligenceSettings)
    vision: VisionSettings = Field(default_factory=VisionSettings)
    shortcuts: ShortcutsSettings = Field(default_factory=ShortcutsSettings)
    performance: PerformanceSettings = Field(default_factory=PerformanceSettings)
    notifications: NotificationsSettings = Field(default_factory=NotificationsSettings)
    developer: DeveloperSettings = Field(default_factory=DeveloperSettings)


CATEGORY_FIELDS = (
    "general",
    "appearance",
    "orb",
    "ai",
    "voice",
    "mic",
    "floating",
    "chat",
    "privacy",
    "browser",
    "vision",
    "shortcuts",
    "performance",
    "notifications",
    "developer",
)


def _deep_merge(base: Dict[str, Any], patch: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in patch.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


class DesktopSettingsStore:
    """Thread/async-safe atomic JSON preferences store with validation, migration, export & reset."""

    def __init__(self, path: Path | str = "data/desktop_settings.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._existed_before_init = self.path.is_file()
        self._lock = asyncio.Lock()
        self._settings = self._load_or_recover_sync()

    def get(self) -> AppSettings:
        return self._settings

    def as_dict(self) -> Dict[str, Any]:
        return self._settings.model_dump()

    def _load_or_recover_sync(self) -> AppSettings:
        if not self.path.is_file():
            default = AppSettings()
            self._write_atomic_sync(default)
            return default
        try:
            raw_text = self.path.read_text(encoding="utf-8")
            raw_obj = json.loads(raw_text)
            if not isinstance(raw_obj, dict):
                raise ValueError("Settings root must be a JSON object.")
            migrated = self._migrate_dict(raw_obj)
            validated = AppSettings.model_validate(migrated)
            return validated
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Recovering invalid desktop settings (%s): %s", self.path, exc)
            try:
                backup = self.path.with_suffix(f".corrupt.{int(time.time())}.json")
                if self.path.is_file():
                    self.path.replace(backup)
            except OSError:
                pass
            recovered = AppSettings()
            self._write_atomic_sync(recovered)
            return recovered

    @staticmethod
    def _migrate_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Migrate older preference shapes cleanly to current `schema_version` without losing values."""
        defaults = AppSettings().model_dump()
        merged = _deep_merge(defaults, raw)
        merged["schema_version"] = SCHEMA_VERSION
        return merged

    def _write_atomic_sync(self, cfg: AppSettings) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cfg.model_dump(), indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    async def bootstrap_from_runtime(
        self,
        *,
        conv_prefs: Optional[Dict[str, Any]] = None,
        default_model: Optional[str] = None,
        memory_enabled: Optional[bool] = None,
        autonomy_mode: Optional[str] = None,
    ) -> AppSettings:
        """Migrate legacy runtime preferences once on initial creation without clobbering saved settings."""
        async with self._lock:
            if self._existed_before_init:
                return self._settings
            cur = self._settings.model_dump()
            changed = False
            if conv_prefs:
                if "restore_last_conversation" in conv_prefs:
                    cur["general"]["restore_last_conversation"] = bool(conv_prefs["restore_last_conversation"])
                    changed = True
                if "auto_speak_replies" in conv_prefs:
                    cur["voice"]["auto_speak_replies"] = bool(conv_prefs["auto_speak_replies"])
                    changed = True
                if "show_timestamps" in conv_prefs:
                    cur["chat"]["show_timestamps"] = bool(conv_prefs["show_timestamps"])
                    changed = True
            if default_model:
                cur["ai"]["active_model"] = default_model
                cur["ai"]["default_model"] = default_model
                changed = True
            if memory_enabled is not None:
                cur["privacy"]["memory_enabled"] = bool(memory_enabled)
                changed = True
            if autonomy_mode:
                cur["privacy"]["autonomy_mode"] = str(autonomy_mode).lower()
                changed = True
            if changed:
                self._settings = AppSettings.model_validate(cur)
                await asyncio.to_thread(self._write_atomic_sync, self._settings)
            self._existed_before_init = True
            return self._settings

    async def patch(self, updates: Dict[str, Any]) -> AppSettings:
        async with self._lock:
            current = self._settings.model_dump()
            merged = _deep_merge(current, updates)
            merged["schema_version"] = SCHEMA_VERSION
            validated = AppSettings.model_validate(merged)
            await asyncio.to_thread(self._write_atomic_sync, validated)
            self._settings = validated
            return self._settings

    async def reset(self, category: Optional[str] = None) -> AppSettings:
        """Reset one category or all preferences cleanly while never touching memories/conversations."""
        async with self._lock:
            defaults = AppSettings().model_dump()
            if category:
                cat = category.strip().lower()
                if cat not in CATEGORY_FIELDS:
                    raise ValueError(f"Unknown settings category '{category}'.")
                cur = self._settings.model_dump()
                cur[cat] = defaults[cat]
                validated = AppSettings.model_validate(cur)
            else:
                validated = AppSettings()
            await asyncio.to_thread(self._write_atomic_sync, validated)
            self._settings = validated
            return self._settings

    def export_payload(self) -> Dict[str, Any]:
        """Export sanitized application preferences (never credentials, memories, or conversations)."""
        data = self._settings.model_dump()
        return {
            "app": "J.A.R.V.I.S.",
            "schema_version": SCHEMA_VERSION,
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "settings": data,
        }

    async def import_payload(self, payload: Dict[str, Any]) -> AppSettings:
        """Validate and apply an imported settings JSON object cleanly."""
        raw = payload.get("settings") if isinstance(payload.get("settings"), dict) else payload
        if not isinstance(raw, dict):
            raise ValueError("Invalid settings import file: expected JSON object.")
        # Strip any disallowed credential-like keys defensively
        clean = {k: v for k, v in raw.items() if k in (*CATEGORY_FIELDS, "schema_version")}
        async with self._lock:
            migrated = self._migrate_dict(clean)
            validated = AppSettings.model_validate(migrated)
            await asyncio.to_thread(self._write_atomic_sync, validated)
            self._settings = validated
            return self._settings


def raw_file_has_key(path: Path, key: str) -> bool:
    try:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and key in data
    except Exception:
        return False


def _resolve_login_app_bundle() -> Optional[Path]:
    raw_env = os.environ.get("JARVIS_APP_BUNDLE_PATH", "").strip()
    if raw_env:
        cand = Path(raw_env)
        if cand.suffix == ".app" and cand.exists():
            return cand
    apps_bundle = Path("/Applications/JARVIS.app")
    if apps_bundle.exists():
        return apps_bundle
    res_dir = os.environ.get("JARVIS_RESOURCES_DIR", "").strip()
    if res_dir:
        for anc in Path(res_dir).parents:
            if anc.suffix == ".app" and anc.exists():
                return anc
    local_bundle = (
        Path.cwd()
        / "desktop"
        / "src-tauri"
        / "target"
        / "release"
        / "bundle"
        / "macos"
        / "JARVIS.app"
    )
    if local_bundle.exists():
        return local_bundle
    return None


def sync_launch_at_login(enabled: bool) -> Dict[str, Any]:
    """Enable or disable macOS LaunchAgent plist for automatic login startup."""
    import platform as _platform

    if _platform.system() != "Darwin":
        return {"supported": False, "reason": "macOS LaunchAgent only"}
    plist_path = Path.home() / "Library" / "LaunchAgents" / "com.jarvis.assistant.desktop.plist"
    try:
        if enabled:
            target_app = _resolve_login_app_bundle()
            if target_app is None:
                return {
                    "supported": True,
                    "enabled": False,
                    "error": "Could not locate JARVIS.app bundle.",
                }
            plist_path.parent.mkdir(parents=True, exist_ok=True)
            plist = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" '
                '"http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
                '<plist version="1.0">\n<dict>\n'
                '  <key>Label</key><string>com.jarvis.assistant.desktop</string>\n'
                '  <key>LimitLoadToSessionType</key><string>Aqua</string>\n'
                '  <key>ProgramArguments</key>\n  <array>\n'
                '    <string>/usr/bin/open</string>\n'
                '    <string>-a</string>\n'
                f'    <string>{target_app}</string>\n'
                '  </array>\n'
                '  <key>RunAtLoad</key><true/>\n'
                '</dict>\n</plist>\n'
            )
            plist_path.write_text(plist, encoding="utf-8")
            return {
                "supported": True,
                "enabled": True,
                "app_path": str(target_app),
                "plist": str(plist_path),
            }
        else:
            if plist_path.is_file():
                plist_path.unlink()
            return {"supported": True, "enabled": False}
    except OSError as exc:
        return {"supported": True, "enabled": False, "error": str(exc)}
