"""Core Intelligence Engine."""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from jarvis.agent import (
    AgentOrchestrator,
    AgentTask,
    AgentTaskState,
    AgentTaskStore,
    AutonomyMode,
    should_use_agent,
)
from jarvis.config import Settings
from jarvis.core.attachments import AttachmentManager
from jarvis.core.conversations import ConversationStore
from jarvis.core.identity import AssistantIdentity, IdentityManager
from jarvis.core.ollama_client import (
    OllamaChatResult,
    OllamaClient,
    OllamaStatus,
    OllamaToolCall,
)
from jarvis.core.session import Session, SessionManager
from jarvis.interfaces.registry import CapabilityRegistry
from jarvis.memory import (
    LocalEmbedder,
    SQLiteMemoryStore,
    extract_candidate_memories,
    format_memories_for_prompt,
    summarize_older_turns,
)
from jarvis.personality import build_system_prompt
from jarvis.personality.registry import PersonalityProfile, PersonalityRegistry
from jarvis.personality.switching import detect_personality_switch
from jarvis.tools import (
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    ToolRegistry,
    create_default_tool_registry,
)
from jarvis.tools.macos import resolve_macos_app, suggest_macos_apps
from jarvis.tools.memory_tools import register_memory_tools
from jarvis.tools.timers import (
    TimerAlarmManager,
    parse_duration_seconds,
    register_timer_alarm_tools,
)
from jarvis.tools.vision_tools import register_vision_tools
from jarvis.vision import CameraManager, GestureController, VisionEngine

logger = logging.getLogger("jarvis.engine")


@dataclass
class EngineReply:
    """Complete non-streaming reply from the intelligence engine."""

    session_id: str
    assistant_name: str
    content: str
    model: str
    message_count: int
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    tools_used: List[str] = field(default_factory=list)
    pending_approval_id: Optional[str] = None


@dataclass
class EngineStreamEvent:
    """Streaming event emitted by `JarvisEngine.chat_stream`."""

    session_id: str
    content: str
    done: bool = False
    assistant_name: Optional[str] = None
    model: Optional[str] = None
    message_count: Optional[int] = None
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    tools_used: List[str] = field(default_factory=list)
    pending_approval_id: Optional[str] = None


_DIRECT_APP_OPEN_RE = re.compile(
    r"^(?:(?:please|kindly|hey|ok|okay)\s+)*"
    r"(?:(?:i\s+(?:said|meant|want|need|would\s+like)\s+(?:you\s+)?(?:(?:to|two)\s+)?)|"
    r"(?:can|could|would|will)\s+you\s+(?:please\s+)?|"
    r"go\s+ahead\s+and\s+)?"
    r"(?P<verb>open|launch|start|switch\s+to)\s+"
    r"(?:up\s+)?(?:the\s+|my\s+|a\s+|an\s+)?"
    r"(?P<pre_app>(?:application|app\s+(?:called|named))\s+(?:called\s+|named\s+)?)?"
    r"(?P<target>[a-zA-Z0-9][a-zA-Z0-9\s._&+'-]{0,60}?)"
    r"(?:\s+(?P<explicit_app>app|application))?"
    r"(?:\s+(?:for\s+me|on\s+my\s+mac(?:book)?|in\s+my\s+laptop|please|now))?"
    r"[.!?]*$",
    re.IGNORECASE,
)

_NON_APP_TARGET_WORDS = frozenset(
    {
        "camera",
        "webcam",
        "mic",
        "microphone",
        "screen",
        "display",
        "file",
        "folder",
        "directory",
        "path",
        "project",
        "repo",
        "repository",
        "url",
        "link",
        "website",
        "webpage",
        "site",
        "page",
        "tab",
        "window",
        "document",
        "doc",
        "sidebar",
        "menu",
        "chat",
        "conversation",
        "history",
        "image",
        "photo",
        "picture",
        "screenshot",
        "this",
        "that",
        "it",
        "something",
        "door",
        "web",
        "react",
        "next",
        "flask",
        "django",
        "node",
        "python",
        "current",
        "new",
        "web app",
        "react app",
        "next app",
        "flask app",
        "django app",
        "node app",
        "python app",
        "this app",
        "that app",
        "current app",
        "voice mode",
        "text mode",
        "hands-free mode",
        "hands free mode",
    }
)


def extract_app_launch_request(text: str) -> Optional[Tuple[str, bool, str]]:
    """Extract (target_name, had_explicit_app_word, action) for single-intent app launch/switch requests."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or len(cleaned) > 120:
        return None
    if any(tok in cleaned for tok in ("/", "~", "http://", "https://", "www.")):
        return None

    m = _DIRECT_APP_OPEN_RE.match(cleaned)
    if not m:
        return None

    verb_low = m.group("verb").lower().strip()
    action = "switch" if verb_low.startswith("switch") else "open"
    target = " ".join((m.group("target") or "").split()).strip()
    explicit_app = bool(m.group("explicit_app") or m.group("pre_app"))
    if not target:
        return None

    # Re-check stripped trailing "app"/"application" if regex captured it inside target
    target_no_suffix = re.sub(r"\s+(?:app|application)$", "", target, flags=re.IGNORECASE).strip()
    if target_no_suffix != target:
        explicit_app = True
        target = target_no_suffix

    low = target.lower()
    if low in _NON_APP_TARGET_WORDS:
        return None
    if any(sep in f" {low} " for sep in (" in ", " inside ", " with ", " and ", " then ")):
        return None

    # Avoid hijacking bare domain lookups such as "open youtube.com" or "open github.io"
    if "." in low and low not in ("zoom.us",):
        return None

    return target, explicit_app, action


def extract_audio_display_request(text: str) -> Optional[Dict[str, Any]]:
    """Parse single-intent system volume and display brightness commands."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or len(cleaned) > 120:
        return None
    low = cleaned.lower().rstrip(".!?")

    # Never interfere with microphone mute or informational "how to" questions
    if any(w in low for w in ("mic", "microphone", "how do i", "how to", "explain")):
        return None

    pct_match = re.search(r"\b(\d{1,3})\s*(?:%|percent)?\b", low)
    pct_val = max(0, min(100, int(pct_match.group(1)))) if pct_match else None
    is_relative_by = bool(re.search(r"\bby\s+\d{1,3}\s*(?:%|percent)?\b", low))

    if "brightness" in low or re.search(r"\b(dim|brighten)\s+(the\s+)?screen\b", low):
        if re.search(r"\b(what(?:'s| is)|check|get|current)\b", low):
            return {"action": "get_brightness"}
        if pct_val is not None and not is_relative_by and re.search(
            r"\b(set|change|make|adjust|put|to|at|increase|raise|decrease|lower|reduce|brightness)\b",
            low,
        ):
            return {"action": "set_brightness", "level": pct_val}
        if re.search(r"\b(increase|raise|turn\s+up|up|higher|brighter|brighten)\b", low):
            return {"action": "brightness_up", **({"level": pct_val} if pct_val is not None else {})}
        if re.search(r"\b(decrease|lower|reduce|turn\s+down|down|dimmer|dim)\b", low):
            return {"action": "brightness_down", **({"level": pct_val} if pct_val is not None else {})}
        if re.search(r"\b(max|full)\b", low):
            return {"action": "set_brightness", "level": 100}
        if re.search(r"\b(min|minimum)\b", low):
            return {"action": "set_brightness", "level": 5}

    if "volume" in low or low in ("mute", "unmute", "mute audio", "unmute audio", "mute sound", "unmute sound", "louder", "quieter"):
        if re.search(r"\bunmute\b", low):
            return {"action": "unmute"}
        if re.search(r"\bmute\b", low):
            return {"action": "mute"}
        if re.search(r"\b(what(?:'s| is)|check|get|current)\b", low):
            return {"action": "get_volume"}
        if pct_val is not None and not is_relative_by and re.search(
            r"\b(set|change|make|adjust|put|to|at|increase|raise|decrease|lower|reduce|volume)\b",
            low,
        ):
            return {"action": "set_volume", "level": pct_val}
        if re.search(r"\b(increase|raise|turn\s+up|up|higher|louder|boost)\b", low):
            return {"action": "volume_up", **({"level": pct_val} if pct_val is not None else {})}
        if re.search(r"\b(decrease|lower|reduce|turn\s+down|down|quieter|softer)\b", low):
            return {"action": "volume_down", **({"level": pct_val} if pct_val is not None else {})}
        if re.search(r"\b(max|full)\b", low):
            return {"action": "set_volume", "level": 100}

    return None


def extract_system_connectivity_request(text: str) -> Optional[Dict[str, str]]:
    """Parse single-intent Wi-Fi, Bluetooth, AirDrop, and Dark Mode requests."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or len(cleaned) > 120:
        return None
    low = cleaned.lower().rstrip(".!?")

    if any(w in low for w in ("how do ", "how to ", "explain ", "what is ", "open ")):
        # Do not hijack "open bluetooth" / "open system settings" unless explicit toggle below
        if any(w in low for w in ("how do ", "how to ", "explain ", "what is ")):
            return None

    feature: Optional[str] = None
    if re.search(r"\b(?:bluetooth|blue\s*tooth)\b", low):
        feature = "bluetooth"
    elif re.search(r"\b(?:wi-?fi|wifi)\b", low):
        feature = "wifi"
    elif re.search(r"\b(?:airdrop|air\s*drop)\b", low):
        feature = "airdrop"
    elif re.search(r"\b(?:dark\s*mode|light\s*mode)\b", low):
        feature = "dark_mode"

    if feature is None:
        return None

    if feature == "airdrop":
        if re.search(r"\b(status|check|is\s+airdrop|what)\b", low):
            return {"feature": "airdrop", "action": "status"}
        if re.search(r"\bcontacts?\s*only\b", low):
            return {"feature": "airdrop", "action": "contacts_only"}
        if re.search(r"\b(turn\s+off|disable|switch\s+off|shut\s+off|off)\b", low):
            return {"feature": "airdrop", "action": "off"}
        if re.search(r"\beveryone\b", low):
            return {"feature": "airdrop", "action": "everyone"}
        if re.search(r"\b(turn\s+on|enable|switch\s+on|activate|start|on)\b", low):
            return {"feature": "airdrop", "action": "on"}
        return None

    if feature == "dark_mode":
        if "light mode" in low:
            if re.search(r"\b(enable|turn\s+on|switch\s+to|set(?:\s+\w+){0,3}\s+to|activate|on)\b", low):
                return {"feature": "dark_mode", "action": "off"}
            if re.search(r"\b(disable|turn\s+off|off)\b", low):
                return {"feature": "dark_mode", "action": "on"}
        if re.search(r"\b(status|check|is\s+dark)\b", low):
            return {"feature": "dark_mode", "action": "status"}
        if re.search(r"\b(turn\s+off|disable|switch\s+off|off)\b", low):
            return {"feature": "dark_mode", "action": "off"}
        if re.search(r"\b(turn\s+on|enable|switch\s+to|set(?:\s+\w+){0,3}\s+to|switch\s+on|activate|on)\b", low):
            return {"feature": "dark_mode", "action": "on"}
        return None

    if re.search(r"\b(status|check|is\s+(?:it|bluetooth|wi-?fi|wifi))\b", low):
        return {"feature": feature, "action": "status"}
    if re.search(r"\b(turn\s+off|disable|disconnect|switch\s+off|shut\s+off|off)\b", low):
        return {"feature": feature, "action": "off"}
    if re.search(r"\b(turn\s+on|enable|connect|switch\s+on|activate|start|on)\b", low):
        return {"feature": feature, "action": "on"}
    return None


def extract_timer_alarm_request(text: str) -> Optional[Dict[str, Any]]:
    """Parse single-intent countdown timer and alarm requests."""
    cleaned = " ".join(text.strip().split())
    if not cleaned or len(cleaned) > 140:
        return None
    low = cleaned.lower().rstrip(".!?")

    if any(w in low for w in ("how do ", "how to ", "explain ", "what does ")):
        return None

    if re.match(
        r"^(?:(?:please|can you|could you)\s+)?(?:list|show|check|what(?:'s| are)|any)\s+"
        r"(?:active\s+|my\s+|running\s+)?(?:timers?|alarms?)\b",
        low,
    ):
        return {"action": "list"}

    cancel_m = re.match(
        r"^(?:(?:please|can you|could you)\s+)?(?:cancel|delete|remove|clear|stop|turn\s+off)\s+"
        r"(?:all\s+|the\s+|my\s+|active\s+)?(?:(?P<kind>timer|alarm)s?)\b",
        low,
    )
    if cancel_m:
        k = cancel_m.group("kind")
        return {"action": "cancel", "kind": k}

    if re.search(r"\b(set|start|create|add|put|make|run)\b.*\btimer\b|^timer\s+for\b", low):
        dur = parse_duration_seconds(cleaned)
        if dur is not None:
            return {"action": "set_timer", "duration_seconds": dur}
        return {"action": "set_timer", "duration_text": cleaned}

    if re.search(r"\b(set|create|add|schedule|put|make|wake)\b.*\balarm\b|^alarm\s+(?:for|at)\b", low):
        return {"action": "set_alarm", "alarm_time": cleaned}

    return None


class JarvisEngine:
    """Coordinates dynamic identity, conversation context, local LLM inference, and future capabilities."""

    def __init__(
        self,
        settings: Settings,
        ollama_client: Optional[OllamaClient] = None,
        session_manager: Optional[SessionManager] = None,
        capability_registry: Optional[CapabilityRegistry] = None,
        identity_manager: Optional[IdentityManager] = None,
        personality_registry: Optional[PersonalityRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
        memory_store: Optional[SQLiteMemoryStore] = None,
        agent_orchestrator: Optional[AgentOrchestrator] = None,
        conversation_store: Optional[ConversationStore] = None,
        attachment_manager: Optional[AttachmentManager] = None,
    ) -> None:
        self.settings = settings
        self.identity_manager = identity_manager or IdentityManager(
            config_path=settings.identity_config_path
        )
        self.personalities = personality_registry or PersonalityRegistry(
            config_path=settings.personalities_config_path
        )
        self.ollama = ollama_client or OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
            default_think=settings.think,
        )
        self.sessions = session_manager or SessionManager(
            max_history_tokens=settings.max_history_tokens,
            max_history_messages=settings.max_history_messages,
            session_ttl_seconds=settings.session_ttl_seconds,
            max_sessions=settings.max_sessions,
        )
        self.capabilities = capability_registry or CapabilityRegistry()
        self.memory = memory_store or SQLiteMemoryStore(
            db_path=settings.memory_db_path,
            embedder=LocalEmbedder(
                ollama_client=self.ollama,
                model=settings.memory_embedding_model,
            ),
            dedup_threshold=settings.memory_dedup_threshold,
            min_relevance=settings.memory_min_relevance,
            default_enabled=settings.memory_enabled,
        )
        self.capabilities.memory_store = self.memory
        self.tools = tool_registry or create_default_tool_registry()
        register_memory_tools(self.tools, self.memory)
        timers_db_path = Path(settings.memory_db_path).parent / "timers_alarms.db"
        self.timers = TimerAlarmManager(db_path=timers_db_path)
        register_timer_alarm_tools(self.tools, self.timers)
        self.vision = VisionEngine(
            settings=settings,
            ollama=self.ollama,
            memory=self.memory,
        )
        self.camera = CameraManager(
            default_device_index=settings.camera_device_index,
            enabled=settings.camera_enabled,
        )
        self.gesture = GestureController(
            enabled=settings.gesture_enabled,
            cursor_enabled=settings.gesture_cursor_enabled,
            confidence_threshold=settings.gesture_confidence_threshold,
            stabilization_frames=settings.gesture_stabilization_frames,
            cooldown_seconds=settings.gesture_cooldown_seconds,
        )
        self.capabilities.vision = self.vision
        register_vision_tools(self.tools, vision=self.vision, camera=self.camera)
        self.tools.emergency_stop.register_stop_callback(self._on_visual_emergency_stop)
        self.agent = agent_orchestrator or AgentOrchestrator(
            ollama=self.ollama,
            tools=self.tools,
            memory=self.memory,
            store=AgentTaskStore(db_path=settings.agent_db_path),
            default_autonomy=AutonomyMode(settings.autonomy_mode),
            max_steps=settings.agent_max_steps,
            max_tool_calls=settings.agent_max_tool_calls,
            max_replans=settings.agent_max_replans,
            step_timeout_seconds=settings.agent_step_timeout_seconds,
            max_step_retries=settings.agent_max_step_retries,
        )
        self.capabilities.task_executor = self.agent
        self.conversations = conversation_store or ConversationStore(db_path=settings.conversations_db_path)
        self.attachments = attachment_manager or AttachmentManager(
            base_dir=settings.attachments_dir,
            max_size_mb=settings.max_attachment_size_mb,
            max_prompt_chars=settings.max_attachment_text_chars,
            vision=self.vision,
        )
        # Keep default runtime config/identity.json aligned with persisted config/personalities.json on startup
        if (
            self.identity_manager.config_path == Path("config/identity.json")
            and self.personalities.config_path == Path("config/personalities.json")
        ):
            active = self.personalities.get_active()
            ident = self.identity_manager.get_identity(auto_reload=False)
            if (
                ident.assistant_name != active.assistant_name
                or ident.address_user_as != active.address_user_as
                or ident.voice != active.voice
                or ident.ui_accent != active.ui_accent
            ):
                synced = AssistantIdentity(
                    assistant_name=active.assistant_name,
                    creator=active.creator,
                    address_user_as=active.address_user_as,
                    personality=active.personality,
                    voice=active.voice,
                    language=active.language,
                    speaking_speed=active.speaking_speed,
                    wake_word=active.wake_phrase,
                    greeting=active.greeting,
                    ui_accent=active.ui_accent,
                )
                self.identity_manager._identity = synced
                self.identity_manager._write_atomic_sync(synced)
        self.identity_manager.subscribe(self._on_identity_changed)
        self.personalities.subscribe(self._on_personality_changed)

    def _on_personality_changed(self, profile: PersonalityProfile) -> None:
        """Propagate active personality changes to voice/speech subsystems."""
        if self.capabilities.voice_input is not None:
            configure_wake = getattr(self.capabilities.voice_input, "configure_wake_word", None)
            if callable(configure_wake):
                configure_wake(profile.wake_phrase, profile.language)

        if self.capabilities.speech_output is not None:
            configure_voice = getattr(self.capabilities.speech_output, "configure_voice", None)
            if callable(configure_voice):
                configure_voice(
                    profile.voice,
                    profile.language,
                    profile.speaking_speed,
                )
            if hasattr(self.capabilities.speech_output, "macos_fallback_voice"):
                self.capabilities.speech_output.macos_fallback_voice = profile.macos_fallback_voice

    def _on_identity_changed(self, identity: AssistantIdentity) -> None:
        """Propagate runtime identity changes to registered voice/speech subsystems."""
        if self.capabilities.voice_input is not None:
            configure_wake = getattr(self.capabilities.voice_input, "configure_wake_word", None)
            if callable(configure_wake):
                configure_wake(identity.wake_word, identity.language)

        if self.capabilities.speech_output is not None:
            configure_voice = getattr(self.capabilities.speech_output, "configure_voice", None)
            if callable(configure_voice):
                configure_voice(
                    identity.voice,
                    identity.language,
                    identity.speaking_speed,
                )

    @property
    def identity(self) -> AssistantIdentity:
        """Return the current assistant identity (auto-reloading if changed on disk)."""
        return self.identity_manager.get_identity()

    @property
    def active_personality(self) -> PersonalityProfile:
        """Return the currently active personality profile."""
        return self.personalities.get_active()

    async def switch_personality(self, personality_id: str) -> PersonalityProfile:
        """Switch active personality and sync IdentityManager while preserving sessions."""
        current = self.active_personality
        target_id = personality_id.strip().lower()
        if current.id == target_id:
            return current
        profile = await self.personalities.activate(target_id)
        await self.identity_manager.update_identity(
            {
                "assistant_name": profile.assistant_name,
                "creator": profile.creator,
                "address_user_as": profile.address_user_as,
                "personality": profile.personality,
                "voice": profile.voice,
                "language": profile.language,
                "speaking_speed": profile.speaking_speed,
                "wake_word": profile.wake_phrase,
                "greeting": profile.greeting,
                "ui_accent": profile.ui_accent,
            }
        )
        return profile

    async def _maybe_switch_from_text(
        self,
        text: str,
    ) -> Tuple[Optional[PersonalityProfile], str]:
        """Switch personality when user issues an explicit typed/spoken switch command."""
        match = detect_personality_switch(
            text,
            self.personalities.list_personalities(include_disabled=False),
            allow_mid_sentence_wake=False,
        )
        if match is None:
            return None, text
        switched = await self.switch_personality(match.profile.id)
        return switched, match.remainder

    async def update_identity(self, updates: Dict[str, Any]) -> AssistantIdentity:
        """Update and persist assistant identity without touching sessions or capabilities."""
        return await self.identity_manager.update_identity(updates)

    async def reload_identity(self) -> AssistantIdentity:
        """Reload assistant identity from the JSON configuration file."""
        return await self.identity_manager.reload()

    async def startup_check(self) -> OllamaStatus:
        """Check local Ollama connectivity and model availability at startup."""
        try:
            rearmed = await self.timers.restore_pending()
            if rearmed:
                logger.info("Restored %d pending timer/alarm entries.", rearmed)
        except Exception as exc:
            logger.debug("Timer restoration skipped: %s", exc)
        status = await self.ollama.check_health()
        current_identity = self.identity
        if not status.reachable:
            logger.error("Ollama startup check failed: %s", status.error)
        elif not status.model_available:
            logger.warning(
                "Ollama is reachable, but model '%s' is missing. Available models: %s",
                status.configured_model,
                status.available_models,
            )
        else:
            logger.info(
                "%s ready at %s with model '%s' (num_ctx=%d, max_history_tokens=%d).",
                current_identity.assistant_name,
                status.base_url,
                status.configured_model,
                self.settings.ollama_num_ctx,
                self.settings.max_history_tokens,
            )
        return status

    def _on_visual_emergency_stop(self) -> None:
        """Immediately halt screen observation, camera capture, and gesture control on emergency stop."""
        self.vision.screen.stop_session()
        self.camera.stop()
        self.gesture.set_enabled(False, cursor_enabled=False)

    async def shutdown(self) -> None:
        """Gracefully release engine resources."""
        self.vision.screen.stop_session()
        self.camera.stop()
        self.gesture.set_enabled(False, cursor_enabled=False)
        self.attachments.cleanup_all_temporary()
        await self.timers.shutdown()
        await self.ollama.close()

    def _build_system_prompt(
        self,
        session: Session,
        identity: AssistantIdentity,
        memory_context: str = "",
    ) -> str:
        extra_parts = []
        if session.metadata.get("system_context"):
            extra_parts.append(str(session.metadata["system_context"]))

        if memory_context:
            extra_parts.append(memory_context)

        registered = self.capabilities.describe_active()
        if registered:
            extra_parts.append(f"Active subsystems: {', '.join(registered)}")

        extra_context = "\n".join(extra_parts) if extra_parts else None
        return build_system_prompt(identity=identity, extra_context=extra_context)

    async def _post_turn_memory_hooks(
        self,
        *,
        user_text: str,
        session: Session,
        trusted_speaker: bool,
        speaker_id: str,
    ) -> None:
        """Selectively extract memories and summarize long sessions from trusted inputs."""
        if not self.memory.is_enabled or not trusted_speaker:
            return
        if self.settings.memory_auto_extract:
            candidates = extract_candidate_memories(user_text, trusted=trusted_speaker)
            for content, cat, src_type, imp, supersede in candidates:
                await self.memory.remember(
                    content,
                    category=cat,
                    source_type=src_type,
                    source_ref=session.session_id,
                    personality_id=self.active_personality.id,
                    speaker_id=speaker_id,
                    trusted=trusted_speaker,
                    importance=imp,
                    supersede_similar=supersede,
                )
        if session.message_count >= self.settings.memory_summarize_after_messages and session.message_count % 8 == 0:
            summary = summarize_older_turns(session.messages[:-4])
            if summary:
                await self.memory.save_conversation_summary(
                    session_id=session.session_id,
                    personality_id=self.active_personality.id,
                    summary=summary,
                    message_range=f"1-{max(1, session.message_count - 4)}",
                )

    async def _record_verified_tool_outcome(
        self,
        *,
        session_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        success: bool,
        output: str,
    ) -> None:
        if not self.memory.is_enabled:
            return
        status = "completed" if success else "failed"
        await self.memory.record_task(
            session_id=session_id,
            personality_id=self.active_personality.id,
            description=f"{tool_name}({arguments})",
            tool_name=tool_name,
            status=status,
            verified_result=output,
        )
        if success and tool_name in ("open_vscode", "git_status", "run_dev_command"):
            proj_path = arguments.get("project_path") or arguments.get("repo_path") or arguments.get("cwd")
            if proj_path:
                from pathlib import Path

                p = Path(str(proj_path)).expanduser()
                await self.memory.upsert_project(
                    name=p.name or str(p),
                    root_path=str(p),
                    progress_summary=output[:200],
                )

    async def _maybe_handle_pending_approval(
        self,
        cleaned_message: str,
        session_id: str,
    ) -> Optional[str]:
        """Allow voice/text 'approve' or 'cancel' to resolve pending agent tasks or tool approvals."""
        low = cleaned_message.lower().strip(" .,!?")
        is_approve = low in ("approve", "yes", "confirm", "proceed", "go ahead", "yes approve", "do it")
        is_deny = low in ("deny", "cancel", "no", "reject", "abort", "don't")

        if is_approve or is_deny:
            active_agent = await self.agent.get_active_task(session_id=session_id)
            if active_agent is not None and active_agent.state == AgentTaskState.WAITING_FOR_APPROVAL:
                if is_approve:
                    updated = await self.agent.approve_task(active_agent.task_id)
                    return self._format_agent_reply(updated, self.identity.address_user_as)
                cancelled = await self.agent.cancel_task(active_agent.task_id)
                return f"Cancelled task {cancelled.task_id}."

        pending = self.tools.approvals.get_pending(session_id=session_id)
        if not pending:
            return None
        latest = pending[-1]
        if is_approve:
            self.tools.approvals.approve(latest.approval_id)
            res = await self.tools.execute(
                latest.tool_name,
                latest.arguments,
                session_id=session_id,
                personality_id=self.active_personality.id,
                approval_id=latest.approval_id,
            )
            return res.output
        if is_deny:
            self.tools.approvals.deny(latest.approval_id)
            return f"Cancelled pending action: {latest.summary}."
        return None

    async def _run_direct_tool(
        self,
        *,
        tool_name: str,
        arguments: Dict[str, Any],
        session_id: str,
        identity: AssistantIdentity,
        temporary: bool = False,
        approval_id: Optional[str] = None,
        on_tool_status: Optional[Callable[[str], None]] = None,
        status_label: Optional[str] = None,
    ) -> Tuple[Optional[Any], Optional[str], Optional[str]]:
        if on_tool_status is not None:
            on_tool_status(status_label or f"Running {tool_name}...")
        try:
            t_res = await self.tools.execute(
                tool_name,
                arguments,
                session_id=session_id,
                personality_id=self.active_personality.id,
                approval_id=approval_id,
            )
            if not temporary:
                await self._record_verified_tool_outcome(
                    session_id=session_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    success=t_res.success,
                    output=t_res.output,
                )
            return t_res, None, None
        except ConfirmationRequiredError as exc:
            msg = (
                f"Confirmation required to {exc.approval.summary}, "
                f"{identity.address_user_as}. Say 'approve' or confirm ID {exc.approval.approval_id} to proceed."
            )
            return None, msg, exc.approval.approval_id
        except (BlockedActionError, EmergencyStopActiveError) as exc:
            return None, f"Blocked: {exc}", None

    async def _maybe_handle_direct_system_action(
        self,
        cleaned_message: str,
        *,
        session_id: str,
        identity: AssistantIdentity,
        temporary: bool = False,
        approval_id: Optional[str] = None,
        on_tool_status: Optional[Callable[[str], None]] = None,
    ) -> Optional[Tuple[str, List[str], Optional[str]]]:
        """Deterministically execute single-intent app, audio/brightness, and timer/alarm actions."""
        addr = identity.address_user_as

        # 1. Volume / Display Brightness
        if self.tools.get("system_audio_display") is not None:
            ad_args = extract_audio_display_request(cleaned_message)
            if ad_args is not None:
                t_res, err_reply, err_approval = await self._run_direct_tool(
                    tool_name="system_audio_display",
                    arguments=ad_args,
                    session_id=session_id,
                    identity=identity,
                    temporary=temporary,
                    approval_id=approval_id,
                    on_tool_status=on_tool_status,
                    status_label=f"Adjusting {ad_args['action'].replace('_', ' ')}...",
                )
                if err_reply is not None:
                    return err_reply, ["system_audio_display"], err_approval
                assert t_res is not None
                if not t_res.success:
                    return f"Couldn't update that, {addr}: {t_res.output}", ["system_audio_display"], None
                return f"{t_res.output}", ["system_audio_display"], None

        # 1b. Wi-Fi / Bluetooth / AirDrop / Dark Mode
        if self.tools.get("system_connectivity") is not None:
            sc_args = extract_system_connectivity_request(cleaned_message)
            if sc_args is not None:
                t_res, err_reply, err_approval = await self._run_direct_tool(
                    tool_name="system_connectivity",
                    arguments=sc_args,
                    session_id=session_id,
                    identity=identity,
                    temporary=temporary,
                    approval_id=approval_id,
                    on_tool_status=on_tool_status,
                    status_label=f"Updating {sc_args['feature'].replace('_', ' ')}...",
                )
                if err_reply is not None:
                    return err_reply, ["system_connectivity"], err_approval
                assert t_res is not None
                if not t_res.success:
                    return f"Couldn't update {sc_args['feature']}: {t_res.output}", ["system_connectivity"], None
                return f"{t_res.output}", ["system_connectivity"], None

        # 2. Timers & Alarms
        if self.tools.get("manage_timer_alarm") is not None:
            ta_args = extract_timer_alarm_request(cleaned_message)
            if ta_args is not None:
                t_res, err_reply, err_approval = await self._run_direct_tool(
                    tool_name="manage_timer_alarm",
                    arguments=ta_args,
                    session_id=session_id,
                    identity=identity,
                    temporary=temporary,
                    approval_id=approval_id,
                    on_tool_status=on_tool_status,
                    status_label="Updating timer/alarm...",
                )
                if err_reply is not None:
                    return err_reply, ["manage_timer_alarm"], err_approval
                assert t_res is not None
                return t_res.output, ["manage_timer_alarm"], None

        # 3. Installed macOS Applications
        if self.tools.get("manage_application") is None:
            return None

        parsed = extract_app_launch_request(cleaned_message)
        if parsed is None:
            return None

        candidate, explicit_app_hint, action = parsed
        resolved = await asyncio.to_thread(
            resolve_macos_app,
            candidate,
            allow_fuzzy=True,
            refresh_on_miss=True,
            explicit_app_hint=explicit_app_hint,
        )

        if resolved is None:
            if not explicit_app_hint:
                # Could be a general conversational request (e.g., "open a bank account"); let LLM handle.
                return None
            suggestions = await asyncio.to_thread(suggest_macos_apps, candidate)
            hint = f" Closest matches: {', '.join(suggestions)}." if suggestions else ""
            return (
                f"I couldn't find an installed application named \"{candidate}\" on this Mac, "
                f"{addr}.{hint}",
                [],
                None,
            )

        args = {"action": action, "app_name": resolved.name}
        t_res, err_reply, err_approval = await self._run_direct_tool(
            tool_name="manage_application",
            arguments=args,
            session_id=session_id,
            identity=identity,
            temporary=temporary,
            approval_id=approval_id,
            on_tool_status=on_tool_status,
            status_label=f"Running manage_application ({resolved.name})...",
        )
        if err_reply is not None:
            return err_reply, ["manage_application"], err_approval
        assert t_res is not None

        if not t_res.success:
            return (
                f"I couldn't {action} {resolved.name}: {t_res.output}",
                ["manage_application"],
                None,
            )
        if action == "switch":
            reply = f"Switched to {resolved.name}, {addr}."
        elif t_res.verified:
            reply = f"{resolved.name} is open, {addr}."
        else:
            reply = f"{t_res.output}"
        return reply, ["manage_application"], None

    @staticmethod
    def _format_agent_reply(task: AgentTask, address_user_as: str) -> str:
        if task.state == AgentTaskState.WAITING_FOR_APPROVAL:
            if task.pending_approval_id:
                return (
                    f"Confirmation required for task {task.task_id} (approval {task.pending_approval_id}), "
                    f"{address_user_as}. Say 'approve' to proceed or 'cancel' to abort."
                )
            steps_txt = "; ".join(s.title for s in (task.plan.steps if task.plan else []))
            return (
                f"Plan ready for '{task.objective}': {steps_txt}. "
                f"Say 'approve' to begin, {address_user_as}."
            )
        return task.final_summary or f"Task {task.task_id} finished with state {task.state.value}."

    async def chat(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        option_overrides: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        use_tools: bool = True,
        approval_id: Optional[str] = None,
        trusted_speaker: bool = True,
        speaker_id: str = "owner",
        force_agent: bool = False,
        temporary: bool = False,
    ) -> EngineReply:
        """Process a user message with memory retrieval, optional agent planning, and tool calling."""
        cleaned = user_message.strip()
        if not cleaned:
            raise ValueError("User message cannot be empty.")

        current_identity = self.identity
        session = await self.sessions.get_or_create_session(session_id)
        await self.sessions.append_message(
            session.session_id,
            "user",
            cleaned,
            trusted=trusted_speaker,
            speaker_id=speaker_id,
        )

        switched_profile, remainder = await self._maybe_switch_from_text(cleaned)
        if switched_profile is not None:
            current_identity = self.identity
            if not remainder.strip():
                confirm_text = switched_profile.greeting
                await self.sessions.append_message(session.session_id, "assistant", confirm_text)
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=confirm_text,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )
            cleaned = remainder.strip()

        if use_tools:
            approval_reply = await self._maybe_handle_pending_approval(cleaned, session.session_id)
            if approval_reply is not None:
                await self.sessions.append_message(session.session_id, "assistant", approval_reply)
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=approval_reply,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )

            if force_agent or should_use_agent(cleaned):
                task = await self.agent.create_and_run_task(
                    cleaned,
                    session_id=session.session_id,
                    personality_id=self.active_personality.id,
                )
                reply_text = self._format_agent_reply(task, current_identity.address_user_as)
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=reply_text,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                    pending_approval_id=task.pending_approval_id,
                )

            direct_action = await self._maybe_handle_direct_system_action(
                cleaned,
                session_id=session.session_id,
                identity=current_identity,
                temporary=temporary,
                approval_id=approval_id,
            )
            if direct_action is not None:
                reply_text, d_tools, d_approval = direct_action
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                if not temporary:
                    await self._post_turn_memory_hooks(
                        user_text=cleaned,
                        session=session,
                        trusted_speaker=trusted_speaker,
                        speaker_id=speaker_id,
                    )
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=reply_text,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                    tools_used=d_tools,
                    pending_approval_id=d_approval,
                )

        retrieved = (
            await self.memory.search(cleaned, limit=self.settings.memory_max_retrieved)
            if self.memory.is_enabled
            else []
        )
        memory_context = format_memories_for_prompt(retrieved)
        system_prompt = self._build_system_prompt(session, current_identity, memory_context=memory_context)
        working_messages: List[Dict[str, Any]] = await self.sessions.build_context_messages(
            session.session_id,
            system_prompt=system_prompt,
        )
        options = self.settings.ollama_options(option_overrides)
        ollama_tools = self.tools.get_ollama_tools() if (use_tools and self.tools.list_tools()) else None

        tools_used: List[str] = []
        pending_approval_id: Optional[str] = None
        last_result: Optional[OllamaChatResult] = None

        for _ in range(4):
            result = await self.ollama.chat(
                messages=working_messages,
                options=options,
                think=think,
                tools=ollama_tools,
            )
            last_result = result
            if not result.tool_calls:
                break

            working_messages.append(
                {
                    "role": "assistant",
                    "content": result.content or "",
                    "tool_calls": [
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in result.tool_calls
                    ],
                }
            )
            for tc in result.tool_calls:
                tools_used.append(tc.name)
                try:
                    t_res = await self.tools.execute(
                        tc.name,
                        tc.arguments,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                        approval_id=approval_id,
                    )
                    tool_output = t_res.output
                    if not temporary:
                        await self._record_verified_tool_outcome(
                            session_id=session.session_id,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            success=t_res.success,
                            output=t_res.output,
                        )
                except ConfirmationRequiredError as exc:
                    pending_approval_id = exc.approval.approval_id
                    reply_text = (
                        f"Confirmation required to {exc.approval.summary}, "
                        f"{current_identity.address_user_as}. Say 'approve' or confirm ID {pending_approval_id} to proceed."
                    )
                    await self.sessions.append_message(session.session_id, "assistant", reply_text)
                    return EngineReply(
                        session_id=session.session_id,
                        assistant_name=current_identity.assistant_name,
                        content=reply_text,
                        model=result.model,
                        message_count=session.message_count,
                        tools_used=tools_used,
                        pending_approval_id=pending_approval_id,
                    )
                except (BlockedActionError, EmergencyStopActiveError) as exc:
                    tool_output = f"Blocked: {exc}"

                working_messages.append(
                    {
                        "role": "tool",
                        "content": tool_output,
                    }
                )

        assert last_result is not None
        reply_text = last_result.content.strip()
        if reply_text:
            await self.sessions.append_message(session.session_id, "assistant", reply_text)

        if not temporary:
            await self._post_turn_memory_hooks(
                user_text=cleaned,
                session=session,
                trusted_speaker=trusted_speaker,
                speaker_id=speaker_id,
            )

        return EngineReply(
            session_id=session.session_id,
            assistant_name=current_identity.assistant_name,
            content=reply_text,
            model=last_result.model,
            message_count=session.message_count,
            total_duration_ms=last_result.total_duration_ms,
            prompt_eval_count=last_result.prompt_eval_count,
            eval_count=last_result.eval_count,
            tools_used=tools_used,
            pending_approval_id=pending_approval_id,
        )

    async def chat_stream(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        option_overrides: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        use_tools: bool = True,
        on_tool_status: Optional[Callable[[str], None]] = None,
        trusted_speaker: bool = True,
        speaker_id: str = "owner",
        force_agent: bool = False,
        temporary: bool = False,
        attachment_context: Optional[str] = None,
    ) -> AsyncIterator[EngineStreamEvent]:
        """Process a user message with memory retrieval, optional agent planning, and streaming."""
        cleaned = user_message.strip()
        if not cleaned and not attachment_context:
            raise ValueError("User message cannot be empty.")

        current_identity = self.identity
        session = await self.sessions.get_or_create_session(session_id)
        session_user_content = f"{cleaned}\n\n{attachment_context}".strip() if attachment_context else cleaned
        await self.sessions.append_message(
            session.session_id,
            "user",
            session_user_content,
            trusted=trusted_speaker,
            speaker_id=speaker_id,
        )

        switched_profile, remainder = await self._maybe_switch_from_text(cleaned)
        if switched_profile is not None:
            current_identity = self.identity
            if not remainder.strip():
                confirm_text = switched_profile.greeting
                await self.sessions.append_message(session.session_id, "assistant", confirm_text)
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=confirm_text,
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )
                return
            cleaned = remainder.strip()

        if use_tools:
            approval_reply = await self._maybe_handle_pending_approval(cleaned, session.session_id)
            if approval_reply is not None:
                await self.sessions.append_message(session.session_id, "assistant", approval_reply)
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=approval_reply,
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )
                return

            if force_agent or should_use_agent(cleaned):
                def _on_agent_ev(ev) -> None:
                    if on_tool_status is not None:
                        on_tool_status(ev.message)

                self.agent.subscribe(_on_agent_ev)
                try:
                    task = await self.agent.create_and_run_task(
                        cleaned,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                    )
                finally:
                    self.agent.unsubscribe(_on_agent_ev)

                reply_text = self._format_agent_reply(task, current_identity.address_user_as)
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=reply_text,
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                    pending_approval_id=task.pending_approval_id,
                )
                return

            direct_action = await self._maybe_handle_direct_system_action(
                cleaned,
                session_id=session.session_id,
                identity=current_identity,
                temporary=temporary,
                on_tool_status=on_tool_status,
            )
            if direct_action is not None:
                reply_text, d_tools, d_approval = direct_action
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                if not temporary:
                    await self._post_turn_memory_hooks(
                        user_text=cleaned,
                        session=session,
                        trusted_speaker=trusted_speaker,
                        speaker_id=speaker_id,
                    )
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=reply_text,
                    done=False,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                )
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content="",
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                    tools_used=d_tools,
                    pending_approval_id=d_approval,
                )
                return

        retrieved = (
            await self.memory.search(cleaned, limit=self.settings.memory_max_retrieved)
            if self.memory.is_enabled
            else []
        )
        memory_context = format_memories_for_prompt(retrieved)
        system_prompt = self._build_system_prompt(session, current_identity, memory_context=memory_context)
        working_messages: List[Dict[str, Any]] = await self.sessions.build_context_messages(
            session.session_id,
            system_prompt=system_prompt,
        )
        options = self.settings.ollama_options(option_overrides)
        ollama_tools = self.tools.get_ollama_tools() if (use_tools and self.tools.list_tools()) else None
        tools_used: List[str] = []

        for _ in range(4):
            accumulated: list[str] = []
            collected_calls: List[OllamaToolCall] = []
            final_chunk = None

            async for chunk in self.ollama.chat_stream(
                messages=working_messages,
                options=options,
                think=think,
                tools=ollama_tools,
            ):
                if chunk.tool_calls:
                    collected_calls.extend(chunk.tool_calls)
                if chunk.content and not collected_calls:
                    accumulated.append(chunk.content)
                    yield EngineStreamEvent(
                        session_id=session.session_id,
                        content=chunk.content,
                        done=False,
                        assistant_name=current_identity.assistant_name,
                        model=chunk.model,
                    )
                if chunk.done:
                    final_chunk = chunk

            if not collected_calls:
                full_reply = "".join(accumulated).strip()
                if full_reply:
                    await self.sessions.append_message(session.session_id, "assistant", full_reply)
                if not temporary:
                    await self._post_turn_memory_hooks(
                        user_text=cleaned,
                        session=session,
                        trusted_speaker=trusted_speaker,
                        speaker_id=speaker_id,
                    )
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content="",
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=final_chunk.model if final_chunk else self.settings.ollama_model,
                    message_count=session.message_count,
                    total_duration_ms=final_chunk.total_duration_ms if final_chunk else None,
                    prompt_eval_count=final_chunk.prompt_eval_count if final_chunk else None,
                    eval_count=final_chunk.eval_count if final_chunk else None,
                    tools_used=list(dict.fromkeys(tools_used)),
                )
                return

            # Execute requested tool calls and loop so the LLM synthesizes verified results
            working_messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in collected_calls
                    ],
                }
            )
            for tc in collected_calls:
                tools_used.append(tc.name)
                if on_tool_status is not None:
                    on_tool_status(f"Running {tc.name}...")
                try:
                    t_res = await self.tools.execute(
                        tc.name,
                        tc.arguments,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                    )
                    tool_output = t_res.output
                    if not temporary:
                        await self._record_verified_tool_outcome(
                            session_id=session.session_id,
                            tool_name=tc.name,
                            arguments=tc.arguments,
                            success=t_res.success,
                            output=t_res.output,
                        )
                except ConfirmationRequiredError as exc:
                    msg = (
                        f"Confirmation required to {exc.approval.summary}, "
                        f"{current_identity.address_user_as}. Say 'approve' or confirm ID {exc.approval.approval_id} to proceed."
                    )
                    await self.sessions.append_message(session.session_id, "assistant", msg)
                    yield EngineStreamEvent(
                        session_id=session.session_id,
                        content=msg,
                        done=True,
                        assistant_name=current_identity.assistant_name,
                        model=self.settings.ollama_model,
                        message_count=session.message_count,
                        tools_used=list(dict.fromkeys(tools_used)),
                        pending_approval_id=exc.approval.approval_id,
                    )
                    return
                except (BlockedActionError, EmergencyStopActiveError) as exc:
                    tool_output = f"Blocked: {exc}"

                working_messages.append({"role": "tool", "content": tool_output})
