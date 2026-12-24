"""Extensible multi-personality registry persisted in JSON."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("jarvis.personality.registry")

DEFAULT_PERSONALITIES_PATH = Path("config/personalities.json")


class PersonalityProfile(BaseModel):
    """Configuration for a single assistant personality."""

    id: str = Field(..., min_length=1, max_length=32, pattern=r"^[a-z0-9_-]+$")
    assistant_name: str = Field(..., min_length=1, max_length=64)
    creator: str = Field(default="User", min_length=1, max_length=64)
    address_user_as: str = Field(default="Sir", min_length=1, max_length=64)
    personality: str = Field(
        default="Intelligent, professional, concise, and helpful",
        min_length=1,
        max_length=500,
    )
    voice: str = Field(default="bm_george", min_length=1, max_length=128)
    macos_fallback_voice: str = Field(default="Daniel", min_length=1, max_length=64)
    language: str = Field(default="en-gb", min_length=2, max_length=32)
    speaking_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    wake_phrase: str = Field(..., min_length=2, max_length=64)
    wake_phrases: List[str] = Field(default_factory=list)
    greeting: str = Field(default="How can I help?", min_length=1, max_length=200)
    ui_accent: str = Field(default="#00B4FF", min_length=4, max_length=32)
    enabled: bool = True

    @field_validator(
        "assistant_name",
        "creator",
        "address_user_as",
        "personality",
        "voice",
        "macos_fallback_voice",
        "language",
        "wake_phrase",
        "greeting",
        "ui_accent",
    )
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Personality field cannot be empty or whitespace.")
        return cleaned

    @field_validator("wake_phrases")
    @classmethod
    def _clean_wake_phrases(cls, value: List[str]) -> List[str]:
        cleaned: List[str] = []
        seen = set()
        for item in value:
            norm = " ".join(item.strip().split())
            if norm and norm.lower() not in seen:
                seen.add(norm.lower())
                cleaned.append(norm)
        return cleaned

    def all_wake_phrases(self) -> List[str]:
        """Return deduplicated list of all configured wake phrases, primary first."""
        result = [self.wake_phrase]
        seen = {self.wake_phrase.lower()}
        for phrase in self.wake_phrases:
            if phrase.lower() not in seen:
                seen.add(phrase.lower())
                result.append(phrase)
        return result


def default_personalities() -> Dict[str, PersonalityProfile]:
    """Return the built-in JARVIS and FRIDAY personality profiles."""
    return {
        "jarvis": PersonalityProfile(
            id="jarvis",
            assistant_name="J.A.R.V.I.S.",
            creator="User",
            address_user_as="Sir",
            personality="Sophisticated, intelligent, professional, analytical, and subtly witty",
            voice="bm_george",
            macos_fallback_voice="Daniel",
            language="en-gb",
            speaking_speed=1.0,
            wake_phrase="Hey Jarvis",
            wake_phrases=["Hey Jarvis", "Okay Jarvis", "Wake up Jarvis"],
            greeting="At your service, Sir.",
            ui_accent="#00B4FF",
            enabled=True,
        ),
        "friday": PersonalityProfile(
            id="friday",
            assistant_name="FRIDAY",
            creator="User",
            address_user_as="Boss",
            personality="Confident, friendly, intelligent, and proactive",
            voice="af_heart",
            macos_fallback_voice="Samantha",
            language="en-us",
            speaking_speed=1.0,
            wake_phrase="Hey Friday",
            wake_phrases=["Hey Friday", "Okay Friday", "Wake up Friday"],
            greeting="Hey Boss, what can I help you with?",
            ui_accent="#FF9500",
            enabled=True,
        ),
    }


PersonalityListener = Callable[[PersonalityProfile], None]


class PersonalityRegistry:
    """Manages multiple assistant personalities with runtime CRUD and JSON persistence."""

    def __init__(self, config_path: Optional[Union[Path, str]] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_PERSONALITIES_PATH
        self._lock = asyncio.Lock()
        self._listeners: List[PersonalityListener] = []
        self._last_mtime: Optional[float] = None
        self._active_id: str = "jarvis"
        self._profiles: Dict[str, PersonalityProfile] = {}
        self._load_or_initialize_sync()

    @property
    def override_path(self) -> Path:
        return self.config_path.with_name(f"{self.config_path.stem}.local{self.config_path.suffix}")

    def _effective_path(self) -> Path:
        ov = self.override_path
        if ov.exists() and ov.stat().st_size > 0:
            return ov
        return self.config_path

    def _load_or_initialize_sync(self) -> None:
        target = self._effective_path()
        if not target.exists() or target.stat().st_size == 0:
            self._profiles = default_personalities()
            self._active_id = "jarvis"
            self._write_atomic_sync()
            return
        self._read_and_validate_sync()

    def _read_and_validate_sync(self) -> None:
        target = self._effective_path()
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Personalities config at {target} must be a JSON object.")

        raw_profiles = raw.get("personalities") or {}
        parsed: Dict[str, PersonalityProfile] = {}
        for pid, pdata in raw_profiles.items():
            merged = dict(pdata)
            merged.setdefault("id", pid)
            profile = PersonalityProfile.model_validate(merged)
            parsed[profile.id] = profile

        if not parsed:
            parsed = default_personalities()

        active_id = str(raw.get("active_personality") or next(iter(parsed.keys())))
        if active_id not in parsed or not parsed[active_id].enabled:
            enabled = [p.id for p in parsed.values() if p.enabled]
            active_id = enabled[0] if enabled else next(iter(parsed.keys()))

        self._profiles = parsed
        self._active_id = active_id
        self._last_mtime = self._effective_path().stat().st_mtime

    def _write_atomic_sync(self) -> None:
        target = self._effective_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_personality": self._active_id,
            "personalities": {
                pid: profile.model_dump() for pid, profile in self._profiles.items()
            },
        }
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=".personalities_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.replace(tmp_path, target)
            self._last_mtime = target.stat().st_mtime
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def subscribe(self, listener: PersonalityListener) -> None:
        """Register a callback invoked whenever the active personality changes."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _notify(self, profile: PersonalityProfile) -> None:
        for listener in self._listeners:
            try:
                listener(profile)
            except Exception as exc:  # pragma: no cover
                logger.warning("Personality listener error: %s", exc)

    def _maybe_auto_reload(self) -> None:
        target = self._effective_path()
        if target.exists():
            try:
                mtime = target.stat().st_mtime
                if self._last_mtime is None or mtime > self._last_mtime:
                    prev_active = self._profiles.get(self._active_id)
                    self._read_and_validate_sync()
                    curr_active = self._profiles[self._active_id]
                    if prev_active != curr_active:
                        self._notify(curr_active)
            except Exception as exc:
                logger.warning("Failed to auto-reload %s: %s", target, exc)

    def get_active(self, auto_reload: bool = True) -> PersonalityProfile:
        """Return the currently active personality profile."""
        if auto_reload:
            self._maybe_auto_reload()
        return self._profiles[self._active_id]

    def get(self, personality_id: str) -> Optional[PersonalityProfile]:
        """Look up a personality profile by ID."""
        self._maybe_auto_reload()
        return self._profiles.get(personality_id.lower())

    def list_personalities(self, include_disabled: bool = True) -> List[PersonalityProfile]:
        """Return all registered personalities."""
        self._maybe_auto_reload()
        profiles = list(self._profiles.values())
        if not include_disabled:
            profiles = [p for p in profiles if p.enabled]
        return profiles

    def find_by_wake_phrase(self, phrase: str) -> Optional[PersonalityProfile]:
        """Find an enabled personality matching any of its wake phrases (case-insensitive)."""
        norm = " ".join(phrase.lower().split())
        for profile in self.list_personalities(include_disabled=False):
            for wp in profile.all_wake_phrases():
                if " ".join(wp.lower().split()) == norm:
                    return profile
        return None

    async def activate(self, personality_id: str) -> PersonalityProfile:
        """Switch the active personality by ID."""
        pid = personality_id.strip().lower()
        async with self._lock:
            self._maybe_auto_reload()
            if pid not in self._profiles:
                raise KeyError(f"Personality '{personality_id}' not found.")
            profile = self._profiles[pid]
            if not profile.enabled:
                raise ValueError(f"Personality '{personality_id}' is disabled.")
            if self._active_id == pid:
                return profile
            self._active_id = pid
            self._write_atomic_sync()
        logger.info("Activated personality '%s' (%s).", profile.id, profile.assistant_name)
        self._notify(profile)
        return profile

    async def add_or_update(self, profile: PersonalityProfile) -> PersonalityProfile:
        """Add a new custom personality or replace an existing one."""
        async with self._lock:
            self._maybe_auto_reload()
            self._profiles[profile.id] = profile
            self._write_atomic_sync()
        if profile.id == self._active_id:
            self._notify(profile)
        return profile

    async def update_fields(
        self,
        personality_id: str,
        updates: Dict[str, Any],
    ) -> PersonalityProfile:
        """Partially update an existing personality profile."""
        pid = personality_id.strip().lower()
        async with self._lock:
            self._maybe_auto_reload()
            if pid not in self._profiles:
                raise KeyError(f"Personality '{personality_id}' not found.")
            data = self._profiles[pid].model_dump()
            for key, val in updates.items():
                if val is not None and key != "id":
                    data[key] = val
            updated = PersonalityProfile.model_validate(data)
            if pid == self._active_id and not updated.enabled:
                other_enabled = [
                    p.id for p in self._profiles.values() if p.id != pid and p.enabled
                ]
                if not other_enabled:
                    raise ValueError("Cannot disable the only enabled personality.")
                self._active_id = other_enabled[0]
            self._profiles[pid] = updated
            self._write_atomic_sync()
        if pid == self._active_id:
            self._notify(updated)
        return updated

    async def remove(self, personality_id: str) -> bool:
        """Remove a personality (cannot remove the last remaining enabled personality)."""
        pid = personality_id.strip().lower()
        async with self._lock:
            self._maybe_auto_reload()
            if pid not in self._profiles:
                return False
            remaining = {k: v for k, v in self._profiles.items() if k != pid}
            enabled_remaining = [p.id for p in remaining.values() if p.enabled]
            if not enabled_remaining:
                raise ValueError("Cannot remove the last enabled personality.")
            self._profiles = remaining
            if self._active_id == pid:
                self._active_id = enabled_remaining[0]
                switched = self._profiles[self._active_id]
            else:
                switched = None
            self._write_atomic_sync()
        if switched is not None:
            self._notify(switched)
        return True

    async def reload(self) -> PersonalityProfile:
        """Force reload personalities from disk."""
        async with self._lock:
            self._load_or_initialize_sync()
            active = self._profiles[self._active_id]
        self._notify(active)
        return active
