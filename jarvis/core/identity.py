"""Centralized, persistent, and dynamically configurable assistant identity system."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("jarvis.identity")

DEFAULT_IDENTITY_PATH = Path("config/identity.json")


class AssistantIdentity(BaseModel):
    """Validated configuration describing the assistant's identity and voice profile."""

    assistant_name: str = Field(default="J.A.R.V.I.S.", min_length=1, max_length=64)
    creator: str = Field(default="User", min_length=1, max_length=64)
    address_user_as: str = Field(default="Sir", min_length=1, max_length=64)
    personality: str = Field(
        default="Intelligent, professional, concise, loyal, and subtly witty",
        min_length=1,
        max_length=500,
    )
    voice: str = Field(default="British male", min_length=1, max_length=128)
    language: str = Field(default="en", min_length=2, max_length=32)
    speaking_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    wake_word: str = Field(default="Hey J.A.R.V.I.S.", min_length=1, max_length=64)
    greeting: str = Field(default="At your service, Sir.", min_length=1, max_length=200)
    ui_accent: str = Field(default="#00B4FF", min_length=4, max_length=32)

    @field_validator(
        "assistant_name",
        "creator",
        "address_user_as",
        "personality",
        "voice",
        "language",
        "wake_word",
        "greeting",
        "ui_accent",
    )
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Identity field cannot be empty or whitespace.")
        return cleaned


IdentityListener = Callable[[AssistantIdentity], None]


class IdentityManager:
    """Loads, validates, persists, and hot-reloads assistant identity settings."""

    def __init__(self, config_path: Optional[Union[Path, str]] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_IDENTITY_PATH
        self._lock = asyncio.Lock()
        self._listeners: List[IdentityListener] = []
        self._last_mtime: Optional[float] = None
        self._identity: AssistantIdentity = self._load_or_initialize_sync()

    @property
    def override_path(self) -> Path:
        return self.config_path.with_name(f"{self.config_path.stem}.local{self.config_path.suffix}")

    def _effective_path(self) -> Path:
        ov = self.override_path
        if ov.exists() and ov.stat().st_size > 0:
            return ov
        return self.config_path

    def _load_or_initialize_sync(self) -> AssistantIdentity:
        target = self._effective_path()
        if not target.exists() or target.stat().st_size == 0:
            default_identity = AssistantIdentity()
            self._write_atomic_sync(default_identity)
            return default_identity

        return self._read_and_validate_sync()

    def _read_and_validate_sync(self) -> AssistantIdentity:
        target = self._effective_path()
        raw_text = target.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(
                f"Identity configuration at {target} must be a JSON object."
            )
        # Auto-derive wake_word from assistant_name if omitted in external JSON
        if "wake_word" not in data and "assistant_name" in data:
            name = str(data["assistant_name"]).strip()
            if name:
                data["wake_word"] = f"Hey {name}"
        identity = AssistantIdentity.model_validate(data)
        self._last_mtime = target.stat().st_mtime
        return identity

    def _write_atomic_sync(self, identity: AssistantIdentity) -> None:
        target = self._effective_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(identity.model_dump(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp_path = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=".identity_",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_path, target)
            self._last_mtime = target.stat().st_mtime
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def subscribe(self, listener: IdentityListener) -> None:
        """Register a callback notified whenever identity settings change."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _notify_listeners(self, identity: AssistantIdentity) -> None:
        for listener in self._listeners:
            try:
                listener(identity)
            except Exception as exc:  # pragma: no cover - defensive observer guard
                logger.warning("Identity listener failed: %s", exc)

    def get_identity(self, auto_reload: bool = True) -> AssistantIdentity:
        """Return the current identity, reloading automatically if the JSON file changed on disk."""
        target = self._effective_path()
        if auto_reload and target.exists():
            try:
                mtime = target.stat().st_mtime
                if self._last_mtime is None or mtime > self._last_mtime:
                    updated = self._read_and_validate_sync()
                    if updated != self._identity:
                        self._identity = updated
                        logger.info(
                            "Reloaded assistant identity from %s: %s",
                            target,
                            updated.assistant_name,
                        )
                        self._notify_listeners(updated)
            except Exception as exc:
                logger.warning(
                    "Failed to auto-reload %s (%s); keeping previous valid identity.",
                    target,
                    exc,
                )
        return self._identity

    async def reload(self) -> AssistantIdentity:
        """Explicitly reload and validate identity configuration from disk."""
        async with self._lock:
            updated = self._load_or_initialize_sync()
            changed = updated != self._identity
            self._identity = updated
        if changed:
            logger.info("Assistant identity reloaded: %s", updated.assistant_name)
            self._notify_listeners(updated)
        return updated

    async def update_identity(self, updates: Dict[str, Any]) -> AssistantIdentity:
        """Validate partial updates, persist them to disk, and notify listeners."""
        async with self._lock:
            current_data = self._identity.model_dump()
            previous_name = self._identity.assistant_name

            for key, value in updates.items():
                if value is not None:
                    current_data[key] = value

            # If assistant_name changed and wake_word was not explicitly updated,
            # update default-style wake_word ("Hey <old_name>") to match the new name.
            if (
                "assistant_name" in updates
                and updates["assistant_name"] is not None
                and "wake_word" not in updates
                and current_data.get("wake_word") == f"Hey {previous_name}"
            ):
                current_data["wake_word"] = f"Hey {str(updates['assistant_name']).strip()}"

            updated = AssistantIdentity.model_validate(current_data)
            self._write_atomic_sync(updated)
            self._identity = updated

        logger.info(
            "Updated assistant identity: name='%s', user_title='%s', wake_word='%s'",
            updated.assistant_name,
            updated.address_user_as,
            updated.wake_word,
        )
        self._notify_listeners(updated)
        return updated
