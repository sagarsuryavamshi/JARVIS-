"""Conversation context and session management."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

Role = Literal["system", "user", "assistant"]


def estimate_tokens(text: str) -> int:
    """Estimate token count for context-window budgeting (~4 chars/token + framing)."""
    if not text:
        return 4
    return max(1, len(text) // 4) + 4


@dataclass
class Message:
    """Single conversation turn."""

    role: Role
    content: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    estimated_tokens: int = 0
    trusted: bool = True
    speaker_id: str = "owner"

    def __post_init__(self) -> None:
        if self.estimated_tokens == 0:
            self.estimated_tokens = estimate_tokens(self.content)

    def to_ollama_dict(self) -> Dict[str, str]:
        """Serialize to Ollama's `/api/chat` message format."""
        return {"role": self.role, "content": self.content}


@dataclass
class Session:
    """Represents a single conversation session."""

    session_id: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    messages: List[Message] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def total_estimated_tokens(self) -> int:
        return sum(m.estimated_tokens for m in self.messages)

    def touch(self) -> None:
        self.updated_at = time.time()


class SessionManager:
    """Manages active conversation sessions with token-aware context windowing."""

    def __init__(
        self,
        max_history_tokens: int = 6000,
        max_history_messages: int = 40,
        session_ttl_seconds: int = 3600,
        max_sessions: int = 50,
    ) -> None:
        self.max_history_tokens = max_history_tokens
        self.max_history_messages = max_history_messages
        self.session_ttl_seconds = session_ttl_seconds
        self.max_sessions = max_sessions
        self._sessions: Dict[str, Session] = {}
        self._lock = asyncio.Lock()

    def _prune_expired_unlocked(self, now: Optional[float] = None) -> None:
        current = now if now is not None else time.time()
        expired_ids = [
            sid
            for sid, sess in self._sessions.items()
            if (current - sess.updated_at) > self.session_ttl_seconds
        ]
        for sid in expired_ids:
            del self._sessions[sid]

    def _evict_if_full_unlocked(self) -> None:
        while len(self._sessions) >= self.max_sessions:
            oldest_id = min(
                self._sessions.keys(),
                key=lambda sid: self._sessions[sid].updated_at,
            )
            del self._sessions[oldest_id]

    async def create_session(
        self,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Session:
        """Create and register a new conversation session."""
        async with self._lock:
            self._prune_expired_unlocked()
            sid = session_id or uuid.uuid4().hex[:12]
            if sid not in self._sessions:
                self._evict_if_full_unlocked()
            session = Session(session_id=sid, metadata=dict(metadata or {}))
            self._sessions[sid] = session
            return session

    async def get_session(self, session_id: str) -> Optional[Session]:
        """Return an existing non-expired session, or None."""
        async with self._lock:
            self._prune_expired_unlocked()
            session = self._sessions.get(session_id)
            if session is not None:
                session.touch()
            return session

    async def get_or_create_session(self, session_id: Optional[str] = None) -> Session:
        """Fetch an existing session by ID or create a new one."""
        async with self._lock:
            self._prune_expired_unlocked()
            if session_id and session_id in self._sessions:
                session = self._sessions[session_id]
                session.touch()
                return session

            sid = session_id or uuid.uuid4().hex[:12]
            self._evict_if_full_unlocked()
            session = Session(session_id=sid)
            self._sessions[sid] = session
            return session

    async def append_message(
        self,
        session_id: str,
        role: Role,
        content: str,
        trusted: bool = True,
        speaker_id: str = "owner",
    ) -> Message:
        """Append a message to a session and update its timestamp."""
        async with self._lock:
            self._prune_expired_unlocked()
            session = self._sessions.get(session_id)
            if session is None:
                self._evict_if_full_unlocked()
                session = Session(session_id=session_id)
                self._sessions[session_id] = session
            msg = Message(role=role, content=content, trusted=trusted, speaker_id=speaker_id)
            session.messages.append(msg)
            session.touch()
            return msg

    async def build_context_messages(
        self,
        session_id: str,
        system_prompt: str,
    ) -> List[Dict[str, str]]:
        """Build the message list for Ollama, respecting message and token budgets."""
        async with self._lock:
            session = self._sessions.get(session_id)
            history = list(session.messages) if session else []

        # Keep at most max_history_messages from the tail
        if len(history) > self.max_history_messages:
            history = history[-self.max_history_messages :]

        # Walk backwards to fit within max_history_tokens
        selected: List[Message] = []
        used_tokens = 0
        for msg in reversed(history):
            if selected and (used_tokens + msg.estimated_tokens) > self.max_history_tokens:
                break
            selected.append(msg)
            used_tokens += msg.estimated_tokens

        selected.reverse()

        result: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
        result.extend(msg.to_ollama_dict() for msg in selected)
        return result

    async def list_sessions(self) -> List[Session]:
        """List active sessions ordered by most recently updated."""
        async with self._lock:
            self._prune_expired_unlocked()
            return sorted(
                self._sessions.values(),
                key=lambda s: s.updated_at,
                reverse=True,
            )

    async def clear_session(self, session_id: str) -> bool:
        """Clear messages in a session while keeping the session alive."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            session.messages.clear()
            session.touch()
            return True

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session completely."""
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    async def hydrate_session(
        self,
        session_id: str,
        history_turns: List[Dict[str, str]],
    ) -> Session:
        """Populate an active session's in-memory context from persisted conversation turns."""
        async with self._lock:
            self._prune_expired_unlocked()
            session = self._sessions.get(session_id)
            if session is None:
                self._evict_if_full_unlocked()
                session = Session(session_id=session_id)
                self._sessions[session_id] = session
            session.messages = [
                Message(role=t["role"], content=t["content"])
                for t in history_turns
                if t.get("role") in ("user", "assistant") and isinstance(t.get("content"), str)
            ]
            session.touch()
            return session
