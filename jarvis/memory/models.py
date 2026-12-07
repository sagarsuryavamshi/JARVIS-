"""Data models for Phase 5 persistent memory, projects, and task continuity."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryCategory(str, Enum):
    """Structured categories of long-term assistant memory."""

    PERSONAL = "personal"
    CONVERSATIONAL = "conversational"
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"
    PROJECT = "project"
    TASK = "task"


@dataclass
class MemoryEntry:
    """Persistent memory item stored in SQLite with vector embedding."""

    id: str
    category: MemoryCategory
    content: str
    source_type: str = "user_explicit"
    source_ref: str = ""
    personality_id: str = "jarvis"
    speaker_id: str = "owner"
    trusted: bool = True
    confidence: float = 0.9
    importance: float = 0.6
    is_confirmed: bool = True
    superseded_by: Optional[str] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    last_accessed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass
class ProjectRecord:
    """Tracks an authorized project directory, stack, and progress."""

    id: str
    name: str
    root_path: str
    technologies: List[str] = field(default_factory=list)
    progress_summary: str = ""
    status: str = "active"
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class TaskRecord:
    """Tracks pending, completed, failed, or interrupted tasks with verified results."""

    id: str
    session_id: str
    personality_id: str
    description: str
    tool_name: str = ""
    status: str = "pending"
    verified_result: str = ""
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
