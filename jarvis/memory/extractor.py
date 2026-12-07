"""Selective memory formation and lightweight conversation summarization."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List, Optional, Tuple

if TYPE_CHECKING:
    from jarvis.core.session import Message
from jarvis.memory.models import MemoryCategory
from jarvis.memory.security import contains_sensitive_secret, is_memory_poisoning_attempt

_EXPLICIT_REMEMBER_RE = re.compile(
    r"^(?:please\s+)?remember\s+(?:that|this)?[:,\s]+(.+)$",
    re.IGNORECASE,
)

_PERSONAL_FACT_PATTERNS: List[Tuple[re.Pattern, MemoryCategory, float, bool]] = [
    (re.compile(r"\bmy name is\s+([A-Z][a-zA-Z\s]{1,40})", re.IGNORECASE), MemoryCategory.PERSONAL, 0.9, False),
    (re.compile(r"\bi (?:prefer|like|love|always use|use)\s+([^.!?]{4,120})", re.IGNORECASE), MemoryCategory.PERSONAL, 0.75, True),
    (re.compile(r"\bi(?:'m| am) (?:working on|building)\s+([^.!?]{4,140})", re.IGNORECASE), MemoryCategory.PROJECT, 0.8, False),
    (re.compile(r"\bmy goal is\s+([^.!?]{4,140})", re.IGNORECASE), MemoryCategory.EPISODIC, 0.8, False),
]


def extract_candidate_memories(
    user_text: str,
    trusted: bool = True,
) -> List[Tuple[str, MemoryCategory, str, float, bool]]:
    """Extract selective, non-sensitive memories from a trusted user message.

    Returns list of (content, category, source_type, importance, supersede_similar).
    """
    if not trusted:
        return []
    cleaned = " ".join(user_text.strip().split())
    if len(cleaned) < 8:
        return []
    if contains_sensitive_secret(cleaned) or is_memory_poisoning_attempt(cleaned):
        return []

    results: List[Tuple[str, MemoryCategory, str, float, bool]] = []

    m_explicit = _EXPLICIT_REMEMBER_RE.match(cleaned)
    if m_explicit:
        fact = m_explicit.group(1).strip()
        if len(fact) >= 4:
            results.append((fact, MemoryCategory.PERSONAL, "user_explicit", 0.9, False))
        return results

    for pattern, cat, importance, supersede in _PERSONAL_FACT_PATTERNS:
        m = pattern.search(cleaned)
        if m:
            results.append((cleaned, cat, "auto_extracted", importance, supersede))
            break

    return results


def summarize_older_turns(messages: List["Message"], max_items: int = 8) -> str:
    """Create a compact extractive summary of older conversation turns without extra LLM calls."""
    user_points: List[str] = []
    for msg in messages:
        if msg.role == "user" and msg.trusted:
            snippet = " ".join(msg.content.strip().split())
            if len(snippet) > 120:
                snippet = snippet[:117] + "..."
            user_points.append(snippet)
    selected = user_points[-max_items:]
    if not selected:
        return ""
    return "Previous session topics: " + " | ".join(selected)
