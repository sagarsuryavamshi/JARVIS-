"""Phase 5: Permanent Memory and Personal Intelligence."""

from jarvis.memory.embeddings import LocalEmbedder
from jarvis.memory.extractor import extract_candidate_memories, summarize_older_turns
from jarvis.memory.models import MemoryCategory, MemoryEntry, ProjectRecord, TaskRecord
from jarvis.memory.security import (
    contains_sensitive_secret,
    format_memories_for_prompt,
    is_memory_poisoning_attempt,
    validate_memory_candidate,
)
from jarvis.memory.store import SQLiteMemoryStore

__all__ = [
    "LocalEmbedder",
    "MemoryCategory",
    "MemoryEntry",
    "ProjectRecord",
    "SQLiteMemoryStore",
    "TaskRecord",
    "contains_sensitive_secret",
    "extract_candidate_memories",
    "format_memories_for_prompt",
    "is_memory_poisoning_attempt",
    "summarize_older_turns",
    "validate_memory_candidate",
]
