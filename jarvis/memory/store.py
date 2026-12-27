"""Persistent SQLite + vector MemoryStore for Phase 5."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from jarvis.interfaces.base import MemoryRecord
from jarvis.memory.embeddings import LocalEmbedder
from jarvis.memory.models import MemoryCategory, MemoryEntry, ProjectRecord, TaskRecord
from jarvis.memory.security import validate_memory_candidate

logger = logging.getLogger("jarvis.memory.store")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


UI_MEMORY_CATEGORIES = (
    "personal_info",
    "preferences",
    "education",
    "projects",
    "programming_preferences",
    "important_dates",
    "relationships",
    "custom_instructions",
    "general",
)


def infer_ui_category(
    category: MemoryCategory,
    content: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Non-destructively map existing stored memories to dashboard categories."""
    meta = metadata or {}
    explicit = str(meta.get("ui_category") or "").strip().lower()
    if explicit in UI_MEMORY_CATEGORIES:
        return explicit

    low = content.lower()
    if category == MemoryCategory.PROCEDURAL or any(
        k in low for k in ("always ", "never ", "when i ask", "respond in", "custom instruction", "format my")
    ):
        return "custom_instructions"
    if any(
        k in low
        for k in (
            "python",
            "typescript",
            "javascript",
            "rust",
            "react",
            "tauri",
            "git",
            "coding style",
            "programming",
            "framework",
            "fastapi",
            "sql",
        )
    ):
        return "programming_preferences"
    if category == MemoryCategory.PROJECT or any(
        k in low for k in ("project", "developing", "building", "repo", "fleetcargex", "jarvis")
    ):
        return "projects"
    if any(k in low for k in ("birthday", "anniversary", "deadline", "exam date", "born on", "important date")):
        return "important_dates"
    if any(k in low for k in ("university", "college", "degree", "semester", "course", "studying", "school", "gpa")):
        return "education"
    if any(k in low for k in ("wife", "husband", "partner", "brother", "sister", "mother", "father", "friend", "teammate", "colleague")):
        return "relationships"
    if any(k in low for k in ("prefer", "preference", "favorite", "favourite", "concise", "dark mode", "like ", "dislike")):
        return "preferences"
    if category == MemoryCategory.PERSONAL or any(k in low for k in ("my name is", "i live in", "i am from", "my age", "call me")):
        return "personal_info"
    return "general"


def _parse_iso_age_days(iso_ts: str) -> float:
    try:
        dt = datetime.fromisoformat(iso_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)
    except Exception:
        return 0.0


class SQLiteMemoryStore:
    """Local-first SQLite structured + vector memory store with ACID deletion and backups."""

    def __init__(
        self,
        db_path: str = "data/memory.db",
        embedder: Optional[LocalEmbedder] = None,
        dedup_threshold: float = 0.90,
        min_relevance: float = 0.35,
        default_enabled: bool = True,
    ) -> None:
        self.db_path = Path(db_path)
        self.embedder = embedder or LocalEmbedder()
        self.dedup_threshold = dedup_threshold
        self.min_relevance = min_relevance
        self._lock = asyncio.Lock()
        self._enabled = default_enabled
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '',
                    personality_id TEXT NOT NULL DEFAULT 'jarvis',
                    speaker_id TEXT NOT NULL DEFAULT 'owner',
                    trusted INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 0.9,
                    importance REAL NOT NULL DEFAULT 0.6,
                    is_confirmed INTEGER NOT NULL DEFAULT 1,
                    superseded_by TEXT DEFAULT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    last_accessed_at TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    memory_id TEXT PRIMARY KEY REFERENCES memories(id) ON DELETE CASCADE,
                    model TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    root_path TEXT NOT NULL UNIQUE,
                    technologies_json TEXT NOT NULL DEFAULT '[]',
                    progress_summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    personality_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    tool_name TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    verified_result TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversation_summaries (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    personality_id TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    message_range TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute(
                "SELECT value FROM memory_settings WHERE key = 'enabled'"
            ).fetchone()
            if row is not None:
                self._enabled = row["value"] == "1"
            else:
                conn.execute(
                    "INSERT INTO memory_settings (key, value) VALUES ('enabled', ?)",
                    ("1" if self._enabled else "0",),
                )
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    async def set_enabled(self, enabled: bool) -> bool:
        async with self._lock:
            self._enabled = enabled
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO memory_settings (key, value) VALUES ('enabled', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    ("1" if enabled else "0",),
                )
        return self._enabled

    @staticmethod
    def _row_to_entry(row: sqlite3.Row, score: float = 0.0) -> MemoryEntry:
        return MemoryEntry(
            id=row["id"],
            category=MemoryCategory(row["category"]),
            content=row["content"],
            source_type=row["source_type"],
            source_ref=row["source_ref"],
            personality_id=row["personality_id"],
            speaker_id=row["speaker_id"],
            trusted=bool(row["trusted"]),
            confidence=float(row["confidence"]),
            importance=float(row["importance"]),
            is_confirmed=bool(row["is_confirmed"]),
            superseded_by=row["superseded_by"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            last_accessed_at=row["last_accessed_at"],
            access_count=int(row["access_count"]),
            metadata=json.loads(row["metadata_json"] or "{}"),
            score=score,
        )

    # --- `MemoryStore` Protocol compatibility ---

    async def store(self, record: MemoryRecord) -> None:
        if not record.trusted:
            logger.warning("Rejected untrusted MemoryRecord %s", record.record_id)
            return
        cat = MemoryCategory(record.metadata.get("category", "semantic"))
        await self.remember(
            content=record.content,
            category=cat,
            source_type="protocol_store",
            source_ref=record.record_id,
            speaker_id=record.speaker_id,
            trusted=record.trusted,
            metadata=record.metadata,
        )

    async def recall(self, query: str, limit: int = 5) -> List[MemoryRecord]:
        entries = await self.search(query, limit=limit)
        return [
            MemoryRecord(
                record_id=e.id,
                content=e.content,
                tags=[e.category.value],
                metadata=e.metadata,
                trusted=e.trusted,
                speaker_id=e.speaker_id,
            )
            for e in entries
        ]

    # --- Core Memory Operations ---

    async def remember(
        self,
        content: str,
        *,
        category: MemoryCategory = MemoryCategory.SEMANTIC,
        source_type: str = "user_explicit",
        source_ref: str = "",
        personality_id: str = "jarvis",
        speaker_id: str = "owner",
        trusted: bool = True,
        confidence: float = 0.9,
        importance: float = 0.65,
        is_confirmed: bool = True,
        supersede_similar: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[MemoryEntry], str]:
        """Validate, embed, deduplicate, and persist a memory entry."""
        if not self._enabled:
            return None, "Memory is currently disabled."

        ok, reason = validate_memory_candidate(content, trusted=trusted)
        if not ok:
            return None, reason

        cleaned = " ".join(content.strip().split())
        vec = await self.embedder.embed(cleaned)
        model_name = self.embedder.backend_name
        now = _now_iso()

        async with self._lock:
            with self._connect() as conn:
                # Check existing active memories of same category for dedup/conflict
                rows = conn.execute(
                    """
                    SELECT m.*, e.vector, e.dim
                    FROM memories m
                    JOIN memory_embeddings e ON m.id = e.memory_id
                    WHERE m.superseded_by IS NULL AND m.category = ?
                    """,
                    (category.value,),
                ).fetchall()

                best_sim = -1.0
                best_row = None
                for row in rows:
                    if int(row["dim"]) != int(vec.size):
                        continue
                    stored_vec = np.frombuffer(row["vector"], dtype=np.float32)
                    sim = float(np.dot(vec, stored_vec))
                    if sim > best_sim:
                        best_sim = sim
                        best_row = row

                # Exact/near duplicate -> refresh instead of duplicating
                if best_row is not None and best_sim >= self.dedup_threshold and not supersede_similar:
                    conn.execute(
                        """
                        UPDATE memories
                        SET updated_at = ?, last_accessed_at = ?,
                            confidence = MAX(confidence, ?),
                            is_confirmed = MAX(is_confirmed, ?)
                        WHERE id = ?
                        """,
                        (now, now, confidence, int(is_confirmed), best_row["id"]),
                    )
                    updated_row = conn.execute(
                        "SELECT * FROM memories WHERE id = ?",
                        (best_row["id"],),
                    ).fetchone()
                    return self._row_to_entry(updated_row, score=best_sim), "deduplicated"

                new_id = uuid.uuid4().hex[:12]
                conn.execute(
                    """
                    INSERT INTO memories (
                        id, category, content, source_type, source_ref, personality_id,
                        speaker_id, trusted, confidence, importance, is_confirmed,
                        superseded_by, created_at, updated_at, last_accessed_at,
                        access_count, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, 0, ?)
                    """,
                    (
                        new_id,
                        category.value,
                        cleaned,
                        source_type,
                        source_ref,
                        personality_id,
                        speaker_id,
                        1,
                        float(confidence),
                        float(importance),
                        int(is_confirmed),
                        now,
                        now,
                        now,
                        json.dumps(metadata or {}),
                    ),
                )
                conn.execute(
                    "INSERT INTO memory_embeddings (memory_id, model, dim, vector) VALUES (?, ?, ?, ?)",
                    (new_id, model_name, int(vec.size), vec.tobytes()),
                )

                # Supersede conflicting/older preference if requested or high-overlap update
                if supersede_similar and best_row is not None and best_sim >= 0.55:
                    conn.execute(
                        "UPDATE memories SET superseded_by = ?, updated_at = ? WHERE id = ?",
                        (new_id, now, best_row["id"]),
                    )

                created_row = conn.execute(
                    "SELECT * FROM memories WHERE id = ?",
                    (new_id,),
                ).fetchone()
                return self._row_to_entry(created_row, score=1.0), "created"

    async def search(
        self,
        query: str,
        *,
        limit: int = 6,
        category: Optional[MemoryCategory] = None,
        min_relevance: Optional[float] = None,
    ) -> List[MemoryEntry]:
        """Semantic + metadata-ranked memory retrieval."""
        if not self._enabled or not query.strip():
            return []

        q_vec = await self.embedder.embed(query)
        thresh = self.min_relevance if min_relevance is None else min_relevance
        now = _now_iso()

        async with self._lock:
            with self._connect() as conn:
                sql = (
                    "SELECT m.*, e.vector, e.dim FROM memories m "
                    "JOIN memory_embeddings e ON m.id = e.memory_id "
                    "WHERE m.superseded_by IS NULL AND m.trusted = 1"
                )
                params: list = []
                if category is not None:
                    sql += " AND m.category = ?"
                    params.append(category.value)

                rows = conn.execute(sql, params).fetchall()
                scored: List[MemoryEntry] = []
                q_words = set(query.lower().split())

                for row in rows:
                    if int(row["dim"]) == int(q_vec.size):
                        vec = np.frombuffer(row["vector"], dtype=np.float32)
                        sim = max(0.0, float(np.dot(q_vec, vec)))
                    else:
                        # Lexical fallback if embedding dimensions changed
                        m_words = set(row["content"].lower().split())
                        sim = len(q_words & m_words) / max(1, len(q_words))

                    if sim < thresh:
                        continue

                    age_days = _parse_iso_age_days(row["updated_at"])
                    recency = 1.0 / (1.0 + 0.05 * age_days)
                    importance = float(row["importance"])
                    confidence = float(row["confidence"])
                    rank_score = (0.55 * sim) + (0.20 * importance) + (0.15 * recency) + (0.10 * confidence)
                    scored.append(self._row_to_entry(row, score=rank_score))

                scored.sort(key=lambda e: e.score, reverse=True)
                top = scored[:limit]

                for entry in top:
                    conn.execute(
                        "UPDATE memories SET last_accessed_at = ?, access_count = access_count + 1 WHERE id = ?",
                        (now, entry.id),
                    )
                return top

    async def list_memories(
        self,
        *,
        category: Optional[MemoryCategory] = None,
        include_superseded: bool = False,
        limit: int = 50,
    ) -> List[MemoryEntry]:
        async with self._lock:
            with self._connect() as conn:
                sql = "SELECT * FROM memories WHERE 1=1"
                params: list = []
                if not include_superseded:
                    sql += " AND superseded_by IS NULL"
                if category is not None:
                    sql += " AND category = ?"
                    params.append(category.value)
                sql += " ORDER BY updated_at DESC LIMIT ?"
                params.append(limit)
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_entry(r) for r in rows]

    async def update_memory(self, memory_id: str, new_content: str) -> Optional[MemoryEntry]:
        return await self.update_memory_entry(memory_id, content=new_content)

    async def update_memory_entry(
        self,
        memory_id: str,
        *,
        content: Optional[str] = None,
        category: Optional[MemoryCategory] = None,
        ui_category: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Optional[MemoryEntry]:
        cleaned: Optional[str] = None
        vec: Optional[np.ndarray] = None
        if content is not None:
            ok, reason = validate_memory_candidate(content, trusted=True)
            if not ok:
                raise ValueError(reason)
            cleaned = " ".join(content.strip().split())
            vec = await self.embedder.embed(cleaned)

        now = _now_iso()
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if row is None:
                    return None

                try:
                    meta = json.loads(row["metadata_json"] or "{}")
                    if not isinstance(meta, dict):
                        meta = {}
                except Exception:
                    meta = {}

                if ui_category is not None:
                    norm_ui = ui_category.strip().lower()
                    if norm_ui in UI_MEMORY_CATEGORIES:
                        meta["ui_category"] = norm_ui
                if pinned is not None:
                    meta["pinned"] = bool(pinned)

                next_content = cleaned if cleaned is not None else row["content"]
                next_category = category.value if category is not None else row["category"]
                next_importance = (
                    max(float(row["importance"]), 0.92)
                    if pinned is True
                    else (min(float(row["importance"]), 0.75) if pinned is False else float(row["importance"]))
                )

                conn.execute(
                    """
                    UPDATE memories
                    SET content = ?, category = ?, importance = ?, metadata_json = ?, updated_at = ?, is_confirmed = 1
                    WHERE id = ?
                    """,
                    (
                        next_content,
                        next_category,
                        next_importance,
                        json.dumps(meta, ensure_ascii=False),
                        now,
                        memory_id,
                    ),
                )
                if vec is not None:
                    conn.execute(
                        "UPDATE memory_embeddings SET model = ?, dim = ?, vector = ? WHERE memory_id = ?",
                        (self.embedder.backend_name, int(vec.size), vec.tobytes(), memory_id),
                    )
                updated = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
                return self._row_to_entry(updated)

    async def delete_memory(self, memory_id: str) -> bool:
        async with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                return cur.rowcount > 0

    async def delete_memories(self, memory_ids: List[str]) -> int:
        ids = [str(mid).strip() for mid in memory_ids if str(mid).strip()]
        if not ids:
            return 0
        async with self._lock:
            with self._connect() as conn:
                placeholders = ",".join("?" for _ in ids)
                cur = conn.execute(f"DELETE FROM memories WHERE id IN ({placeholders})", ids)
                return cur.rowcount

    async def clear_by_ui_category(self, ui_category: str) -> int:
        target = ui_category.strip().lower()
        entries = await self.list_memories(limit=2000)
        to_delete = [
            m.id
            for m in entries
            if infer_ui_category(m.category, m.content, m.metadata) == target
        ]
        return await self.delete_memories(to_delete)

    async def clear_all_memories_only(self) -> int:
        """Delete permanent memories & embeddings while preserving conversations, projects, and task records."""
        async with self._lock:
            with self._connect() as conn:
                cnt = conn.execute("DELETE FROM memories").rowcount
                return cnt

    async def export_memories_payload(self) -> Dict[str, Any]:
        entries = await self.list_memories(include_superseded=False, limit=2000)
        return {
            "version": 1,
            "exported_at": _now_iso(),
            "enabled": self._enabled,
            "memories": [
                {
                    "id": m.id,
                    "content": m.content,
                    "category": m.category.value,
                    "ui_category": infer_ui_category(m.category, m.content, m.metadata),
                    "pinned": bool(m.metadata.get("pinned", False)),
                    "source_type": m.source_type,
                    "source_ref": m.source_ref,
                    "personality_id": m.personality_id,
                    "confidence": m.confidence,
                    "importance": m.importance,
                    "created_at": m.created_at,
                    "updated_at": m.updated_at,
                }
                for m in entries
            ],
        }

    async def import_memories_payload(self, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        imported = 0
        skipped = 0
        errors: List[str] = []
        for idx, raw in enumerate(items[:500]):
            if not isinstance(raw, dict):
                skipped += 1
                continue
            content = str(raw.get("content") or "").strip()
            if not content:
                skipped += 1
                continue
            raw_cat = str(raw.get("category") or "personal").strip().lower()
            try:
                cat = MemoryCategory(raw_cat)
            except ValueError:
                cat = MemoryCategory.SEMANTIC
            ui_cat = str(raw.get("ui_category") or "").strip().lower()
            meta: Dict[str, Any] = {}
            if ui_cat in UI_MEMORY_CATEGORIES:
                meta["ui_category"] = ui_cat
            if raw.get("pinned"):
                meta["pinned"] = True
            entry, msg = await self.remember(
                content,
                category=cat,
                source_type="dashboard_import",
                personality_id=str(raw.get("personality_id") or "jarvis"),
                trusted=True,
                metadata=meta,
            )
            if entry is not None:
                imported += 1
            else:
                skipped += 1
                if len(errors) < 5:
                    errors.append(f"Item {idx + 1}: {msg}")
        return {"imported": imported, "skipped": skipped, "errors": errors}

    async def forget_topic(self, topic: str) -> int:
        """Delete all memories & summaries matching a topic (semantic + keyword)."""
        matches = await self.search(topic, limit=100, min_relevance=0.25)
        match_ids = {m.id for m in matches}
        topic_low = topic.lower().strip()

        async with self._lock:
            with self._connect() as conn:
                all_rows = conn.execute("SELECT id, content FROM memories").fetchall()
                for row in all_rows:
                    if topic_low in row["content"].lower():
                        match_ids.add(row["id"])
                for mid in match_ids:
                    conn.execute("DELETE FROM memories WHERE id = ?", (mid,))
                conn.execute(
                    "DELETE FROM conversation_summaries WHERE LOWER(summary) LIKE ?",
                    (f"%{topic_low}%",),
                )
        return len(match_ids)

    async def delete_all(self) -> Dict[str, int]:
        """Delete all memories, embeddings, summaries, projects, and tasks."""
        async with self._lock:
            with self._connect() as conn:
                m_cnt = conn.execute("DELETE FROM memories").rowcount
                s_cnt = conn.execute("DELETE FROM conversation_summaries").rowcount
                p_cnt = conn.execute("DELETE FROM projects").rowcount
                t_cnt = conn.execute("DELETE FROM tasks").rowcount
            v_conn = self._connect()
            try:
                v_conn.isolation_level = None
                v_conn.execute("VACUUM")
            finally:
                v_conn.close()
        return {"memories": m_cnt, "summaries": s_cnt, "projects": p_cnt, "tasks": t_cnt}

    # --- Project & Task Continuity ---

    async def upsert_project(
        self,
        name: str,
        root_path: str,
        technologies: Optional[List[str]] = None,
        progress_summary: str = "",
        status: str = "active",
    ) -> ProjectRecord:
        now = _now_iso()
        async with self._lock:
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT * FROM projects WHERE root_path = ?", (root_path,)
                ).fetchone()
                if existing:
                    pid = existing["id"]
                    techs = technologies if technologies is not None else json.loads(existing["technologies_json"])
                    prog = progress_summary or existing["progress_summary"]
                    conn.execute(
                        "UPDATE projects SET name = ?, technologies_json = ?, progress_summary = ?, status = ?, updated_at = ? WHERE id = ?",
                        (name, json.dumps(techs), prog, status, now, pid),
                    )
                else:
                    pid = uuid.uuid4().hex[:10]
                    techs = technologies or []
                    conn.execute(
                        "INSERT INTO projects (id, name, root_path, technologies_json, progress_summary, status, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (pid, name, root_path, json.dumps(techs), progress_summary, status, now),
                    )
                return ProjectRecord(
                    id=pid,
                    name=name,
                    root_path=root_path,
                    technologies=techs,
                    progress_summary=progress_summary,
                    status=status,
                    updated_at=now,
                )

    async def list_projects(self, limit: int = 20) -> List[ProjectRecord]:
        async with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM projects ORDER BY updated_at DESC LIMIT ?", (limit,)
                ).fetchall()
                return [
                    ProjectRecord(
                        id=r["id"],
                        name=r["name"],
                        root_path=r["root_path"],
                        technologies=json.loads(r["technologies_json"]),
                        progress_summary=r["progress_summary"],
                        status=r["status"],
                        updated_at=r["updated_at"],
                    )
                    for r in rows
                ]

    async def record_task(
        self,
        *,
        session_id: str,
        personality_id: str,
        description: str,
        tool_name: str = "",
        status: str = "completed",
        verified_result: str = "",
    ) -> TaskRecord:
        tid = uuid.uuid4().hex[:10]
        now = _now_iso()
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO tasks (id, session_id, personality_id, description, tool_name, status, verified_result, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (tid, session_id, personality_id, description, tool_name, status, verified_result[:500], now, now),
                )
        return TaskRecord(
            id=tid,
            session_id=session_id,
            personality_id=personality_id,
            description=description,
            tool_name=tool_name,
            status=status,
            verified_result=verified_result[:500],
            created_at=now,
            updated_at=now,
        )

    async def list_tasks(self, status: Optional[str] = None, limit: int = 20) -> List[TaskRecord]:
        async with self._lock:
            with self._connect() as conn:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM tasks WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                        (status, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM tasks ORDER BY updated_at DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [
                    TaskRecord(
                        id=r["id"],
                        session_id=r["session_id"],
                        personality_id=r["personality_id"],
                        description=r["description"],
                        tool_name=r["tool_name"],
                        status=r["status"],
                        verified_result=r["verified_result"],
                        created_at=r["created_at"],
                        updated_at=r["updated_at"],
                    )
                    for r in rows
                ]

    async def save_conversation_summary(
        self,
        session_id: str,
        personality_id: str,
        summary: str,
        message_range: str = "",
    ) -> str:
        sid = uuid.uuid4().hex[:10]
        now = _now_iso()
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO conversation_summaries (id, session_id, personality_id, summary, message_range, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (sid, session_id, personality_id, summary, message_range, now),
                )
        return sid

    async def list_recent_summaries(self, limit: int = 10) -> List[Dict[str, Any]]:
        async with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM conversation_summaries ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]

    # --- Export, Backup, Restore, Stats ---

    async def get_stats(self) -> Dict[str, Any]:
        async with self._lock:
            with self._connect() as conn:
                mem_count = conn.execute("SELECT COUNT(*) FROM memories WHERE superseded_by IS NULL").fetchone()[0]
                emb_count = conn.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0]
                proj_count = conn.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
                task_count = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
                sum_count = conn.execute("SELECT COUNT(*) FROM conversation_summaries").fetchone()[0]
        size_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0
        return {
            "enabled": self._enabled,
            "db_path": str(self.db_path),
            "db_size_kb": size_kb,
            "active_memories": mem_count,
            "embeddings": emb_count,
            "projects": proj_count,
            "tasks": task_count,
            "summaries": sum_count,
        }

    def inspect_embedding_index(self) -> Dict[str, Any]:
        """Inspect distinct stored embedding models and vector dimensions without modifying memories."""
        if not self.db_path.exists():
            return {"total_vectors": 0, "models": []}
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT model, dim, COUNT(*) AS cnt FROM memory_embeddings GROUP BY model, dim"
                ).fetchall()
                total = sum(int(r["cnt"]) for r in rows)
                return {
                    "total_vectors": total,
                    "models": [
                        {"model": str(r["model"]), "dim": int(r["dim"]), "count": int(r["cnt"])}
                        for r in rows
                    ],
                }
        except Exception:
            return {"total_vectors": 0, "models": []}

    async def export_json(self, output_path: str) -> Path:
        memories = await self.list_memories(include_superseded=True, limit=10000)
        projects = await self.list_projects(limit=500)
        tasks = await self.list_tasks(limit=1000)
        summaries = await self.list_recent_summaries(limit=500)
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "exported_at": _now_iso(),
            "memories": [
                {
                    "id": m.id,
                    "category": m.category.value,
                    "content": m.content,
                    "source_type": m.source_type,
                    "personality_id": m.personality_id,
                    "confidence": m.confidence,
                    "importance": m.importance,
                    "is_confirmed": m.is_confirmed,
                    "superseded_by": m.superseded_by,
                    "created_at": m.created_at,
                    "updated_at": m.updated_at,
                }
                for m in memories
            ],
            "projects": [p.__dict__ for p in projects],
            "tasks": [t.__dict__ for t in tasks],
            "summaries": summaries,
        }
        dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return dest

    async def backup_db(self, backup_path: str) -> Path:
        dest = Path(backup_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        async with self._lock:
            with self._connect() as src, sqlite3.connect(str(dest)) as dst:
                src.backup(dst)
        return dest

    async def restore_db(self, backup_path: str) -> None:
        src_path = Path(backup_path)
        if not src_path.is_file():
            raise FileNotFoundError(f"Backup file not found: {src_path}")
        async with self._lock:
            with sqlite3.connect(str(src_path)) as src, self._connect() as dst:
                src.backup(dst)
        self._init_db()
