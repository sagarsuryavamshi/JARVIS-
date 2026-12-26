"""Local SQLite persistent multi-conversation store for Phase 9.6 desktop chat management."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def derive_auto_title(text: str, max_len: int = 52) -> str:
    """Create a concise readable title from the user's opening prompt."""
    cleaned = re.sub(r"```[\s\S]*?```", " ", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[#*_`~>\n\r\t]+", " ", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", 1)[0].strip()
    return f"{cut or cleaned[: max_len - 1]}…"


@dataclass
class StoredMessage:
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    speaker: str
    personality_id: str
    content: str
    created_at: str
    seq: int
    tools_used: List[str] = field(default_factory=list)
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    latency_ms: Optional[float] = None
    parent_version_id: Optional[str] = None
    error: Optional[str] = None
    stopped: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "speaker": self.speaker,
            "personality_id": self.personality_id,
            "content": self.content,
            "timestamp": self.created_at,
            "seq": self.seq,
            "toolsUsed": self.tools_used,
            "attachments": self.attachments,
            "sources": self.sources,
            "latencyMs": self.latency_ms,
            "parentVersionId": self.parent_version_id,
            "error": self.error,
            "stopped": self.stopped,
        }


@dataclass
class ConversationSummary:
    id: str
    title: str
    is_auto_title: bool
    pinned: bool
    archived: bool
    personality_id: str
    created_at: str
    updated_at: str
    message_count: int = 0
    preview: str = ""
    last_speaker: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "is_auto_title": self.is_auto_title,
            "pinned": self.pinned,
            "archived": self.archived,
            "temporary": False,
            "personality_id": self.personality_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "message_count": self.message_count,
            "preview": self.preview,
            "last_speaker": self.last_speaker,
        }


class ConversationStore:
    """Platform-independent SQLite storage for multiple independent conversations.

    Temporary chats are NEVER stored in this database.
    """

    def __init__(self, db_path: str = "data/conversations.db") -> None:
        self.db_path = Path(db_path)
        self._lock = asyncio.Lock()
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
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    is_auto_title INTEGER NOT NULL DEFAULT 1,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    archived INTEGER NOT NULL DEFAULT 0,
                    personality_id TEXT NOT NULL DEFAULT 'jarvis',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    speaker TEXT NOT NULL,
                    personality_id TEXT NOT NULL DEFAULT 'jarvis',
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    tools_used_json TEXT NOT NULL DEFAULT '[]',
                    attachments_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    latency_ms REAL DEFAULT NULL,
                    parent_version_id TEXT DEFAULT NULL,
                    error TEXT DEFAULT NULL,
                    stopped INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_conv_messages_cid_seq
                    ON conversation_messages(conversation_id, seq);
                CREATE TABLE IF NOT EXISTS conversation_preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(conversation_messages)").fetchall()
            }
            if "sources_json" not in cols:
                conn.execute(
                    "ALTER TABLE conversation_messages ADD COLUMN sources_json TEXT NOT NULL DEFAULT '[]'"
                )
            defaults = {
                "restore_last_conversation": "true",
                "last_conversation_id": "",
                "auto_speak_replies": "false",
                "show_timestamps": "false",
            }
            for k, v in defaults.items():
                conn.execute(
                    "INSERT OR IGNORE INTO conversation_preferences (key, value) VALUES (?, ?)",
                    (k, v),
                )
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> StoredMessage:
        return StoredMessage(
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=row["role"],
            speaker=row["speaker"],
            personality_id=row["personality_id"],
            content=row["content"],
            created_at=row["created_at"],
            seq=int(row["seq"]),
            tools_used=json.loads(row["tools_used_json"] or "[]"),
            attachments=json.loads(row["attachments_json"] or "[]"),
            sources=json.loads(row["sources_json"] or "[]") if "sources_json" in row.keys() else [],
            latency_ms=float(row["latency_ms"]) if row["latency_ms"] is not None else None,
            parent_version_id=row["parent_version_id"],
            error=row["error"],
            stopped=bool(row["stopped"]),
        )

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> ConversationSummary:
        return ConversationSummary(
            id=row["id"],
            title=row["title"],
            is_auto_title=bool(row["is_auto_title"]),
            pinned=bool(row["pinned"]),
            archived=bool(row["archived"]),
            personality_id=row["personality_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            message_count=int(row["message_count"] or 0),
            preview=str(row["preview"] or ""),
            last_speaker=str(row["last_speaker"] or ""),
        )

    async def create_conversation(
        self,
        *,
        conversation_id: Optional[str] = None,
        title: str = "New Chat",
        personality_id: str = "jarvis",
        is_auto_title: bool = True,
    ) -> ConversationSummary:
        cid = (conversation_id or f"conv-{uuid.uuid4().hex[:12]}").strip()
        now = _now_iso()
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO conversations
                        (id, title, is_auto_title, pinned, archived, personality_id, created_at, updated_at)
                    VALUES (?, ?, ?, 0, 0, ?, ?, ?)
                    """,
                    (cid, title.strip() or "New Chat", int(is_auto_title), personality_id, now, now),
                )
                row = self._fetch_summary_row(conn, cid)
                assert row is not None
                return self._row_to_summary(row)

    @staticmethod
    def _fetch_summary_row(conn: sqlite3.Connection, conversation_id: str) -> Optional[sqlite3.Row]:
        return conn.execute(
            """
            SELECT c.*,
                   (SELECT COUNT(*) FROM conversation_messages m WHERE m.conversation_id = c.id) AS message_count,
                   (SELECT SUBSTR(m.content, 1, 120) FROM conversation_messages m WHERE m.conversation_id = c.id ORDER BY m.seq DESC LIMIT 1) AS preview,
                   (SELECT m.speaker FROM conversation_messages m WHERE m.conversation_id = c.id ORDER BY m.seq DESC LIMIT 1) AS last_speaker
            FROM conversations c
            WHERE c.id = ?
            """,
            (conversation_id,),
        ).fetchone()

    async def ensure_conversation(
        self,
        conversation_id: str,
        *,
        personality_id: str = "jarvis",
        title: str = "New Chat",
    ) -> ConversationSummary:
        async with self._lock:
            with self._connect() as conn:
                row = self._fetch_summary_row(conn, conversation_id)
                if row is not None:
                    return self._row_to_summary(row)
                now = _now_iso()
                conn.execute(
                    """
                    INSERT INTO conversations
                        (id, title, is_auto_title, pinned, archived, personality_id, created_at, updated_at)
                    VALUES (?, ?, 1, 0, 0, ?, ?, ?)
                    """,
                    (conversation_id, title, personality_id, now, now),
                )
                row = self._fetch_summary_row(conn, conversation_id)
                assert row is not None
                return self._row_to_summary(row)

    async def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        async with self._lock:
            with self._connect() as conn:
                row = self._fetch_summary_row(conn, conversation_id)
                if row is None:
                    return None
                msgs = conn.execute(
                    "SELECT * FROM conversation_messages WHERE conversation_id = ? ORDER BY seq ASC",
                    (conversation_id,),
                ).fetchall()
                return {
                    "conversation": self._row_to_summary(row).to_dict(),
                    "messages": [self._row_to_message(m).to_dict() for m in msgs],
                }

    async def list_conversations(
        self,
        *,
        query: str = "",
        include_archived: bool = True,
        limit: int = 120,
    ) -> List[ConversationSummary]:
        q = query.strip()
        async with self._lock:
            with self._connect() as conn:
                params: List[Any] = []
                where: List[str] = []
                if not include_archived:
                    where.append("c.archived = 0")
                if q:
                    like = f"%{q}%"
                    where.append(
                        "(LOWER(c.title) LIKE LOWER(?) OR EXISTS ("
                        "SELECT 1 FROM conversation_messages m "
                        "WHERE m.conversation_id = c.id AND LOWER(m.content) LIKE LOWER(?)"
                        "))"
                    )
                    params.extend([like, like])
                where_sql = f"WHERE {' AND '.join(where)}" if where else ""
                sql = f"""
                    SELECT c.*,
                           (SELECT COUNT(*) FROM conversation_messages m WHERE m.conversation_id = c.id) AS message_count,
                           (SELECT SUBSTR(m.content, 1, 120) FROM conversation_messages m WHERE m.conversation_id = c.id ORDER BY m.seq DESC LIMIT 1) AS preview,
                           (SELECT m.speaker FROM conversation_messages m WHERE m.conversation_id = c.id ORDER BY m.seq DESC LIMIT 1) AS last_speaker
                    FROM conversations c
                    {where_sql}
                    ORDER BY c.archived ASC, c.pinned DESC, c.updated_at DESC
                    LIMIT ?
                """
                params.append(int(limit))
                rows = conn.execute(sql, params).fetchall()
                return [self._row_to_summary(r) for r in rows]

    async def update_conversation(
        self,
        conversation_id: str,
        *,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
        archived: Optional[bool] = None,
        personality_id: Optional[str] = None,
    ) -> Optional[ConversationSummary]:
        async with self._lock:
            with self._connect() as conn:
                existing = conn.execute("SELECT id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
                if existing is None:
                    return None
                updates: List[str] = []
                params: List[Any] = []
                if title is not None:
                    updates.extend(["title = ?", "is_auto_title = 0"])
                    params.append(title.strip() or "New Chat")
                if pinned is not None:
                    updates.append("pinned = ?")
                    params.append(int(bool(pinned)))
                if archived is not None:
                    updates.append("archived = ?")
                    params.append(int(bool(archived)))
                if personality_id is not None:
                    updates.append("personality_id = ?")
                    params.append(personality_id.strip().lower())
                if updates:
                    updates.append("updated_at = ?")
                    params.append(_now_iso())
                    params.append(conversation_id)
                    conn.execute(
                        f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?",
                        params,
                    )
                row = self._fetch_summary_row(conn, conversation_id)
                return self._row_to_summary(row) if row is not None else None

    async def delete_conversation(self, conversation_id: str) -> Tuple[bool, List[str]]:
        """Delete a conversation and return attachment file paths tied exclusively to it."""
        async with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT attachments_json FROM conversation_messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchall()
                attachment_ids: List[str] = []
                for row in rows:
                    try:
                        items = json.loads(row["attachments_json"] or "[]")
                        for it in items:
                            if isinstance(it, dict) and it.get("id"):
                                attachment_ids.append(str(it["id"]))
                    except Exception:
                        pass
                cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
                return cur.rowcount > 0, attachment_ids

    async def append_message(
        self,
        *,
        conversation_id: str,
        message_id: Optional[str] = None,
        role: Literal["user", "assistant"],
        speaker: str,
        personality_id: str,
        content: str,
        tools_used: Optional[List[str]] = None,
        attachments: Optional[List[Dict[str, Any]]] = None,
        sources: Optional[List[Dict[str, Any]]] = None,
        latency_ms: Optional[float] = None,
        parent_version_id: Optional[str] = None,
        error: Optional[str] = None,
        stopped: bool = False,
        created_at: Optional[str] = None,
    ) -> StoredMessage:
        mid = (message_id or f"{role}-{uuid.uuid4().hex[:12]}").strip()
        ts = created_at or _now_iso()
        async with self._lock:
            with self._connect() as conn:
                conv = conn.execute("SELECT title, is_auto_title FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
                if conv is None:
                    title = derive_auto_title(content) if role == "user" else "New Chat"
                    conn.execute(
                        """
                        INSERT INTO conversations
                            (id, title, is_auto_title, pinned, archived, personality_id, created_at, updated_at)
                        VALUES (?, ?, 1, 0, 0, ?, ?, ?)
                        """,
                        (conversation_id, title, personality_id, ts, ts),
                    )
                else:
                    if role == "user" and bool(conv["is_auto_title"]):
                        msg_cnt_row = conn.execute(
                            "SELECT COUNT(*) AS n FROM conversation_messages WHERE conversation_id = ? AND role = 'user'",
                            (conversation_id,),
                        ).fetchone()
                        if msg_cnt_row and int(msg_cnt_row["n"]) == 0:
                            auto = derive_auto_title(content)
                            conn.execute(
                                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                                (auto, ts, conversation_id),
                            )

                existing = conn.execute("SELECT seq FROM conversation_messages WHERE id = ?", (mid,)).fetchone()
                if existing is not None:
                    seq = int(existing["seq"])
                    conn.execute(
                        """
                        UPDATE conversation_messages
                        SET speaker = ?, personality_id = ?, content = ?, tools_used_json = ?,
                            attachments_json = ?, sources_json = ?, latency_ms = ?, error = ?, stopped = ?
                        WHERE id = ?
                        """,
                        (
                            speaker,
                            personality_id,
                            content,
                            json.dumps(tools_used or []),
                            json.dumps(attachments or []),
                            json.dumps(sources or []),
                            latency_ms,
                            error,
                            int(stopped),
                            mid,
                        ),
                    )
                else:
                    seq_row = conn.execute(
                        "SELECT COALESCE(MAX(seq), 0) + 1 AS next_seq FROM conversation_messages WHERE conversation_id = ?",
                        (conversation_id,),
                    ).fetchone()
                    seq = int(seq_row["next_seq"]) if seq_row else 1
                    conn.execute(
                        """
                        INSERT INTO conversation_messages
                            (id, conversation_id, role, speaker, personality_id, content, created_at, seq,
                             tools_used_json, attachments_json, sources_json, latency_ms, parent_version_id, error, stopped)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            mid,
                            conversation_id,
                            role,
                            speaker,
                            personality_id,
                            content,
                            ts,
                            seq,
                            json.dumps(tools_used or []),
                            json.dumps(attachments or []),
                            json.dumps(sources or []),
                            latency_ms,
                            parent_version_id,
                            error,
                            int(stopped),
                        ),
                    )
                conn.execute(
                    "UPDATE conversations SET updated_at = ?, personality_id = ? WHERE id = ?",
                    (ts, personality_id, conversation_id),
                )
                return StoredMessage(
                    id=mid,
                    conversation_id=conversation_id,
                    role=role,
                    speaker=speaker,
                    personality_id=personality_id,
                    content=content,
                    created_at=ts,
                    seq=seq,
                    tools_used=list(tools_used or []),
                    attachments=list(attachments or []),
                    sources=list(sources or []),
                    latency_ms=latency_ms,
                    parent_version_id=parent_version_id,
                    error=error,
                    stopped=stopped,
                )

    async def rewind_before_or_after(
        self,
        conversation_id: str,
        target_message_id: str,
        *,
        inclusive: bool = False,
    ) -> Optional[StoredMessage]:
        """Truncate messages from/after target_message_id cleanly for edit-resend or regenerate."""
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM conversation_messages WHERE id = ? AND conversation_id = ?",
                    (target_message_id, conversation_id),
                ).fetchone()
                if row is None:
                    return None
                seq = int(row["seq"])
                op = ">=" if inclusive else ">"
                conn.execute(
                    f"DELETE FROM conversation_messages WHERE conversation_id = ? AND seq {op} ?",
                    (conversation_id, seq),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (_now_iso(), conversation_id),
                )
                return self._row_to_message(row)

    async def export_conversation(self, conversation_id: str, fmt: str = "markdown") -> Optional[Tuple[str, str]]:
        """Export conversation as formatted Markdown or plain text. Returns (filename, text)."""
        data = await self.get_conversation(conversation_id)
        if data is None:
            return None
        conv = data["conversation"]
        msgs = data["messages"]
        safe_title = re.sub(r"[^a-zA-Z0-9._-]+", "_", conv["title"]).strip("_") or conversation_id

        if fmt.lower() in ("txt", "text", "plain"):
            lines = [
                f"{conv['title']}",
                f"Exported: {_now_iso()}",
                "=" * min(60, max(20, len(conv["title"]))),
                "",
            ]
            for m in msgs:
                lines.append(f"[{m['timestamp']}] {m['speaker']}:")
                if m.get("attachments"):
                    names = ", ".join(a.get("name", "file") for a in m["attachments"])
                    lines.append(f"  Attachments: {names}")
                lines.append(m["content"])
                lines.append("")
            return f"{safe_title}.txt", "\n".join(lines).strip() + "\n"

        lines = [
            f"# {conv['title']}",
            "",
            f"- **Conversation ID:** `{conv['id']}`",
            f"- **Created:** {conv['created_at']}",
            f"- **Updated:** {conv['updated_at']}",
            "",
            "---",
            "",
        ]
        for m in msgs:
            lines.append(f"### {m['speaker']}  <sub>{m['timestamp']}</sub>")
            lines.append("")
            if m.get("attachments"):
                att_str = ", ".join(f"`{a.get('name', 'file')}`" for a in m["attachments"])
                lines.append(f"> Attachments: {att_str}")
                lines.append("")
            lines.append(m["content"] or "")
            if m.get("toolsUsed"):
                lines.append("")
                lines.append(f"_Tools used: {', '.join(m['toolsUsed'])}_")
            lines.append("")
        return f"{safe_title}.md", "\n".join(lines).strip() + "\n"

    async def get_preferences(self) -> Dict[str, Any]:
        async with self._lock:
            with self._connect() as conn:
                rows = conn.execute("SELECT key, value FROM conversation_preferences").fetchall()
                raw = {r["key"]: r["value"] for r in rows}
                return {
                    "restore_last_conversation": raw.get("restore_last_conversation", "true") == "true",
                    "last_conversation_id": raw.get("last_conversation_id", ""),
                    "auto_speak_replies": raw.get("auto_speak_replies", "false") == "true",
                    "show_timestamps": raw.get("show_timestamps", "false") == "true",
                }

    async def update_preferences(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        async with self._lock:
            with self._connect() as conn:
                for key in ("restore_last_conversation", "last_conversation_id", "auto_speak_replies", "show_timestamps"):
                    if key in updates and updates[key] is not None:
                        val = updates[key]
                        s_val = ("true" if val else "false") if isinstance(val, bool) else str(val)
                        conn.execute(
                            "INSERT INTO conversation_preferences (key, value) VALUES (?, ?) "
                            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                            (key, s_val),
                        )
        return await self.get_preferences()
