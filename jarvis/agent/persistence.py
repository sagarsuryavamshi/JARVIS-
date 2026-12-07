"""SQLite checkpoint persistence for autonomous multi-step agent tasks."""

from __future__ import annotations

import asyncio
import logging
import os
import sqlite3
from pathlib import Path
from typing import List, Optional

from jarvis.agent.models import AgentTask, AgentTaskState, utc_now_iso

logger = logging.getLogger("jarvis.agent.persistence")


class AgentTaskStore:
    """Persists `AgentTask` checkpoints across restarts without auto-resuming consequential steps."""

    def __init__(self, db_path: str = "data/agent_tasks.db") -> None:
        self.db_path = Path(db_path)
        self._lock = asyncio.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_tasks (
                    task_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    personality_id TEXT NOT NULL,
                    state TEXT NOT NULL,
                    objective TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Recover any tasks interrupted mid-flight by marking them PAUSED on startup
            rows = conn.execute(
                "SELECT task_id, payload_json FROM agent_tasks WHERE state IN ('RUNNING', 'PLANNING')"
            ).fetchall()
            for row in rows:
                task = AgentTask.model_validate_json(row["payload_json"])
                task.state = AgentTaskState.PAUSED
                task.add_history("checkpoint_recovery", "Paused safely after application restart.")
                conn.execute(
                    "UPDATE agent_tasks SET state = ?, payload_json = ?, updated_at = ? WHERE task_id = ?",
                    (task.state.value, task.model_dump_json(), utc_now_iso(), task.task_id),
                )
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    async def save(self, task: AgentTask) -> None:
        task.updated_at = utc_now_iso()
        payload = task.model_dump_json()
        async with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO agent_tasks (task_id, session_id, personality_id, state, objective, payload_json, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        personality_id = excluded.personality_id,
                        state = excluded.state,
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        task.task_id,
                        task.session_id,
                        task.personality_id,
                        task.state.value,
                        task.objective,
                        payload,
                        task.created_at,
                        task.updated_at,
                    ),
                )

    async def get(self, task_id: str) -> Optional[AgentTask]:
        async with self._lock:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT payload_json FROM agent_tasks WHERE task_id = ?",
                    (task_id,),
                ).fetchone()
                if row is None:
                    return None
                return AgentTask.model_validate_json(row["payload_json"])

    async def list_tasks(
        self,
        *,
        session_id: Optional[str] = None,
        state: Optional[AgentTaskState] = None,
        limit: int = 30,
    ) -> List[AgentTask]:
        async with self._lock:
            with self._connect() as conn:
                sql = "SELECT payload_json FROM agent_tasks WHERE 1=1"
                params: list = []
                if session_id is not None:
                    sql += " AND session_id = ?"
                    params.append(session_id)
                if state is not None:
                    sql += " AND state = ?"
                    params.append(state.value)
                sql += " ORDER BY updated_at DESC LIMIT ?"
                params.append(limit)
                rows = conn.execute(sql, params).fetchall()
                return [AgentTask.model_validate_json(r["payload_json"]) for r in rows]

    async def delete(self, task_id: str) -> bool:
        async with self._lock:
            with self._connect() as conn:
                cur = conn.execute("DELETE FROM agent_tasks WHERE task_id = ?", (task_id,))
                return cur.rowcount > 0
