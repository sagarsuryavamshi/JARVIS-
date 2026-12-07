"""Tests for conversation session and context window management."""

import time
import pytest

from jarvis.core.session import SessionManager


@pytest.mark.asyncio
async def test_session_lifecycle_and_context_building() -> None:
    manager = SessionManager(max_history_tokens=500, max_history_messages=10)
    session = await manager.create_session()

    await manager.append_message(session.session_id, "user", "Hello JARVIS")
    await manager.append_message(session.session_id, "assistant", "At your service, Sir.")

    ctx = await manager.build_context_messages(session.session_id, "SYSTEM")
    assert len(ctx) == 3
    assert ctx[0] == {"role": "system", "content": "SYSTEM"}
    assert ctx[1]["content"] == "Hello JARVIS"
    assert ctx[2]["content"] == "At your service, Sir."


@pytest.mark.asyncio
async def test_token_budget_trims_oldest_messages() -> None:
    manager = SessionManager(max_history_tokens=40, max_history_messages=20)
    session = await manager.create_session(session_id="trim-test")

    # Each message is ~29 tokens (100 chars // 4 + 4)
    await manager.append_message("trim-test", "user", "A" * 100)
    await manager.append_message("trim-test", "assistant", "B" * 100)
    await manager.append_message("trim-test", "user", "Latest question")

    ctx = await manager.build_context_messages("trim-test", "SYS")
    contents = [m["content"] for m in ctx]
    assert contents[0] == "SYS"
    assert "Latest question" in contents
    assert "A" * 100 not in contents


@pytest.mark.asyncio
async def test_session_clear_delete_and_eviction() -> None:
    manager = SessionManager(max_sessions=2, session_ttl_seconds=60)
    s1 = await manager.create_session(session_id="s1")
    s1.updated_at = time.time() - 10
    await manager.create_session(session_id="s2")
    await manager.create_session(session_id="s3")

    # s1 should have been evicted as oldest
    assert await manager.get_session("s1") is None
    assert await manager.get_session("s2") is not None

    await manager.append_message("s2", "user", "hi")
    assert await manager.clear_session("s2") is True
    s2 = await manager.get_session("s2")
    assert s2 is not None and s2.message_count == 0

    assert await manager.delete_session("s2") is True
    assert await manager.get_session("s2") is None
