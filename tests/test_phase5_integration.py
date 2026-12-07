"""Live Phase 5 integration tests: nomic-embed-text, cross-restart & JARVIS/FRIDAY shared memory."""

from pathlib import Path

import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.memory.models import MemoryCategory


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_shared_memory_across_restart_and_personalities(tmp_path: Path) -> None:
    db_path = tmp_path / "shared_mem.db"
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(db_path),
        memory_min_relevance=0.25,
    )

    # 1. Session 1 under JARVIS: store a personal fact
    engine1 = JarvisEngine(settings=settings)
    try:
        entry, status = await engine1.memory.remember(
            "User's favorite programming language is Rust and favorite city is Kyoto.",
            category=MemoryCategory.PERSONAL,
            personality_id="jarvis",
            trusted=True,
            importance=0.95,
        )
        assert entry is not None
        assert status == "created"
    finally:
        await engine1.shutdown()

    # 2. Simulated restart: new JarvisEngine instance switched to FRIDAY
    engine2 = JarvisEngine(settings=settings)
    try:
        await engine2.switch_personality("friday")
        reply = await engine2.chat(
            user_message="What is my favorite programming language and favorite city?",
            use_tools=False,
            option_overrides={"num_predict": 96, "temperature": 0.1},
        )
        assert reply.assistant_name == "FRIDAY"
        assert "RUST" in reply.content.upper()
        assert "KYOTO" in reply.content.upper()
    finally:
        await engine2.shutdown()
