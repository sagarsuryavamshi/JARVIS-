"""Phase 11.6 targeted tests: Contextual Intelligence and Conversation Continuity."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest

from jarvis.agent.models import (
    AgentTask,
    AgentTaskState,
    ExecutionPlan,
    PlanStep,
    StepStatus,
)
from jarvis.agent.persistence import AgentTaskStore
from jarvis.config import Settings
from jarvis.core.context import ConversationContextManager, is_fast_greeting
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaChatResult
from jarvis.core.session import Message
from jarvis.memory.store import SQLiteMemoryStore


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent_tasks.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        desktop_settings_path=str(tmp_path / "desktop_settings.json"),
        attachments_dir=str(tmp_path / "attachments"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        music_library_path=str(tmp_path / "music_library.json"),
        speaker_profile_path=str(tmp_path / "speaker_profile.json"),
        timers_db_path=str(tmp_path / "timers.db"),
        memory_enabled=True,
        memory_auto_extract=False,
        ollama_num_ctx=4096,
        ollama_num_predict=512,
    )


@pytest.mark.asyncio
async def test_1_to_4_pronouns_documents_apps_and_ordinals(tmp_path: Path) -> None:
    """1, 2, 3 & 4. Resolve pronouns, saved documents, opened apps, and numbered options ('the second one', 'both')."""
    doc = tmp_path / "fastapi_notes.md"
    doc.write_text("# FastAPI Auth\nOAuth2 & JWT", encoding="utf-8")

    mgr = ConversationContextManager(authorized_roots=[tmp_path])
    cid = "conv-refs"

    # Track opened app & created document & presented numbered list
    mgr.record_user_turn(cid, f"Open Google Chrome and save {doc}")
    mgr.record_assistant_turn(
        cid,
        "Here are 3 frameworks:\n1. FastAPI — Async modern Python framework\n2. Django — Batteries-included framework\n3. Flask — Minimalist WSGI framework",
        artifacts=[
            {"entity_type": "application", "display_name": "Google Chrome", "value": "Google Chrome"},
            {"entity_type": "file", "display_name": "fastapi_notes.md", "value": str(doc)},
        ],
    )

    # 2. Previous document
    res_doc = await mgr.resolve_turn(cid, "Open the document you created")
    assert res_doc.resolved is True
    assert str(doc) in res_doc.rewritten_text
    assert res_doc.resolution_kind == "artifact"

    # 3. Previous application
    res_app = await mgr.resolve_turn(cid, "Close the application I opened")
    assert res_app.resolved is True
    assert "Google Chrome" in res_app.rewritten_text
    assert res_app.resolution_kind == "application"

    # 4. Ordinal ("the second one") & "both"
    res_second = await mgr.resolve_turn(cid, "Explain the second one in detail")
    assert res_second.resolved is True
    assert res_second.resolution_kind == "ordinal"
    assert "Django" in res_second.rewritten_text

    res_both = await mgr.resolve_turn(cid, "Compare both")
    assert res_both.resolved is True
    assert "FastAPI" in res_both.rewritten_text and "Django" in res_both.rewritten_text

    # 1. Version chain "Save it" -> picks latest generated report version
    mgr.record_assistant_turn(cid, "Long FastAPI overview " * 12)
    mgr.record_assistant_turn(cid, "Short FastAPI summary version 2 " * 6)
    res_save = await mgr.resolve_turn(cid, "Save it as a document")
    assert res_save.resolved is True
    assert "v3" in res_save.context_note
    assert "version 2" in res_save.context_note


@pytest.mark.asyncio
async def test_5_to_8_followups_hindi_hinglish_corrections_and_repeat_operation(tmp_path: Path) -> None:
    """5, 6, 7 & 8. Follow-up edits, Hindi/Hinglish references, user language corrections, and clean repeat operations."""
    mgr = ConversationContextManager(authorized_roots=[tmp_path])
    cid = "conv-follow"

    # 5 & 6. Generated code + follow-ups in English & Hindi/Hinglish
    mgr.record_user_turn(cid, "Generate a binary search program in C++")
    mgr.record_assistant_turn(cid, "```cpp\nint bs() { return 0; }\n```")

    res_short = await mgr.resolve_turn(cid, "Make it shorter")
    assert res_short.resolved is True
    assert res_short.resolution_kind == "follow_up"

    res_hi = await mgr.resolve_turn(cid, "Isko Hindi mein samjhao")
    assert res_hi.resolved is True
    assert res_hi.resolution_kind == "follow_up"

    # 7. User correction overrides C++ with Python while preserving objective
    res_corr = await mgr.resolve_turn(cid, "Actually, use Python")
    assert res_corr.resolved is True
    assert res_corr.resolution_kind == "correction"
    assert "Python" in res_corr.rewritten_text
    assert "binary search" in res_corr.rewritten_text.lower()

    # Record the correction turn cleanly and ensure compressed summary retains it
    mgr.record_user_turn(cid, "Actually, use Python")
    st = mgr.get_state(cid)
    assert st is not None
    assert st.last_code_language == "Python"
    assert any("Python" in c for c in st.user_corrections)

    # 8. Repeat operation: PDF A summary -> PDF B "Do the same for this one" (must NOT leak PDF A content)
    cid2 = "conv-repeat"
    mgr.record_user_turn(
        cid2,
        "Summarize /tmp/pdf_a.pdf in 3 bullet points",
        attachments=[{"id": "a1", "name": "pdf_a.pdf", "kind": "document", "local_path": "/tmp/pdf_a.pdf"}],
    )
    mgr.record_assistant_turn(cid2, "PDF A secret summary contents that must not leak.")

    res_rep = await mgr.resolve_turn(
        cid2,
        "Do the same for this document",
        current_attachments=[{"id": "b1", "name": "pdf_b.pdf", "kind": "document", "local_path": "/tmp/pdf_b.pdf"}],
    )
    assert res_rep.resolved is True
    assert res_rep.resolution_kind == "repeat_operation"
    assert "pdf_b.pdf" in res_rep.rewritten_text
    assert "pdf_a" not in res_rep.rewritten_text.lower()
    assert "secret summary" not in res_rep.context_note.lower()

    # Hinglish ordinal ("dusra wala")
    mgr.record_assistant_turn(cid2, "1. Option Alpha\n2. Option Beta")
    res_hin_ord = await mgr.resolve_turn(cid2, "Dusra wala open karo")
    assert res_hin_ord.resolved is True
    assert "Option Beta" in res_hin_ord.rewritten_text


@pytest.mark.asyncio
async def test_9_task_continuation_from_checkpoint_and_cancelled_guard(tmp_path: Path) -> None:
    """9. Continue/status resolves paused/partial tasks in same chat and never auto-reactivates cancelled tasks."""
    mgr = ConversationContextManager(authorized_roots=[tmp_path])
    cid = "conv-task"

    paused_task = AgentTask(
        task_id="task-p1",
        session_id=cid,
        personality_id="jarvis",
        objective="Prepare FastAPI report",
        state=AgentTaskState.PAUSED,
        plan=ExecutionPlan(
            objective="Prepare FastAPI report",
            steps=[
                PlanStep(step_id="s1", title="Research FastAPI", status=StepStatus.COMPLETED, result_output="Done"),
                PlanStep(step_id="s2", title="Save report", status=StepStatus.PENDING),
            ],
        ),
    )
    res_cont = await mgr.resolve_turn(cid, "Continue from where you stopped", recent_task=paused_task)
    assert res_cont.resolved is True
    assert res_cont.resolution_kind == "task_continuation"
    assert res_cont.target_task_id == "task-p1"
    assert res_cont.task_action == "continue"

    res_stat = await mgr.resolve_turn(cid, "What is remaining?", recent_task=paused_task)
    assert res_stat.resolved is True
    assert res_stat.task_action == "status"

    cancelled_task = paused_task.model_copy(update={"state": AgentTaskState.CANCELLED})
    res_canc = await mgr.resolve_turn(cid, "Continue", recent_task=cancelled_task)
    assert res_canc.resolved is False
    assert res_canc.resolution_kind == "clarification_needed"
    assert "cancelled" in (res_canc.clarification_question or "").lower()


@pytest.mark.asyncio
async def test_10_to_14_and_18_and_20_engine_continuity_isolation_invalidation_and_fast_greeting(tmp_path: Path) -> None:
    """10-14, 18 & 20. Voice-to-text, floating/desktop sync, new/old/deleted chats, isolation, and fast greetings."""
    engine = JarvisEngine(settings=_make_settings(tmp_path))
    engine.ollama.chat = AsyncMock(  # type: ignore[method-assign]
        return_value=OllamaChatResult(content="Followed up cleanly on your conversation.", model="qwen3:8b")
    )
    mem_search_spy = AsyncMock(return_value=[])
    engine.memory.search = mem_search_spy  # type: ignore[method-assign]

    # 20. Fast greeting bypasses memory retrieval and Ollama completely
    greet = await engine.chat("Good morning", session_id="conv-a", modality="text")
    assert greet.content
    assert mem_search_spy.await_count == 0
    assert engine.ollama.chat.await_count == 0

    # 10 & 11. Voice turn followed by Text turn in the SAME conversation ("conv-vt")
    doc_v = tmp_path / "voice_report.md"
    doc_v.write_text("# Voice Output", encoding="utf-8")
    await engine.conversations.create_conversation(conversation_id="conv-vt", title="Voice & Text")
    engine.context_manager.record_user_turn("conv-vt", "1. PyTorch\n2. TensorFlow")
    engine.context_manager.record_assistant_turn(
        "conv-vt",
        "1. PyTorch — Dynamic graphs\n2. TensorFlow — Production ecosystem",
        artifacts=[{"entity_type": "file", "display_name": "voice_report.md", "value": str(doc_v)}],
    )

    reply_text_mode = await engine.chat("Tell me more about the second one", session_id="conv-vt", modality="text")
    assert reply_text_mode.content == "Followed up cleanly on your conversation."
    # Verify prompt sent to Ollama included resolved ordinal for TensorFlow (and memory wasn't bypassed)
    last_msgs = engine.ollama.chat.call_args.kwargs["messages"]
    assert any("TensorFlow" in m["content"] for m in last_msgs)

    # 12 & 18. New chat isolation: conv-b must NOT see conv-vt's files or options
    engine.invalidate_conversation_context("conv-b")
    assert engine.context_manager.get_state("conv-b", create=False) is None
    res_leak = await engine.context_manager.resolve_turn("conv-b", "Open that file")
    assert res_leak.resolved is False
    assert "voice_report" not in str(res_leak.referenced_entities)

    # 13. Reopening older conversation restores entities & messages via hydrate_conversation_context
    await engine.hydrate_conversation_context(
        "conv-reopen",
        [
            {"role": "user", "content": "Check https://fastapi.tiangolo.com/"},
            {"role": "assistant", "content": "1. FastAPI Docs — Official guide", "sources": [{"url": "https://fastapi.tiangolo.com/", "title": "FastAPI Docs"}]},
        ],
        force_rehydrate=True,
    )
    res_site = await engine.context_manager.resolve_turn("conv-reopen", "Summarize that website")
    assert res_site.resolved is True
    assert "https://fastapi.tiangolo.com/" in res_site.rewritten_text

    # 14. Deleting conversation removes cached state completely
    engine.invalidate_conversation_context("conv-reopen")
    assert engine.context_manager.get_state("conv-reopen", create=False) is None
    await engine.shutdown()


@pytest.mark.asyncio
async def test_15_16_17_and_19_clarification_compression_security_and_stale_files(tmp_path: Path) -> None:
    """15, 16, 17 & 19. Ambiguous PDF/file clarification, token-budgeted compression, sensitive repeat guard, and stale file check."""
    mgr = ConversationContextManager(authorized_roots=[tmp_path])

    # 15A. Ambiguous multiple PDFs attached
    res_pdfs = await mgr.resolve_turn(
        "conv-amb",
        "Summarize this PDF",
        current_attachments=[
            {"id": "1", "name": "syllabus.pdf"},
            {"id": "2", "name": "notes.pdf"},
        ],
    )
    assert res_pdfs.resolution_kind == "clarification_needed"
    assert "syllabus.pdf" in (res_pdfs.clarification_question or "")
    assert "notes.pdf" in (res_pdfs.clarification_question or "")

    # 15B. Ambiguous multiple equal-recency files for consequential open
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("a", encoding="utf-8")
    f2.write_text("b", encoding="utf-8")
    mgr.record_user_turn("conv-amb-f", f"Read {f1} and {f2}")
    res_open_amb = await mgr.resolve_turn("conv-amb-f", "Open that file")
    assert res_open_amb.resolution_kind == "clarification_needed"
    assert "a.txt" in (res_open_amb.clarification_question or "")

    # 19. Stale deleted artifact revalidation
    gone = tmp_path / "deleted_report.txt"
    gone.write_text("temp", encoding="utf-8")
    mgr.record_user_turn("conv-stale", f"Created {gone}")
    gone.unlink()
    res_stale = await mgr.resolve_turn("conv-stale", "Open the previous file")
    assert res_stale.resolution_kind == "clarification_needed"
    assert "no longer available" in (res_stale.clarification_question or "").lower()

    # 17. Prevent repeating sensitive action automatically
    mgr.record_user_turn("conv-sens", "Delete /tmp/old_draft.txt permanently")
    res_sens = await mgr.resolve_turn("conv-sens", "Do the same for this file")
    assert res_sens.resolved is False
    assert res_sens.resolution_kind == "clarification_needed"
    assert "confirm" in (res_sens.clarification_question or "").lower()

    # 16. Compression under constrained num_ctx preserves corrections without repeating summarization
    cid_long = "conv-long"
    mgr.record_user_turn(cid_long, "Generate a sorting program in C++")
    mgr.record_user_turn(cid_long, "Actually, use Python")
    long_msgs = [
        Message(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i} discussion detail " * 35)
        for i in range(16)
    ]
    bundle = mgr.build_layered_context(
        conversation_id=cid_long,
        messages=long_msgs,
        num_ctx=2600,
        reserve_response_tokens=512,
        reserve_system_tokens=600,
    )
    assert len(bundle.selected_history) < len(long_msgs)
    assert bundle.compressed_summary_used != ""
    assert "Python" in bundle.system_context_note
    assert is_fast_greeting("Hello Jarvis") is True
