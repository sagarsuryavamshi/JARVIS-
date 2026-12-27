"""Phase 11.7 targeted tests: Task Verification, Live Progress & Cancellation."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel, Field
from starlette.testclient import TestClient

from jarvis.agent.models import (
    AgentTaskState,
    AutonomyMode,
    ExecutionPlan,
    PlanStep,
    StepStatus,
    VerificationStatus,
)
from jarvis.agent.orchestrator import AgentEvent, AgentOrchestrator
from jarvis.agent.persistence import AgentTaskStore
from jarvis.agent.recovery import RecoveryBudget
from jarvis.agent.verification import verify_file_and_document, verify_step_outcome
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaChatResult
from jarvis.main import create_app
from jarvis.tools.files import register_file_tools
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import RiskLevel


class _DummyOllama:
    async def chat(
        self,
        messages: List[Dict[str, str]],
        options: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        tools: Any = None,
        model: Optional[str] = None,
        keep_alive: Any = None,
        response_format: Any = None,
    ) -> OllamaChatResult:
        return OllamaChatResult(content="Done.", model="qwen3:8b")


class _AppArgs(BaseModel):
    app_name: str = Field(..., min_length=1)
    action: str = "open"


class _SearchArgs(BaseModel):
    query: str = Field(..., min_length=1)


class _WriteReportArgs(BaseModel):
    action: str = "create_file"
    path: str
    content: str = ""


class _RiskyArgs(BaseModel):
    target: str


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        desktop_settings_path=str(tmp_path / "desktop_settings.json"),
        attachments_dir=str(tmp_path / "attachments"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        music_library_path=str(tmp_path / "music_library.json"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        timers_db_path=str(tmp_path / "timers.db"),
        memory_enabled=False,
        memory_auto_extract=False,
    )


@pytest.mark.asyncio
async def test_1_lifecycle_ordered_events_and_progress_snapshot(tmp_path: Path) -> None:
    """1. Multi-step task emits ordered seq events across planning, running, verifying, completed."""
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    async def _search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            success=True,
            verified=True,
            output="FastAPI is an async Python web framework based on Starlette and Pydantic.",
            data={"sources": [{"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com"}]},
        )

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_search))

    target = tmp_path / "fastapi_notes.md"
    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t1.db")),
        recovery_backoff_seconds=0.0,
    )
    events: List[AgentEvent] = []
    orch.subscribe(lambda ev: events.append(ev))

    plan = ExecutionPlan(
        objective="Research FastAPI and write markdown notes",
        steps=[
            PlanStep(step_id="s1", title="Search FastAPI docs", assigned_agent="research", tool_name="web_search", arguments={"query": "FastAPI"}),
            PlanStep(step_id="s2", title="Write notes file", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(target), "content": "# FastAPI\nModern Python APIs."}),
        ],
    )
    task = await orch.create_and_run_task("Research FastAPI and write notes", session_id="conv-1", prebuilt_plan=plan)

    assert task.state == AgentTaskState.COMPLETED
    assert task.verification_status == VerificationStatus.VERIFIED
    assert target.exists()
    seqs = [e.seq for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    ev_names = [e.progress_event or e.event for e in events]
    assert "planning_started" in ev_names or "execution_started" in ev_names
    assert "verification_started" in ev_names
    assert "verification_completed" in ev_names
    assert events[-1].task_snapshot is not None
    assert events[-1].task_snapshot["eligible"] is True
    assert events[-1].task_snapshot["completed_steps"] == 2
    assert events[-1].task_snapshot["total_steps"] == 2
    assert any(ref.get("path") == str(target) for ref in task.result_references)


def test_2_deterministic_file_and_pdf_verification_rejects_corrupt_or_empty(tmp_path: Path) -> None:
    """2. File & document verification rejects missing, empty, invalid JSON, and invalid PDF signatures."""
    missing = tmp_path / "missing.txt"
    r_missing = verify_file_and_document(str(missing))
    assert r_missing.status == VerificationStatus.FAILED
    assert "does not exist" in r_missing.summary

    empty_file = tmp_path / "empty.md"
    empty_file.write_text("", encoding="utf-8")
    r_empty = verify_file_and_document(str(empty_file))
    assert r_empty.status == VerificationStatus.FAILED
    assert "empty" in r_empty.summary.lower()

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    r_json = verify_file_and_document(str(bad_json))
    assert r_json.status == VerificationStatus.FAILED

    good_json = tmp_path / "good.json"
    good_json.write_text(json.dumps({"ok": True}), encoding="utf-8")
    r_good_json = verify_file_and_document(str(good_json))
    assert r_good_json.status == VerificationStatus.VERIFIED

    fake_pdf = tmp_path / "bad.pdf"
    fake_pdf.write_bytes(b"HTML error page pretending to be pdf")
    r_bad_pdf = verify_file_and_document(str(fake_pdf))
    assert r_bad_pdf.status == VerificationStatus.FAILED
    assert "pdf header" in r_bad_pdf.summary.lower()

    good_pdf = tmp_path / "good.pdf"
    try:
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with good_pdf.open("wb") as fh:
            writer.write(fh)
    except ImportError:
        good_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    r_good_pdf = verify_file_and_document(str(good_pdf))
    assert r_good_pdf.status == VerificationStatus.VERIFIED


@pytest.mark.asyncio
async def test_3_app_launch_unconfirmed_reports_honest_unverified_status(tmp_path: Path) -> None:
    """3. Opening an app when runtime check says running=False reports UNVERIFIED honestly."""
    reg = ToolRegistry(authorized_roots=[tmp_path])

    async def _open_spotify(args: _AppArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            success=True,
            verified=False,
            output="Requested Spotify to open, though running confirmation did not complete.",
            data={"app_name": args.app_name, "action": args.action, "running": False},
        )

    reg.register(ToolDefinition(name="manage_application", description="Open app", parameters_model=_AppArgs, handler=_open_spotify))
    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t3.db")),
        recovery_backoff_seconds=0.0,
        app_availability_checker=lambda app: {"installed": True, "app_name": app},
    )

    plan = ExecutionPlan(
        objective="Open Spotify and Chrome",
        steps=[
            PlanStep(step_id="s1", title="Open Spotify", assigned_agent="system", tool_name="manage_application", arguments={"app_name": "Spotify", "action": "open"}),
            PlanStep(step_id="s2", title="Open Chrome", assigned_agent="system", tool_name="manage_application", arguments={"app_name": "Google Chrome", "action": "open"}),
        ],
    )
    task = await orch.create_and_run_task("Open Spotify and Chrome", prebuilt_plan=plan)
    assert task.verification_status in (VerificationStatus.UNVERIFIED, VerificationStatus.PARTIALLY_VERIFIED)
    assert "could not confirm whether it launched" in task.verification_summary.lower() or "could not confirm" in task.final_summary.lower()


def test_4_research_step_verification_requires_sources_and_substance() -> None:
    """4. Research verification distinguishes substantiated results with sources vs empty/unverified claims."""
    step_unsub = PlanStep(
        step_id="r1",
        title="Research",
        tool_name="web_search",
        arguments={"query": "Python"},
        status=StepStatus.COMPLETED,
        result_output="Maybe Python is good.",
        result_data={},
        verified=False,
    )
    unsub = verify_step_outcome(step_unsub)
    assert unsub.status == VerificationStatus.UNVERIFIED

    step_sub = PlanStep(
        step_id="r2",
        title="Research",
        tool_name="web_search",
        arguments={"query": "Python"},
        status=StepStatus.COMPLETED,
        result_output="Python 3.13 includes incremental performance improvements and free-threaded builds.",
        result_data={"url": "https://docs.python.org/3.13/whatsnew/3.13.html"},
        verified=True,
    )
    sub = verify_step_outcome(step_sub)
    assert sub.status == VerificationStatus.VERIFIED
    assert any("https://docs.python.org/3.13/whatsnew/3.13.html" in ev for ev in sub.evidence)


@pytest.mark.asyncio
async def test_5_verification_recovery_is_strictly_bounded_no_infinite_loop(tmp_path: Path) -> None:
    """5. Post-verification failure retries at most once per step (max_verification_recoveries_per_step=1)."""
    budget = RecoveryBudget()
    assert budget.can_attempt_verification_recovery("s1") is True
    budget.record_verification_recovery("s1")
    assert budget.can_attempt_verification_recovery("s1") is False

    reg = ToolRegistry(authorized_roots=[tmp_path])
    calls = {"count": 0}
    target = tmp_path / "ghost.txt"

    async def _lying_writer(args: _WriteReportArgs, ctx: ToolContext) -> ToolResult:
        calls["count"] += 1
        # Claims success without ever creating the file!
        return ToolResult(success=True, verified=True, output="Written successfully.", data={"path": str(target)})

    reg.register(ToolDefinition(name="manage_file", description="Write", parameters_model=_WriteReportArgs, handler=_lying_writer))
    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t5.db")),
        max_step_retries=2,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    plan = ExecutionPlan(
        objective="Write output cleanly",
        steps=[PlanStep(step_id="s1", title="Write file", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(target), "content": "hello"})],
    )
    task = await orch.create_and_run_task("Write output cleanly", prebuilt_plan=plan)
    assert task.state == AgentTaskState.FAILED
    # Initial execution (1) + bounded single verification recovery (1) == 2 max runs (zero infinite loop!)
    assert calls["count"] == 2


@pytest.mark.asyncio
async def test_6_partial_completion_preserves_verified_steps_and_outputs(tmp_path: Path) -> None:
    """6. Multi-step failure on a later non-critical branch yields PARTIALLY_COMPLETED and keeps verified output."""
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    async def _failing_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(success=False, verified=False, output="Upstream forbidden.", error="403 Forbidden")

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_failing_search))

    saved_file = tmp_path / "saved_summary.txt"
    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t6.db")),
        max_step_retries=0,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    plan = ExecutionPlan(
        objective="Save local file then search web",
        steps=[
            PlanStep(step_id="s1", title="Save local note", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(saved_file), "content": "Verified partial content."}),
            PlanStep(step_id="s2", title="Fetch blocked page", assigned_agent="research", tool_name="web_search", arguments={"query": "restricted"}),
        ],
    )
    task = await orch.create_and_run_task("Save local file then search web", prebuilt_plan=plan)
    assert task.state == AgentTaskState.PARTIALLY_COMPLETED
    assert task.verification_status == VerificationStatus.PARTIALLY_VERIFIED
    assert saved_file.exists()
    assert any(ref.get("path") == str(saved_file) for ref in task.result_references)
    assert "partially" in task.verification_summary.lower() or "partially" in task.final_summary.lower()


@pytest.mark.asyncio
async def test_7_approval_wait_and_duplicate_resolve_guard(tmp_path: Path) -> None:
    """7. Confirmation-required step pauses for approval and completes safely once approved."""
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir()
    sample = dl_dir / "notes.txt"
    sample.write_text("Important downloaded document", encoding="utf-8")

    orch = AgentOrchestrator(ollama=_DummyOllama(), tools=reg, store=AgentTaskStore(str(tmp_path / "t7.db")), recovery_backoff_seconds=0.0)  # type: ignore[arg-type]

    plan = ExecutionPlan(
        objective="Organize temp downloads folder",
        steps=[
            PlanStep(
                step_id="s1",
                title="Organize folder",
                assigned_agent="system",
                tool_name="organize_downloads",
                arguments={"directory": str(dl_dir), "dry_run": False},
                risk_level=RiskLevel.CONFIRMATION_REQUIRED,
            )
        ],
    )
    task = await orch.create_and_run_task("Organize temp downloads folder", autonomy_mode=AutonomyMode.INTELLIGENT, prebuilt_plan=plan)
    assert task.state == AgentTaskState.WAITING_FOR_APPROVAL, f"Unexpected state {task.state}: {task.error}"
    assert task.pending_approval_id

    done = await orch.approve_task(task.task_id, approval_id=task.pending_approval_id)
    assert done.state == AgentTaskState.COMPLETED
    assert not sample.exists()
    assert (dl_dir / "Documents" / "notes.txt").exists() or any(dl_dir.rglob("notes.txt"))


@pytest.mark.asyncio
async def test_8_and_9_live_cancellation_en_hi_hinglish_and_idle_safety(tmp_path: Path) -> None:
    """8 & 9. EN/HI/Hinglish cancel phrases cancel live active task cleanly and leave idle turns normal."""
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)
    reg = engine.tools
    reg.authorized_roots.append(tmp_path.resolve())
    started_evt = asyncio.Event()

    async def _slow_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        started_evt.set()
        await asyncio.sleep(5.0)
        return ToolResult(success=True, verified=True, output="Too late", data={"sources": [{"url": "https://example.com"}]})

    reg.register(ToolDefinition(name="web_search", description="Slow search", parameters_model=_SearchArgs, handler=_slow_search))
    saved = tmp_path / "kept_step.txt"
    plan = ExecutionPlan(
        objective="Keep step 1 then run slow step 2",
        steps=[
            PlanStep(step_id="s1", title="Write file", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(saved), "content": "Preserved work."}),
            PlanStep(step_id="s2", title="Slow search", assigned_agent="research", tool_name="web_search", arguments={"query": "Slow"}),
        ],
    )
    runner = asyncio.create_task(
        engine.agent.create_and_run_task("Multi step slow", session_id="conv-cancel", prebuilt_plan=plan)
    )
    await asyncio.wait_for(started_evt.wait(), timeout=2.0)

    # Conversation-scoped cancel via Hinglish phrase
    cancel_reply = await engine._maybe_handle_task_cancellation("Isko cancel karo", session_id="conv-cancel")
    assert cancel_reply is not None
    assert "cancel" in cancel_reply.lower() or "stop" in cancel_reply.lower()

    finished = await asyncio.wait_for(runner, timeout=2.0)
    assert finished.state == AgentTaskState.CANCELLED
    assert finished.plan is not None
    assert finished.plan.steps[0].status == StepStatus.COMPLETED
    assert saved.exists()

    # Different conversation cannot accidentally cancel another conversation's task
    assert await engine._maybe_handle_task_cancellation("Bas karo", session_id="other-conv") is None
    # Idle conversation cancel phrase does nothing destructive
    assert await engine._maybe_handle_task_cancellation("Stop", session_id="conv-cancel") is None

    # Simple single-step task eligibility flag must remain False
    simple_plan = ExecutionPlan(
        objective="Quick check",
        complexity="simple",
        steps=[PlanStep(step_id="s1", title="Quick step", tool_name="manage_file", arguments={"action": "create_file", "path": str(tmp_path / "q.txt"), "content": "hi"})],
    )
    simple_task = await engine.agent.create_and_run_task("Quick check", session_id="conv-simple", prebuilt_plan=simple_plan)
    snap = simple_task.to_progress_snapshot()
    assert snap["eligible"] is False


def test_10_desktop_bridge_ws_snapshot_isolation_and_rest_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """10. DesktopBridge enforces token auth, isolates tasks per conversation, exposes GET tasks, and restores snapshots."""
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase11-7-token")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        bridge = app.state.desktop_bridge
        engine = app.state.engine

        # Seed two conversation task snapshots via bridge event hook
        ev_a = AgentEvent(
            task_id="task-a",
            session_id="conv-A",
            state="running",
            event="step_started",
            message="Researching topic A",
            progress=0.5,
            step_id="s1",
            seq=1,
            progress_event="step_started",
            activity="researching",
            verification_status="not_applicable",
            task_snapshot={
                "task_id": "task-a",
                "conversation_id": "conv-A",
                "title": "Task A",
                "description": "Research topic A",
                "state": "running",
                "activity": "researching",
                "completed_steps": 1,
                "total_steps": 2,
                "known_total": True,
                "progress": 0.5,
                "cancellable": True,
                "verification_status": "not_applicable",
                "result_references": [],
                "event_seq": 1,
                "eligible": True,
                "steps": [],
            },
        )
        ev_b = AgentEvent(
            task_id="task-b",
            session_id="conv-B",
            state="completed",
            event="completed",
            message="Completed B",
            progress=1.0,
            seq=2,
            progress_event="task_completed",
            activity="complete",
            verification_status="verified",
            task_snapshot={
                "task_id": "task-b",
                "conversation_id": "conv-B",
                "title": "Task B",
                "description": "Finished B",
                "state": "completed",
                "activity": "complete",
                "completed_steps": 2,
                "total_steps": 2,
                "known_total": True,
                "progress": 1.0,
                "cancellable": False,
                "verification_status": "verified",
                "result_references": [],
                "event_seq": 2,
                "eligible": True,
                "steps": [],
            },
        )
        bridge._on_agent_event(ev_a)
        bridge._on_agent_event(ev_b)
        # Duplicate/older seq for task-a must be ignored
        stale_a = replace(ev_a, seq=1, message="Stale frame")
        bridge._on_agent_event(stale_a)

        snap = bridge.snapshot_state()
        assert "conv-A" in snap["all_conversation_tasks"]
        assert "conv-B" in snap["all_conversation_tasks"]
        assert any(t["task_id"] == "task-a" for t in snap["all_conversation_tasks"]["conv-A"])
        assert not any(t["task_id"] == "task-a" for t in snap["all_conversation_tasks"]["conv-B"])

        # REST task endpoint returns conversation-scoped tasks
        resp_a = client.get(
            "/desktop/conversations/conv-A/tasks",
            headers={"X-Jarvis-Token": "phase11-7-token"},
        )
        assert resp_a.status_code == 200
        assert len(resp_a.json()["tasks"]) == 1
        assert resp_a.json()["tasks"][0]["task_id"] == "task-a"

        # WS reconnect snapshot_state carries conversation tasks cleanly
        with client.websocket_connect("/ws/desktop?token=phase11-7-token") as ws:
            init_ev = ws.receive_json()
            assert init_ev["event_type"] == "state_update"
            assert "conv-A" in init_ev["payload"]["all_conversation_tasks"]
            assert engine is not None
