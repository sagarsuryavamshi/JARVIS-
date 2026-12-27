"""Phase 11.8 targeted tests: Optimization, Stabilization, Resource Cleanup & Integration."""

from __future__ import annotations

import asyncio
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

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
from jarvis.config import Settings
from jarvis.core.context import ConversationContextManager
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaChatResult
from jarvis.core.response_policy import LOCAL_GREETING
from jarvis.core.session import Message
from jarvis.main import create_app
from jarvis.tools.files import register_file_tools
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel


class _MockOllama:
    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self.responses = list(responses or [])
        self.calls: List[Dict[str, Any]] = []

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
        self.calls.append(
            {
                "messages": messages,
                "think": think,
                "response_format": response_format,
            }
        )
        content = (
            self.responses.pop(0)
            if self.responses
            else "Synthesized comparative overview from gathered evidence."
        )
        return OllamaChatResult(content=content, model="qwen3:8b")

    async def check_health(self):
        class _Status:
            reachable = False
            model_available = False
            configured_model = "qwen3:8b"
            available_models: List[str] = []
            base_url = "http://127.0.0.1:11434"
            error = "mocked"

        return _Status()

    async def close(self) -> None:
        return None


class _SearchArgs(BaseModel):
    query: str = Field(..., min_length=1)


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
        speaker_profile_path=str(tmp_path / "speaker.json"),
        timers_db_path=str(tmp_path / "timers.db"),
        memory_enabled=True,
        memory_auto_extract=False,
        ollama_num_ctx=4096,
        ollama_num_predict=512,
    )


@pytest.mark.asyncio
async def test_1_and_2_greeting_fast_path_and_direct_command_bypass(tmp_path: Path) -> None:
    """1 & 2. Greetings execute locally with zero Ollama/memory/SQLite-task calls; direct commands bypass planning."""
    settings = _make_settings(tmp_path)
    mock_llm = _MockOllama()
    engine = JarvisEngine(settings, ollama_client=mock_llm)  # type: ignore[arg-type]

    # Guard against accidental semantic search or SQLite list_tasks during simple greeting
    engine.memory.search = AsyncMock(side_effect=AssertionError("Greeting must not trigger semantic memory search"))  # type: ignore[method-assign]
    engine.agent.store.list_tasks = AsyncMock(side_effect=AssertionError("Greeting must not query agent SQLite store"))  # type: ignore[method-assign]
    engine.agent.create_and_run_task = AsyncMock(side_effect=AssertionError("Greeting must not invoke agent orchestrator"))  # type: ignore[method-assign]

    t0 = time.perf_counter()
    reply = await engine.chat("Good morning", session_id="conv-fast")
    greeting_ms = (time.perf_counter() - t0) * 1000.0

    assert reply.model == LOCAL_GREETING
    assert "Good morning" in reply.content
    assert len(mock_llm.calls) == 0
    assert greeting_ms < 100.0

    # Streaming greeting path also bypasses planner/memory/SQLite task polling
    t_s0 = time.perf_counter()
    chunks = [ev async for ev in engine.chat_stream("Hello Jarvis", session_id="conv-fast")]
    assert any(ev.model == LOCAL_GREETING and ev.done for ev in chunks)
    assert len(mock_llm.calls) == 0

    # 2. Direct system command routing bypasses planning and selects 0 specialist agents
    t_d0 = time.perf_counter()
    d_route = engine.agent.router.route("Open Spotify")
    route_ms = (time.perf_counter() - t_d0) * 1000.0
    assert d_route.mode == "direct_tool"
    assert d_route.needs_planning is False
    assert d_route.selected_agents == []
    assert d_route.avoided_agents == 7
    assert route_ms < 25.0


@pytest.mark.asyncio
async def test_3_and_4_no_duplicate_planner_cache_work_and_minimum_agent_selection(tmp_path: Path) -> None:
    """3 & 4. Tool catalog schema cache avoids regeneration, and router activates the minimal specialist set."""
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    async def _search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(success=True, verified=True, output="Search summary", data={"url": "https://example.org"})

    reg.register(ToolDefinition(name="web_search", description="Web search tool.", parameters_model=_SearchArgs, handler=_search))

    mock_llm = _MockOllama()
    orch = AgentOrchestrator(ollama=mock_llm, tools=reg, store=AgentTaskStore(str(tmp_path / "t3.db")))  # type: ignore[arg-type]

    # Planner catalog caching
    cat1 = orch.planner._tool_catalog_summary()
    cat2 = orch.planner._tool_catalog_summary()
    assert cat1 == cat2 and cat1 is cat2

    # Minimum required agent selection
    r_greet = orch.router.route("How are you?")
    assert r_greet.selected_agents == [] and r_greet.mode == "direct_response"

    r_code = orch.router.route("Explain this Python traceback syntax error")
    assert r_code.mode == "single_agent"
    assert r_code.selected_agents == ["coding"]

    r_research = orch.router.route("Research recent AI hardware news online")
    assert r_research.mode == "single_agent"
    assert r_research.selected_agents == ["research"]

    r_complex = orch.router.route("Research FastAPI, compare options, and save a summary report in Documents")
    assert r_complex.mode == "multi_agent"
    assert "research" in r_complex.selected_agents
    assert "analysis" in r_complex.selected_agents
    assert "document" in r_complex.selected_agents
    assert "coding" not in r_complex.selected_agents


@pytest.mark.asyncio
async def test_5_bounded_context_retrieval_and_isolation(tmp_path: Path) -> None:
    """5. Context builder respects num_ctx, avoids redundant re-compression, and strictly isolates conversations."""
    mgr = ConversationContextManager(authorized_roots=[tmp_path])
    msgs = [
        Message(role="user" if i % 2 == 0 else "assistant", content=f"Turn {i}: " + ("context detail " * 30))
        for i in range(40)
    ]
    mgr.record_user_turn("conv-alpha", "Compare FastAPI vs Flask and use Python")
    mgr.record_user_turn("conv-beta", "Unrelated secret topic for conv-beta")

    t0 = time.perf_counter()
    bundle = mgr.build_layered_context(
        conversation_id="conv-alpha",
        messages=msgs,
        num_ctx=1800,
        reserve_response_tokens=400,
        reserve_system_tokens=400,
    )
    ctx_ms = (time.perf_counter() - t0) * 1000.0

    assert bundle.estimated_prompt_tokens <= 1800
    assert len(bundle.selected_history) < len(msgs)
    assert "conv-beta" not in bundle.system_context_note
    assert "secret topic" not in bundle.system_context_note
    assert ctx_ms < 50.0


@pytest.mark.asyncio
async def test_6_and_7_and_8_resource_cleanup_duplicate_prevention_and_loop_guard(tmp_path: Path) -> None:
    """6, 7 & 8. Temporary buffers clean up cleanly, completed non-idempotent steps do not repeat, and verification loops are bounded."""
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    write_calls = {"n": 0}
    target = tmp_path / "artifact.md"

    async def _fail_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(success=False, verified=False, output="Timeout", error="ConnectTimeout: timed out")

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_fail_search))

    orig_exec = reg.execute

    async def _counting_exec(name: str, args: Dict[str, Any], **kwargs: Any) -> ToolResult:
        if name == "manage_file":
            write_calls["n"] += 1
        return await orig_exec(name, args, **kwargs)

    reg.execute = _counting_exec  # type: ignore[method-assign]

    orch = AgentOrchestrator(
        ollama=_MockOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t6.db")),
        max_step_retries=1,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )

    plan = ExecutionPlan(
        objective="Write file then run failing step",
        steps=[
            PlanStep(step_id="s1", title="Create artifact", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(target), "content": "# Notes\nPreserved"}),
            PlanStep(step_id="s2", title="Search web", assigned_agent="research", tool_name="web_search", arguments={"query": "test"}),
        ],
    )
    t = await orch.create_and_run_task("Write file then search", prebuilt_plan=plan)
    assert t.state == AgentTaskState.PARTIALLY_COMPLETED
    assert write_calls["n"] == 1

    # Retrying partial task must NOT re-create/overwrite already-completed non-idempotent manage_file step!
    await orch.retry_task(t.task_id)
    assert write_calls["n"] == 1

    # Check ephemeral buffers cleaned after completion & _prune_terminal_tasks caps _active_tasks at 8
    assert t.task_id not in orch._execution_contexts
    assert t.task_id not in orch._workflow_contexts
    assert t.task_id not in orch._recovery_budgets
    assert t.task_id not in orch._checkpoints
    assert t.task_id not in orch._task_run_stats
    assert t.task_id not in orch._non_idempotent_executed

    # Spawn >10 trivial tasks to verify _active_tasks stays bounded
    for idx in range(11):
        mini = ExecutionPlan(
            objective=f"Write quick file {idx}",
            complexity="simple",
            steps=[PlanStep(step_id="s1", title="Write", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(tmp_path / f"f{idx}.txt"), "content": f"v{idx}"})],
        )
        await orch.create_and_run_task(f"Write quick file {idx}", prebuilt_plan=mini)
    assert len(orch._active_tasks) <= 8

    # 8. Shared recovery & verification budget caps
    budget = RecoveryBudget(max_verification_recoveries_per_step=1, max_total_recovery_attempts=2)
    assert budget.can_attempt_verification_recovery("s1") is True
    budget.record_verification_recovery("s1")
    assert budget.can_attempt_verification_recovery("s1") is False


@pytest.mark.asyncio
async def test_9_and_10_cancellation_cleanup_and_bridge_bounded_progress(tmp_path: Path) -> None:
    """9 & 10. Cancellation frees resources & stops execution; DesktopBridge deduplicates & caps seq/conv caches."""
    app = create_app(_make_settings(tmp_path))
    bridge = app.state.desktop_bridge
    engine = app.state.engine

    # 10. Verify bridge sequence monotonic ordering and cache bounding (>256 seqs, >24 conversations)
    for idx in range(30):
        conv_id = f"conv-{idx:02d}"
        tid = f"task-{idx:02d}"
        ev = AgentEvent(
            task_id=tid,
            session_id=conv_id,
            state="completed",
            event="completed",
            message=f"Done {idx}",
            progress=1.0,
            seq=2,
            progress_event="task_completed",
            activity="complete",
            verification_status="verified",
            task_snapshot={
                "task_id": tid,
                "conversation_id": conv_id,
                "title": f"Task {idx}",
                "description": "",
                "state": "completed",
                "activity": "complete",
                "completed_steps": 1,
                "total_steps": 1,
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
        bridge._on_agent_event(ev)
        # Stale seq 1 must be ignored
        bridge._on_agent_event(
            AgentEvent(
                task_id=tid,
                session_id=conv_id,
                state="running",
                event="step_started",
                message="Stale",
                seq=1,
            )
        )
    assert len(bridge._task_snapshots_by_conv) <= 24

    for idx in range(280):
        bridge._record_task_snapshot("conv-29", f"extra-{idx}", {"task_id": f"extra-{idx}", "state": "completed"})
        bridge._seen_agent_seqs[f"extra-{idx}"] = idx + 1
    bridge._record_task_snapshot("conv-29", "extra-final", {"task_id": "extra-final", "state": "completed"})
    assert len(bridge._seen_agent_seqs) <= 257

    # 9. Cancellation cleans up live task & scratch buffers
    started = asyncio.Event()

    async def _hang(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        started.set()
        await asyncio.sleep(5.0)
        return ToolResult(success=True, verified=True, output="late")

    engine.tools.register(ToolDefinition(name="web_search", description="Slow", parameters_model=_SearchArgs, handler=_hang))
    plan = ExecutionPlan(
        objective="Slow step",
        steps=[PlanStep(step_id="s1", title="Slow search", assigned_agent="research", tool_name="web_search", arguments={"query": "x"})],
    )
    runner = asyncio.create_task(engine.agent.create_and_run_task("Slow step", session_id="conv-c", prebuilt_plan=plan))
    await asyncio.wait_for(started.wait(), timeout=2.0)
    reply = await engine._maybe_handle_task_cancellation("Stop", session_id="conv-c")
    assert reply is not None
    done = await asyncio.wait_for(runner, timeout=2.0)
    assert done.state == AgentTaskState.CANCELLED
    assert done.task_id not in engine.agent._execution_contexts
    assert done.task_id not in engine.agent._running_futures

    await bridge.shutdown()
    await engine.shutdown()


@pytest.mark.asyncio
async def test_11_and_12_e2e_mocked_multi_agent_workflow_and_permissions(tmp_path: Path) -> None:
    """11 & 12. Full mocked multi-agent pipeline completes & verifies outputs while strictly preserving permissions."""
    mock_llm = _MockOllama(
        responses=[
            json.dumps(
                {
                    "objective": "Research FastAPI and save summary notes",
                    "reasoning_summary": "Search docs, synthesize findings, save Markdown file, verify output.",
                    "completion_criteria": "Verify notes file saved cleanly.",
                    "steps": [
                        {
                            "step_id": "s1",
                            "title": "Search FastAPI auth",
                            "tool_name": "web_search",
                            "assigned_agent": "research",
                            "arguments": {"query": "FastAPI authentication"},
                            "depends_on": [],
                        },
                        {
                            "step_id": "s2",
                            "title": "Analyze findings",
                            "tool_name": None,
                            "assigned_agent": "analysis",
                            "arguments": {},
                            "depends_on": ["s1"],
                        },
                        {
                            "step_id": "s3",
                            "title": "Save report to temp file",
                            "tool_name": "manage_file",
                            "assigned_agent": "document",
                            "arguments": {
                                "action": "create_file",
                                "path": str(tmp_path / "fastapi_summary.md"),
                                "content": "# FastAPI Auth\nVerified OAuth2 & JWT notes.",
                            },
                            "depends_on": ["s2"],
                        },
                    ],
                }
            ),
            "FastAPI provides OAuth2PasswordBearer and JWT utilities with Dependency Injection.",
        ]
    )

    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    async def _search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(
            success=True,
            verified=True,
            output="FastAPI OAuth2 documentation highlights Security dependencies.",
            data={"url": "https://fastapi.tiangolo.com/tutorial/security/"},
        )

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_search))

    orch = AgentOrchestrator(ollama=mock_llm, tools=reg, store=AgentTaskStore(str(tmp_path / "t11.db")), recovery_backoff_seconds=0.0)  # type: ignore[arg-type]

    t0 = time.perf_counter()
    task = await orch.create_and_run_task("Research FastAPI authentication and prepare notes and save report")
    wf_ms = (time.perf_counter() - t0) * 1000.0

    assert task.state == AgentTaskState.COMPLETED
    assert task.verification_status == VerificationStatus.VERIFIED
    assert (tmp_path / "fastapi_summary.md").is_file()
    assert task.delegation_metrics is not None
    assert task.delegation_metrics.model_calls == 2  # 1 planning call + 1 synthesis step call
    assert set(task.delegation_metrics.agents_selected) == {"research", "analysis", "document"}
    assert task.delegation_metrics.avoided_agents >= 3  # coding/system not activated unnecessarily
    assert wf_ms < 1000.0

    # 12. Permission preservation: cross-agent or path traversal attempts stay blocked
    out_of_scope_plan = ExecutionPlan(
        objective="Read SSH key via document agent",
        steps=[
            PlanStep(
                step_id="bad_1",
                title="Try reading outside sandbox",
                assigned_agent="document",
                tool_name="read_file_content",
                arguments={"path": str(Path.home() / ".ssh" / "id_rsa")},
            )
        ],
    )
    bad_task = await orch.create_and_run_task("Read secret key", prebuilt_plan=out_of_scope_plan)
    assert bad_task.state == AgentTaskState.FAILED
    assert bad_task.error is not None and ("blocked" in bad_task.error.lower() or "permission" in bad_task.error.lower())

    with pytest.raises(BlockedActionError):
        research_ag = orch.agents.get("research")
        assert research_ag is not None
        research_ag.check_tool_permission("manage_file")

    # Emit non-sensitive baseline telemetry for test runner inspection
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = (rss_raw / (1024 * 1024)) if sys.platform == "darwin" else (rss_raw / 1024)
    print(f"\n[Phase 11.8 Metrics] mocked_e2e_workflow_ms={wf_ms:.2f}, max_rss_mb={rss_mb:.1f}")
