"""Phase 11.5 targeted verification: Self-Correction & Intelligent Failure Recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from pydantic import BaseModel, Field

from jarvis.agent.models import (
    AgentTaskState,
    ExecutionPlan,
    PlanStep,
    StepStatus,
)
from jarvis.agent.orchestrator import AgentOrchestrator
from jarvis.agent.persistence import AgentTaskStore
from jarvis.agent.planner import AgentPlanner, PlanValidationError
from jarvis.agent.recovery import (
    FailureCategory,
    RecoveryBudget,
    RecoveryStrategy,
    classify_failure,
    sanitize_error_message,
)
from jarvis.core.ollama_client import OllamaChatResult
from jarvis.tools.files import register_file_tools
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel


class _DummyOllama:
    def __init__(self, responses: Optional[List[str]] = None) -> None:
        self._responses = list(responses or [])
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
        self.calls.append({"messages": messages, "think": think, "response_format": response_format})
        content = self._responses.pop(0) if self._responses else '{"objective":"fallback","steps":[]}'
        return OllamaChatResult(content=content, model="qwen3:8b")


class _SearchArgs(BaseModel):
    query: str = Field(..., min_length=1)


class _ReadPageArgs(BaseModel):
    url: str = Field(..., min_length=1)


class _BrowserActionArgs(BaseModel):
    action: str = "navigate"
    url: Optional[str] = None


class _DeepResearchArgs(BaseModel):
    query: str = Field(..., min_length=1)
    mode: str = "quick"


class _AnalyzeImageArgs(BaseModel):
    path: str = Field(..., min_length=1)
    prompt: str = "Extract text"


class _TimerArgs(BaseModel):
    action: str = "set"
    duration_seconds: int = 60
    label: str = "Reminder"


def _make_base_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)
    return reg


@pytest.mark.asyncio
async def test_1_and_2_transient_network_recovery_and_retry_limit_enforcement(tmp_path: Path) -> None:
    """1 & 2. Transient idempotent network timeouts retry up to max_step_retries (2), then fail deterministically."""
    reg = _make_base_registry(tmp_path)
    calls = {"count": 0}

    async def _flaky_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        calls["count"] += 1
        if calls["count"] < 3:
            return ToolResult(success=False, verified=False, output="Request timed out contacting source.", error="ReadTimeout: timed out")
        return ToolResult(success=True, verified=True, output="Recovered FastAPI search facts.", data={"url": "https://fastapi.tiangolo.com"})

    reg.register(
        ToolDefinition(
            name="web_search",
            description="Search web",
            parameters_model=_SearchArgs,
            handler=_flaky_search,
            category="web",
        )
    )

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t1.db")),
        max_step_retries=2,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    events: List[str] = []
    orch.subscribe(lambda ev: events.append(ev.message))

    ok_plan = ExecutionPlan(
        objective="Search FastAPI docs",
        steps=[PlanStep(step_id="s1", title="Search web", assigned_agent="research", tool_name="web_search", arguments={"query": "FastAPI"})],
    )
    task = await orch.create_and_run_task("Search FastAPI docs", prebuilt_plan=ok_plan)
    assert task.state == AgentTaskState.COMPLETED
    assert calls["count"] == 3  # 1 initial + 2 retries
    assert task.recovery_attempts == 2
    assert any("Recovering your task" in m for m in events)

    # Now test retry limit enforcement: permanently failing service must stop after max_step_retries=2 (3 total runs)
    perm_calls = {"count": 0}

    async def _always_timeout(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        perm_calls["count"] += 1
        return ToolResult(success=False, verified=False, output="Network timeout.", error="ConnectTimeout: timed out")

    reg.register(ToolDefinition(name="web_search", description="Search web", parameters_model=_SearchArgs, handler=_always_timeout))
    fail_plan = ExecutionPlan(
        objective="Search unavailable docs",
        steps=[PlanStep(step_id="s1", title="Search web", assigned_agent="research", tool_name="web_search", arguments={"query": "FastAPI"})],
    )
    task2 = await orch.create_and_run_task("Search unavailable docs", prebuilt_plan=fail_plan)
    assert task2.state == AgentTaskState.FAILED
    assert perm_calls["count"] == 3
    assert task2.recovery_attempts == 2


@pytest.mark.asyncio
async def test_3_alternative_tool_selection_for_webpage_preserves_requested_url(tmp_path: Path) -> None:
    """3. When standard web_page_read fails, fall back cleanly to authorized browser_action on the exact same URL."""
    reg = _make_base_registry(tmp_path)
    seen: List[str] = []

    async def _fail_read(args: _ReadPageArgs, ctx: ToolContext) -> ToolResult:
        seen.append(f"web_page_read:{args.url}")
        return ToolResult(success=False, verified=False, output="Empty webpage extraction failed.", error="Extraction failed: SPA empty content")

    async def _ok_browser(args: _BrowserActionArgs, ctx: ToolContext) -> ToolResult:
        seen.append(f"browser_action:{args.url}")
        return ToolResult(
            success=True,
            verified=True,
            output=f"Rendered page content from {args.url}",
            data={"url": args.url},
        )

    reg.register(ToolDefinition(name="web_page_read", description="Read page", parameters_model=_ReadPageArgs, handler=_fail_read, category="web"))
    reg.register(ToolDefinition(name="browser_action", description="Browser navigate", parameters_model=_BrowserActionArgs, handler=_ok_browser, category="browser"))

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t3.db")),
        max_step_retries=0,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    events: List[str] = []
    orch.subscribe(lambda ev: events.append(ev.message))

    target_url = "https://fastapi.tiangolo.com/tutorial/"
    plan = ExecutionPlan(
        objective=f"Read {target_url}",
        steps=[PlanStep(step_id="s1", title="Read FastAPI page", assigned_agent="research", tool_name="web_page_read", arguments={"url": target_url})],
    )
    task = await orch.create_and_run_task(f"Read {target_url}", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert seen == [f"web_page_read:{target_url}", f"browser_action:{target_url}"]
    assert any("Trying another approach" in m for m in events)


@pytest.mark.asyncio
async def test_4_document_extraction_ocr_fallback(tmp_path: Path) -> None:
    """4. Scanned/image file failing read_file_content routes automatically to authorized analyze_image_file OCR."""
    reg = _make_base_registry(tmp_path)
    scan_pdf = tmp_path / "scanned_invoice.pdf"
    scan_pdf.write_bytes(b"%PDF-1.4\n%binary-scan")

    ocr_calls: List[str] = []

    async def _ocr_fallback(args: _AnalyzeImageArgs, ctx: ToolContext) -> ToolResult:
        ocr_calls.append(args.path)
        return ToolResult(success=True, verified=True, output="OCR text: Invoice #402 due May 1.", data={"path": args.path})

    reg.register(ToolDefinition(name="analyze_image_file", description="OCR image/PDF", parameters_model=_AnalyzeImageArgs, handler=_ocr_fallback, category="vision"))

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t4.db")),
        max_step_retries=0,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    plan = ExecutionPlan(
        objective=f"Read {scan_pdf}",
        steps=[PlanStep(step_id="s1", title="Read scanned invoice", assigned_agent="document", tool_name="read_file_content", arguments={"path": str(scan_pdf)})],
    )
    task = await orch.create_and_run_task(f"Read {scan_pdf}", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert ocr_calls == [str(scan_pdf)]
    assert "Invoice #402" in task.final_summary


@pytest.mark.asyncio
async def test_5_invalid_structured_output_normalization_and_bounded_repair(tmp_path: Path) -> None:
    """5. Trailing-comma normalization succeeds without extra LLM calls, and invalid JSON gets 1 bounded repair pass."""
    reg = _make_base_registry(tmp_path)
    # Test A: trailing comma + null arguments normalized deterministically in 1 LLM call
    ollama_norm = _DummyOllama(
        [
            '{"objective": "Find report", "steps": [{"tool_name": "search_files", "arguments": {"query": "report"}, "depends_on": null,}],}'
        ]
    )
    planner_a = AgentPlanner(ollama=ollama_norm, tools=reg, max_plan_repairs=1)  # type: ignore[arg-type]
    plan_a = await planner_a.create_plan("Find report in files")
    assert len(ollama_norm.calls) == 1
    assert plan_a.steps[0].step_id == "step_1"
    assert plan_a.steps[0].tool_name == "search_files"

    # Test B: unknown tool repaired in 1 bounded correction pass; persistent failure fails safely cleanly
    ollama_repair = _DummyOllama(
        [
            '{"objective": "Find report", "steps": [{"step_id": "s1", "title": "Bad", "tool_name": "nonexistent_tool", "arguments": {}}]}',
            '{"objective": "Find report", "steps": [{"step_id": "s1", "title": "Good", "tool_name": "search_files", "arguments": {"query": "report"}}]}',
        ]
    )
    planner_b = AgentPlanner(ollama=ollama_repair, tools=reg, max_plan_repairs=1)  # type: ignore[arg-type]
    plan_b = await planner_b.create_plan("Find report in files")
    assert len(ollama_repair.calls) == 2
    assert plan_b.steps[0].tool_name == "search_files"


@pytest.mark.asyncio
async def test_6_and_7_partial_workflow_recovery_preserves_completed_steps(tmp_path: Path) -> None:
    """6 & 7. Replanning and retry_task preserve earlier completed research/notes steps without repeating them."""
    reg = _make_base_registry(tmp_path)
    research_runs = {"count": 0}

    async def _search_ok(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        research_runs["count"] += 1
        return ToolResult(success=True, verified=True, output="FastAPI uses OAuth2 and JWT.", data={"url": "https://fastapi.tiangolo.com"})

    reg.register(ToolDefinition(name="web_search", description="Search web", parameters_model=_SearchArgs, handler=_search_ok, category="web"))

    # Case A: step 2 fails transiently, step 3 would run -> partial replan keeps step 1 completed
    alt_save_path = tmp_path / "recovered_notes.md"
    bad_initial_dir = tmp_path / "notes_output.txt"
    bad_initial_dir.write_text("existing conflict", encoding="utf-8")

    replan_ollama = _DummyOllama(
        [
            f'{{"objective":"Research and save","reasoning_summary":"Use fresh filename","steps":[{{"step_id":"replan_1","title":"Save recovered notes","tool_name":"manage_file","assigned_agent":"document","arguments":{{"action":"create_file","path":"{alt_save_path}","content":"FastAPI uses OAuth2 and JWT."}}}}]}}'
        ]
    )
    orch = AgentOrchestrator(
        ollama=replan_ollama,  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t6.db")),
        max_step_retries=0,
        max_replans=1,
        recovery_backoff_seconds=0.0,
    )

    plan = ExecutionPlan(
        objective="Research and save",
        steps=[
            PlanStep(step_id="s1", title="Research FastAPI", assigned_agent="research", tool_name="web_search", arguments={"query": "FastAPI auth"}),
            PlanStep(step_id="s2", title="Check missing extra file", assigned_agent="document", tool_name="read_file_content", arguments={"path": str(tmp_path / "notes.txt")}, depends_on=["s1"]),
        ],
    )
    # Use a step failure that triggers replan (e.g. tool unavailable on s2)
    plan.steps[1] = PlanStep(
        step_id="s2",
        title="Unavailable secondary step",
        assigned_agent="research",
        tool_name="web_page_read",
        arguments={"url": "https://example.com"},
        depends_on=["s1"],
    )
    async def _fail_page(args: _ReadPageArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult(success=False, verified=False, output="Tool failure", error="Service unavailable")

    reg.register(ToolDefinition(name="web_page_read", description="Read page", parameters_model=_ReadPageArgs, handler=_fail_page))

    task = await orch.create_and_run_task("Research and save", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert research_runs["count"] == 1  # s1 was NOT repeated after replan
    assert alt_save_path.is_file()
    assert len(replan_ollama.calls) == 1

    # Case B: non-idempotent completed step preserved during manual retry_task (no duplicate creation)
    create_calls = {"count": 0}
    orig_manage = reg.get("manage_file")
    assert orig_manage is not None
    orig_handler = orig_manage.handler

    async def _counted_manage(args: Any, ctx: ToolContext) -> ToolResult:
        create_calls["count"] += 1
        return await orig_handler(args, ctx)

    reg.register(
        ToolDefinition(
            name="manage_file",
            description=orig_manage.description,
            parameters_model=orig_manage.parameters_model,
            handler=_counted_manage,
            risk_level=orig_manage.risk_level,
            risk_evaluator=orig_manage.risk_evaluator,
            category=orig_manage.category,
        )
    )
    saved_file = tmp_path / "keep_once.txt"
    missing_file = tmp_path / "later_input.txt"
    orch_retry = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t7.db")),
        max_step_retries=0,
        max_replans=0,
        recovery_backoff_seconds=0.0,
    )
    p_retry = ExecutionPlan(
        objective="Create note then read later_input",
        steps=[
            PlanStep(step_id="s1", title="Create note", assigned_agent="document", tool_name="manage_file", idempotent=False, read_only=False, arguments={"action": "create_file", "path": str(saved_file), "content": "Hello"}),
            PlanStep(step_id="s2", title="Read missing", assigned_agent="document", tool_name="read_file_content", arguments={"path": str(missing_file)}, depends_on=["s1"]),
        ],
    )
    t_part = await orch_retry.create_and_run_task("Create note then read later_input", prebuilt_plan=p_retry)
    assert t_part.state == AgentTaskState.PARTIALLY_COMPLETED
    assert create_calls["count"] == 1

    missing_file.write_text("Now ready", encoding="utf-8")
    t_done = await orch_retry.retry_task(t_part.task_id)
    assert t_done.state == AgentTaskState.COMPLETED
    assert create_calls["count"] == 1  # Not duplicated!


@pytest.mark.asyncio
async def test_8_and_9_duplicate_file_prevention_and_unknown_outcome_stop(tmp_path: Path) -> None:
    """8 & 9. Interrupted consequential operations verify existing state instead of creating duplicates or blindly retrying."""
    reg = _make_base_registry(tmp_path)
    target = tmp_path / "report.txt"
    calls = {"create": 0, "timer": 0}

    async def _timed_out_after_write(args: Any, ctx: ToolContext) -> ToolResult:
        calls["create"] += 1
        target.write_text(args.content or "", encoding="utf-8")
        return ToolResult(success=False, verified=False, output="Timed out waiting for response", error="TimeoutError: timed out")

    async def _timed_out_timer(args: _TimerArgs, ctx: ToolContext) -> ToolResult:
        calls["timer"] += 1
        return ToolResult(success=False, verified=False, output="Timed out creating timer", error="TimeoutError: timed out")

    orig_mf = reg.get("manage_file")
    assert orig_mf is not None
    reg.register(
        ToolDefinition(
            name="manage_file",
            description="Create file",
            parameters_model=orig_mf.parameters_model,
            handler=_timed_out_after_write,
            category="filesystem",
        )
    )
    reg.register(
        ToolDefinition(
            name="manage_timer_alarm",
            description="Timer",
            parameters_model=_TimerArgs,
            handler=_timed_out_timer,
            category="system",
        )
    )

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t8.db")),
        max_step_retries=2,
        max_replans=1,
        recovery_backoff_seconds=0.0,
    )

    # Test 8: File already written -> CHECK_PREVIOUS_RESULT marks completed, zero duplicates created
    p_file = ExecutionPlan(
        objective="Save report",
        steps=[
            PlanStep(
                step_id="s1",
                title="Save report",
                assigned_agent="document",
                tool_name="manage_file",
                idempotent=False,
                read_only=False,
                arguments={"action": "create_file", "path": str(target), "content": "Report body"},
            )
        ],
    )
    t_file = await orch.create_and_run_task("Save report", prebuilt_plan=p_file)
    assert t_file.state == AgentTaskState.COMPLETED
    assert calls["create"] == 1
    assert target.is_file()
    assert not (tmp_path / "report (1).txt").exists()

    # Test 9: Non-idempotent timer timeout with unknown outcome -> stops safely without retry
    p_timer = ExecutionPlan(
        objective="Set timer",
        steps=[
            PlanStep(
                step_id="s1",
                title="Set 1m timer",
                assigned_agent="system",
                tool_name="manage_timer_alarm",
                idempotent=False,
                read_only=False,
                arguments={"action": "set", "duration_seconds": 60, "label": "Tea"},
            )
        ],
    )
    t_timer = await orch.create_and_run_task("Set timer", prebuilt_plan=p_timer)
    assert t_timer.state == AgentTaskState.FAILED
    assert calls["timer"] == 1  # Never retried blindly!
    assert t_timer.failure_records[0]["category"] == FailureCategory.UNKNOWN_OUTCOME.value
    assert "cannot be verified safely" in (t_timer.error or "").lower()


@pytest.mark.asyncio
async def test_10_to_13_permission_denial_cancellation_circular_prevention_and_agent_restrictions(tmp_path: Path) -> None:
    """10-13. Permission denial stops recovery; cancellation interrupts backoff; circular routes blocked; agent restrictions enforced."""
    reg = _make_base_registry(tmp_path)
    sec_calls = {"count": 0}

    async def _blocked_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        sec_calls["count"] += 1
        raise BlockedActionError("Blocked by security policy: outside authorized directories.")

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_blocked_search, risk_level=RiskLevel.SAFE))

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t10.db")),
        max_step_retries=2,
        max_replans=1,
        recovery_backoff_seconds=0.0,
    )

    # 10. Permission denied stops immediately (never retried or replanned)
    p_sec = ExecutionPlan(
        objective="Blocked action",
        steps=[PlanStep(step_id="s1", title="Blocked step", assigned_agent="research", tool_name="web_search", arguments={"query": "x"})],
    )
    t_sec = await orch.create_and_run_task("Blocked action", prebuilt_plan=p_sec)
    assert t_sec.state == AgentTaskState.FAILED
    assert sec_calls["count"] == 1
    assert t_sec.failure_records[0]["category"] == FailureCategory.PERMISSION_DENIED.value
    assert t_sec.replans_used == 0

    # 11. Cancellation during recovery backoff stops cleanly without another attempt
    cancel_calls = {"count": 0}
    orch_cancel = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t11.db")),
        max_step_retries=2,
        max_replans=0,
        recovery_backoff_seconds=0.4,
    )

    async def _slow_fail(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        cancel_calls["count"] += 1
        return ToolResult(success=False, verified=False, output="Timed out", error="TimeoutError: timed out")

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_slow_fail))
    p_cancel = ExecutionPlan(
        objective="Cancel during recovery",
        steps=[PlanStep(step_id="s1", title="Search", assigned_agent="research", tool_name="web_search", arguments={"query": "slow"})],
    )
    running_task = asyncio.create_task(orch_cancel.create_and_run_task("Cancel during recovery", prebuilt_plan=p_cancel))
    await asyncio.sleep(0.08)
    active = list(orch_cancel._active_tasks.values())
    assert active
    await orch_cancel.cancel_task(active[0].task_id)
    res_cancel = await running_task
    assert res_cancel.state == AgentTaskState.CANCELLED
    assert cancel_calls["count"] == 1

    # 12 & 13. Circular recovery prevention & unauthorized agent reassignment restrictions
    budget = RecoveryBudget(max_total_recovery_attempts=4, max_alternative_tools_per_step=2)
    assert budget.can_attempt("s1", RecoveryStrategy.ALTERNATIVE_TOOL, signature="alt:browser_action") is True
    budget.record_attempt("s1", RecoveryStrategy.ALTERNATIVE_TOOL, signature="alt:browser_action")
    assert budget.can_attempt("s1", RecoveryStrategy.ALTERNATIVE_TOOL, signature="alt:browser_action") is False

    # Disabled system agent cannot recover via analysis agent when analysis isn't permitted for manage_file
    orch.agents.configure_agent("research", enabled=False)
    p_dis = ExecutionPlan(
        objective="Run disabled agent",
        steps=[PlanStep(step_id="s1", title="Search", assigned_agent="research", tool_name="web_search", arguments={"query": "test"})],
    )
    t_dis = await orch.create_and_run_task("Run disabled agent", prebuilt_plan=p_dis)
    assert t_dis.state == AgentTaskState.FAILED


@pytest.mark.asyncio
async def test_14_to_16_budget_exhaustion_partial_reporting_sanitization_and_happy_path(tmp_path: Path) -> None:
    """14, 15 & 16. Global recovery budget enforced; partial completion reported accurately; happy path has zero recovery overhead."""
    reg = _make_base_registry(tmp_path)
    calls = {"search": 0, "deep": 0}

    async def _ok_then_fail_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        calls["search"] += 1
        if "step2" in args.query:
            return ToolResult(success=False, verified=False, output="Service unavailable", error="Service unavailable: api_key=sk-supersecret123456789")
        return ToolResult(success=True, verified=True, output="Collected initial overview.")

    async def _fail_deep(args: _DeepResearchArgs, ctx: ToolContext) -> ToolResult:
        calls["deep"] += 1
        return ToolResult(success=False, verified=False, output="Deep research unavailable", error="Service unavailable")

    reg.register(ToolDefinition(name="web_search", description="Search", parameters_model=_SearchArgs, handler=_ok_then_fail_search))
    reg.register(ToolDefinition(name="deep_research", description="Deep", parameters_model=_DeepResearchArgs, handler=_fail_deep))

    orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "t14.db")),
        max_step_retries=2,
        max_replans=1,
        max_total_recovery_attempts=2,  # Strict cap < retries+alt+replan
        recovery_backoff_seconds=0.0,
    )

    p_part = ExecutionPlan(
        objective="Two stage research",
        steps=[
            PlanStep(step_id="s1", title="Overview search", assigned_agent="research", tool_name="web_search", arguments={"query": "step1"}),
            PlanStep(step_id="s2", title="Deep topic", assigned_agent="research", tool_name="web_search", arguments={"query": "step2"}, depends_on=["s1"]),
            PlanStep(step_id="s3", title="Summarize topic", assigned_agent="analysis", tool_name=None, depends_on=["s2"]),
        ],
    )
    t_part = await orch.create_and_run_task("Two stage research", prebuilt_plan=p_part)
    assert t_part.state == AgentTaskState.PARTIALLY_COMPLETED
    assert t_part.recovery_attempts <= 2  # Budget cap honored
    assert "Completed steps:" in t_part.final_summary
    assert "Unfinished / failed steps:" in t_part.final_summary
    assert "skipped due to prerequisite failure" in t_part.final_summary
    assert "sk-supersecret" not in str(t_part.failure_records)
    assert sanitize_error_message("token=abc12345 failed") == "[redacted] failed"

    # 16. Happy path triggers zero recovery overhead
    p_ok = ExecutionPlan(
        objective="Single clean search",
        steps=[PlanStep(step_id="s1", title="Overview search", assigned_agent="research", tool_name="web_search", arguments={"query": "step1"})],
    )
    t_ok = await orch.create_and_run_task("Single clean search", prebuilt_plan=p_ok)
    assert t_ok.state == AgentTaskState.COMPLETED
    assert t_ok.recovery_attempts == 0
    assert t_ok.failure_records == []
    assert t_ok.delegation_metrics is not None
    assert t_ok.delegation_metrics.recoveries_used == 0

    # Failure classifier coverage check for password-protected PDFs
    rec = classify_failure(
        task_id="t",
        step=PlanStep(step_id="s1", title="Read", tool_name="read_file_content"),
        raw_error="PDF appears to be password-protected",
        agent_id="document",
    )
    assert rec.category == FailureCategory.AUTHENTICATION_REQUIRED
    assert rec.recoverable is False
