"""Phase 6 unit and API tests for Autonomous Agent Intelligence & Multi-Step Execution."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest

from jarvis.agent import (
    AgentOrchestrator,
    AgentPlanner,
    AgentTask,
    AgentTaskState,
    AgentTaskStore,
    AutonomyMode,
    ExecutionPlan,
    PlanStep,
    PlanValidationError,
    StepStatus,
    should_use_agent,
    validate_plan,
)
from jarvis.config import Settings
from jarvis.main import create_app
from jarvis.memory.store import SQLiteMemoryStore
from jarvis.tools import create_default_tool_registry
from jarvis.tools.security import EmergencyStopActiveError, EmergencyStopController, RiskLevel


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent_tasks.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        authorized_roots=[str(tmp_path)],
        autonomy_mode="intelligent",
        agent_max_steps=8,
        agent_max_tool_calls=12,
        agent_max_replans=2,
        agent_step_timeout_seconds=15.0,
        agent_max_step_retries=1,
    )


def _make_tools(tmp_path: Path) -> tuple[Any, EmergencyStopController]:
    registry = create_default_tool_registry(authorized_roots=[tmp_path])
    return registry, registry.emergency_stop


class _DummyOllama:
    def __init__(self, responses: List[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, Any]], **kwargs: Any) -> Any:
        self.calls.append({"messages": messages, **kwargs})
        content = self.responses.pop(0) if self.responses else "{}"
        return SimpleNamespace(content=content)

    async def chat_stream(self, messages: List[Dict[str, Any]], **kwargs: Any):
        self.calls.append({"messages": messages, **kwargs})
        yield "ok"


def test_should_use_agent_routing() -> None:
    assert should_use_agent("Hello Jarvis, how are you today?") is False
    assert should_use_agent("Open Safari") is False
    assert should_use_agent("What time is it?") is False
    assert should_use_agent("Create a folder demo and then write a file inside it") is True
    assert should_use_agent("Check system info, then create a summary file") is True
    assert should_use_agent("Read notes.txt and write summary.md") is True


def test_validate_plan_checks_tools_args_cycles_and_risk(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)

    # Unknown tool
    bad_tool_plan = ExecutionPlan(
        objective="Bad tool",
        steps=[PlanStep(step_id="s1", title="x", tool_name="nonexistent_tool", arguments={})],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(bad_tool_plan, registry)

    # Invalid arguments
    bad_args_plan = ExecutionPlan(
        objective="Bad args",
        steps=[
            PlanStep(
                step_id="s1",
                title="Missing action",
                tool_name="manage_file",
                arguments={"path": str(tmp_path / "a.txt")},
            )
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(bad_args_plan, registry)

    # Dependency cycle
    cycle_plan = ExecutionPlan(
        objective="Cycle",
        steps=[
            PlanStep(step_id="s1", title="a", tool_name="get_system_info", arguments={}, depends_on=["s2"]),
            PlanStep(step_id="s2", title="b", tool_name="get_system_info", arguments={}, depends_on=["s1"]),
        ],
    )
    with pytest.raises(PlanValidationError):
        validate_plan(cycle_plan, registry)

    # Valid plan computes true RiskLevel and idempotent=False
    valid_plan = ExecutionPlan(
        objective="Trash a file",
        steps=[
            PlanStep(
                step_id="s1",
                title="Trash file",
                tool_name="manage_file",
                arguments={"action": "trash", "path": str(tmp_path / "a.txt")},
            )
        ],
    )
    validated = validate_plan(valid_plan, registry)
    assert validated.steps[0].risk_level == RiskLevel.CONFIRMATION_REQUIRED
    assert validated.steps[0].idempotent is False


@pytest.mark.asyncio
async def test_orchestrator_concurrent_safe_steps_and_template_passing(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)
    memory = SQLiteMemoryStore(db_path=tmp_path / "mem.db")
    store = AgentTaskStore(db_path=tmp_path / "agent.db")
    orchestrator = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        memory=memory,
        store=store,
        default_autonomy=AutonomyMode.INTELLIGENT,
    )

    out_file = tmp_path / "summary.txt"
    plan = ExecutionPlan(
        objective="Gather time and system info and write summary",
        steps=[
            PlanStep(step_id="s1", title="Get info 1", tool_name="get_system_info", arguments={}),
            PlanStep(step_id="s2", title="Get info 2", tool_name="get_system_info", arguments={}),
            PlanStep(
                step_id="s3",
                title="Write summary",
                tool_name="manage_file",
                arguments={
                    "action": "create_file",
                    "path": str(out_file),
                    "content": "Time={{s1.output}} | Sys={{s2.output}}",
                },
                depends_on=["s1", "s2"],
            ),
        ],
    )

    task = await orchestrator.create_and_run_task(
        "Gather time and system info and write summary",
        prebuilt_plan=plan,
    )
    assert task.state == AgentTaskState.COMPLETED
    assert task.progress == 1.0
    assert out_file.exists()
    content = out_file.read_text(encoding="utf-8")
    assert "Time=" in content and "Sys=" in content
    assert "{{" not in content


@pytest.mark.asyncio
async def test_orchestrator_non_idempotent_duplicate_guard(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)
    store = AgentTaskStore(db_path=tmp_path / "agent.db")
    orchestrator = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        store=store,
    )

    target = tmp_path / "dup.txt"
    plan = ExecutionPlan(
        objective="Write once",
        steps=[
            PlanStep(
                step_id="s1",
                title="First write",
                tool_name="manage_file",
                arguments={"action": "create_file", "path": str(target), "content": "v1"},
            ),
            PlanStep(
                step_id="s2",
                title="Duplicate write",
                tool_name="manage_file",
                arguments={"action": "create_file", "path": str(target), "content": "v1"},
                depends_on=["s1"],
            ),
        ],
    )
    task = await orchestrator.create_and_run_task("Write once", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert task.plan is not None
    assert task.plan.steps[1].status == StepStatus.SKIPPED


@pytest.mark.asyncio
async def test_assisted_and_intelligent_approval_flows(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)
    store = AgentTaskStore(db_path=tmp_path / "agent.db")
    orchestrator = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        store=store,
    )

    # ASSISTED: waits for plan approval before executing safe steps
    assisted_plan = ExecutionPlan(
        objective="Check system info in assisted mode",
        steps=[PlanStep(step_id="s1", title="Check system info", tool_name="get_system_info", arguments={})],
    )
    t1 = await orchestrator.create_and_run_task(
        "Check system info in assisted mode",
        autonomy_mode=AutonomyMode.ASSISTED,
        prebuilt_plan=assisted_plan,
    )
    assert t1.state == AgentTaskState.WAITING_FOR_APPROVAL
    assert t1.plan_approved is False

    t1_done = await orchestrator.approve_task(t1.task_id)
    assert t1_done.state == AgentTaskState.COMPLETED

    # INTELLIGENT: auto-runs safe step, pauses on CONFIRMATION_REQUIRED trash
    trash_target = tmp_path / "to_trash.txt"
    trash_target.write_text("bye", encoding="utf-8")
    intel_plan = ExecutionPlan(
        objective="Check system info then trash file",
        steps=[
            PlanStep(step_id="s1", title="Get system info", tool_name="get_system_info", arguments={}),
            PlanStep(
                step_id="s2",
                title="Trash file",
                tool_name="manage_file",
                arguments={"action": "trash", "path": str(trash_target)},
                depends_on=["s1"],
            ),
        ],
    )
    t2 = await orchestrator.create_and_run_task(
        "Check system info then trash file",
        autonomy_mode=AutonomyMode.INTELLIGENT,
        prebuilt_plan=intel_plan,
    )
    assert t2.state == AgentTaskState.WAITING_FOR_APPROVAL
    assert t2.plan is not None
    assert t2.plan.steps[0].status == StepStatus.COMPLETED
    assert t2.pending_approval_id is not None
    assert t2.pending_step_id == "s2"

    t2_done = await orchestrator.approve_task(t2.task_id)
    assert t2_done.state == AgentTaskState.COMPLETED
    assert not trash_target.exists()


@pytest.mark.asyncio
async def test_pause_resume_personality_switch_cancel_and_restart_recovery(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)
    db_path = tmp_path / "agent.db"
    store = AgentTaskStore(db_path=db_path)
    orchestrator = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        store=store,
    )

    plan = ExecutionPlan(
        objective="Pause and resume",
        steps=[
            PlanStep(step_id="s1", title="Step 1", tool_name="get_system_info", arguments={}),
            PlanStep(step_id="s2", title="Step 2", tool_name="get_system_info", arguments={}, depends_on=["s1"]),
        ],
    )
    t = await orchestrator.create_and_run_task(
        "Pause and resume",
        autonomy_mode=AutonomyMode.ASSISTED,
        personality_id="jarvis",
        prebuilt_plan=plan,
    )
    paused = await orchestrator.pause_task(t.task_id)
    assert paused.state == AgentTaskState.PAUSED

    # Switch personality to FRIDAY on resume
    resumed = await orchestrator.resume_task(t.task_id, personality_id="friday")
    assert resumed.personality_id == "friday"
    assert resumed.state == AgentTaskState.COMPLETED

    # Restart recovery: RUNNING task becomes PAUSED on new store initialization
    t_running = await orchestrator.create_and_run_task(
        "Simulate crash",
        autonomy_mode=AutonomyMode.ASSISTED,
        prebuilt_plan=ExecutionPlan(
            objective="Simulate crash",
            steps=[PlanStep(step_id="s1", title="Step 1", tool_name="get_system_info", arguments={})],
        ),
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE agent_tasks SET state = ? WHERE task_id = ?",
            (AgentTaskState.RUNNING.value, t_running.task_id),
        )
        conn.commit()

    recovered_store = AgentTaskStore(db_path=db_path)
    recovered_task = await recovered_store.get(t_running.task_id)
    assert recovered_task is not None
    assert recovered_task.state == AgentTaskState.PAUSED

    cancelled = await orchestrator.cancel_task(t_running.task_id)
    assert cancelled.state == AgentTaskState.CANCELLED


@pytest.mark.asyncio
async def test_emergency_stop_and_task_isolation(tmp_path: Path) -> None:
    registry, stop = _make_tools(tmp_path)
    store = AgentTaskStore(db_path=tmp_path / "agent.db")
    orchestrator = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        store=store,
    )

    # Concurrent isolated tasks
    f1 = tmp_path / "task1.txt"
    f2 = tmp_path / "task2.txt"
    p1 = ExecutionPlan(
        objective="Write task1",
        steps=[
            PlanStep(
                step_id="s1",
                title="Write 1",
                tool_name="manage_file",
                arguments={"action": "create_file", "path": str(f1), "content": "secret_one"},
            )
        ],
    )
    p2 = ExecutionPlan(
        objective="Write task2",
        steps=[
            PlanStep(
                step_id="s1",
                title="Write 2",
                tool_name="manage_file",
                arguments={"action": "create_file", "path": str(f2), "content": "secret_two"},
            )
        ],
    )
    r1, r2 = await asyncio.gather(
        orchestrator.create_and_run_task("Write task1", prebuilt_plan=p1),
        orchestrator.create_and_run_task("Write task2", prebuilt_plan=p2),
    )
    assert r1.state == AgentTaskState.COMPLETED
    assert r2.state == AgentTaskState.COMPLETED
    assert f1.read_text(encoding="utf-8") == "secret_one"
    assert f2.read_text(encoding="utf-8") == "secret_two"

    # Emergency stop blocks execution
    stop.trigger("Test stop")
    with pytest.raises(EmergencyStopActiveError):
        await orchestrator.create_and_run_task(
            "Blocked by stop",
            prebuilt_plan=ExecutionPlan(
                objective="Blocked",
                steps=[PlanStep(step_id="s1", title="Info", tool_name="get_system_info", arguments={})],
            ),
        )


@pytest.mark.asyncio
async def test_replan_on_failure_and_budget_limit(tmp_path: Path) -> None:
    registry, _ = _make_tools(tmp_path)
    store = AgentTaskStore(db_path=tmp_path / "agent.db")

    # Mock LLM returns a fallback plan during replan()
    fallback_json = json.dumps(
        {
            "objective": "Fallback system info",
            "reasoning_summary": "Read failed, use get_system_info instead",
            "steps": [
                {
                    "step_id": "r1",
                    "title": "Get system info fallback",
                    "tool_name": "get_system_info",
                    "arguments": {},
                    "depends_on": [],
                    "expected_output": "System info",
                    "risk_level": "SAFE",
                }
            ],
        }
    )
    ollama = _DummyOllama(responses=[fallback_json])
    orchestrator = AgentOrchestrator(
        ollama=ollama,  # type: ignore[arg-type]
        tools=registry,
        store=store,
        max_replans=1,
    )

    failing_plan = ExecutionPlan(
        objective="Read missing file then recover",
        steps=[
            PlanStep(
                step_id="s1",
                title="Read missing file",
                tool_name="read_file_content",
                arguments={"path": str(tmp_path / "missing.txt")},
            )
        ],
    )
    task = await orchestrator.create_and_run_task("Read missing file then recover", prebuilt_plan=failing_plan)
    assert task.state == AgentTaskState.COMPLETED
    assert task.replans_used == 1
    assert any(s.step_id == "r1" and s.status == StepStatus.COMPLETED for s in task.plan.steps)  # type: ignore[union-attr]

    # Budget limit test
    budget_orch = AgentOrchestrator(
        ollama=_DummyOllama(),  # type: ignore[arg-type]
        tools=registry,
        store=store,
        max_tool_calls=1,
        max_replans=0,
    )
    two_step_plan = ExecutionPlan(
        objective="Exceed budget",
        steps=[
            PlanStep(step_id="s1", title="1", tool_name="get_system_info", arguments={}),
            PlanStep(step_id="s2", title="2", tool_name="get_system_info", arguments={}, depends_on=["s1"]),
        ],
    )
    t_budget = await budget_orch.create_and_run_task("Exceed budget", prebuilt_plan=two_step_plan)
    assert t_budget.state in (AgentTaskState.FAILED, AgentTaskState.PARTIALLY_COMPLETED)
    assert "budget" in (t_budget.error or "").lower()


@pytest.mark.asyncio
async def test_agent_api_endpoints(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    engine = app.state.engine

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Update autonomy mode
        resp = await client.patch("/agent/autonomy", params={"mode": "autonomous"})
        assert resp.status_code == 200
        assert resp.json()["autonomy_mode"] == "autonomous"

        resp_back = await client.patch("/agent/autonomy", params={"mode": "intelligent"})
        assert resp_back.status_code == 200
        assert resp_back.json()["autonomy_mode"] == "intelligent"

        # Seed a task directly in store to verify list/inspect/pause/cancel endpoints cleanly
        seed = AgentTask(
            task_id="seed_api_task_1",
            objective="Test API task",
            session_id="api",
            personality_id="jarvis",
            autonomy_mode=AutonomyMode.ASSISTED,
            state=AgentTaskState.WAITING_FOR_APPROVAL,
        )
        await engine.agent.store.save(seed)

        list_resp = await client.get("/agent/tasks")
        assert list_resp.status_code == 200
        assert any(t["task_id"] == seed.task_id for t in list_resp.json())

        get_resp = await client.get(f"/agent/tasks/{seed.task_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["objective"] == "Test API task"

        pause_resp = await client.post(f"/agent/tasks/{seed.task_id}/pause")
        assert pause_resp.status_code == 200
        assert pause_resp.json()["state"] == "PAUSED"

        cancel_resp = await client.post(f"/agent/tasks/{seed.task_id}/cancel")
        assert cancel_resp.status_code == 200
        assert cancel_resp.json()["state"] == "CANCELLED"
