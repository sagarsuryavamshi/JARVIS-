"""Autonomous Agent Orchestrator implementing Understand -> Plan -> Execute -> Observe -> Evaluate -> Replan -> Verify."""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set

from jarvis.agent.models import (
    AgentTask,
    AgentTaskState,
    AutonomyMode,
    ExecutionPlan,
    PlanStep,
    StepStatus,
    utc_now_iso,
)
from jarvis.agent.persistence import AgentTaskStore
from jarvis.agent.planner import AgentPlanner, PlanValidationError, validate_plan
from jarvis.memory.models import MemoryCategory
from jarvis.memory.store import SQLiteMemoryStore
from jarvis.tools.registry import ToolRegistry, ToolResult
from jarvis.tools.security import (
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    RiskLevel,
    canonical_args_hash,
    redact_sensitive_args,
)

if TYPE_CHECKING:
    from jarvis.core.ollama_client import OllamaClient

logger = logging.getLogger("jarvis.agent.orchestrator")

_TEMPLATE_RE = re.compile(r"\{\{([a-zA-Z0-9_-]+)\.output\}\}")


@dataclass
class AgentEvent:
    """Real-time progress event emitted for SSE, CLI, voice milestones, and future Tauri UI."""

    task_id: str
    state: str
    event: str
    message: str
    progress: float = 0.0
    step_id: Optional[str] = None
    timestamp: str = field(default_factory=utc_now_iso)


AgentEventListener = Callable[[AgentEvent], None]


class AgentOrchestrator:
    """Goal-oriented multi-step task execution engine sharing existing LLM, tools, and memory."""

    def __init__(
        self,
        *,
        ollama: OllamaClient,
        tools: ToolRegistry,
        memory: Optional[SQLiteMemoryStore] = None,
        store: Optional[AgentTaskStore] = None,
        planner: Optional[AgentPlanner] = None,
        default_autonomy: AutonomyMode = AutonomyMode.INTELLIGENT,
        max_steps: int = 8,
        max_tool_calls: int = 12,
        max_replans: int = 2,
        step_timeout_seconds: float = 35.0,
        max_step_retries: int = 1,
    ) -> None:
        self.ollama = ollama
        self.tools = tools
        self.memory = memory
        self.store = store or AgentTaskStore()
        self.planner = planner or AgentPlanner(
            ollama=ollama,
            tools=tools,
            memory=memory,
            max_steps=max_steps,
        )
        self.autonomy_mode = default_autonomy
        self.max_steps = max_steps
        self.max_tool_calls = max_tool_calls
        self.max_replans = max_replans
        self.step_timeout_seconds = step_timeout_seconds
        self.max_step_retries = max_step_retries

        self._listeners: List[AgentEventListener] = []
        self._active_tasks: Dict[str, AgentTask] = {}
        self._pause_flags: Set[str] = set()
        self._cancel_flags: Set[str] = set()
        self._non_idempotent_executed: Dict[str, Set[str]] = {}

        self.tools.emergency_stop.register_stop_callback(self._on_emergency_stop)

    def subscribe(self, listener: AgentEventListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: AgentEventListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _emit(
        self,
        task: AgentTask,
        event: str,
        message: str,
        step_id: Optional[str] = None,
    ) -> None:
        ev = AgentEvent(
            task_id=task.task_id,
            state=task.state.value,
            event=event,
            message=message,
            progress=task.progress,
            step_id=step_id,
        )
        for listener in list(self._listeners):
            try:
                listener(ev)
            except Exception as exc:  # pragma: no cover
                logger.debug("Agent event listener error: %s", exc)

    def _on_emergency_stop(self) -> None:
        for tid, task in list(self._active_tasks.items()):
            if task.state in (AgentTaskState.RUNNING, AgentTaskState.PLANNING):
                self._cancel_flags.add(tid)

    def set_autonomy_mode(self, mode: AutonomyMode) -> AutonomyMode:
        self.autonomy_mode = mode
        return self.autonomy_mode

    async def get_task(self, task_id: str) -> Optional[AgentTask]:
        if task_id in self._active_tasks:
            return self._active_tasks[task_id]
        return await self.store.get(task_id)

    async def list_tasks(
        self,
        session_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[AgentTask]:
        return await self.store.list_tasks(session_id=session_id, limit=limit)

    async def get_active_task(self, session_id: Optional[str] = None) -> Optional[AgentTask]:
        for task in reversed(list(self._active_tasks.values())):
            if session_id and task.session_id != session_id:
                continue
            if task.state in (
                AgentTaskState.PLANNING,
                AgentTaskState.RUNNING,
                AgentTaskState.WAITING_FOR_APPROVAL,
                AgentTaskState.PAUSED,
            ):
                return task
        persisted = await self.store.list_tasks(session_id=session_id, limit=10)
        for t in persisted:
            if t.state in (AgentTaskState.WAITING_FOR_APPROVAL, AgentTaskState.PAUSED):
                return t
        return None

    async def create_and_run_task(
        self,
        objective: str,
        *,
        session_id: str = "default",
        personality_id: str = "jarvis",
        autonomy_mode: Optional[AutonomyMode] = None,
        prebuilt_plan: Optional[ExecutionPlan] = None,
        plan_think: bool = False,
    ) -> AgentTask:
        """Create a persistent task, plan it, and execute according to autonomy mode."""
        self.tools.emergency_stop.check()
        mode = autonomy_mode or self.autonomy_mode
        task = AgentTask(
            task_id=uuid.uuid4().hex[:12],
            session_id=session_id,
            personality_id=personality_id,
            objective=objective.strip(),
            autonomy_mode=mode,
            state=AgentTaskState.PLANNING,
        )
        task.add_history("created", f"Objective: {task.objective}")
        self._active_tasks[task.task_id] = task
        self._non_idempotent_executed[task.task_id] = set()
        await self.store.save(task)
        self._emit(task, "planning", "Analyzing objective and building execution plan.")

        try:
            plan = (
                validate_plan(prebuilt_plan, self.tools, max_steps=self.max_steps)
                if prebuilt_plan is not None
                else await self.planner.create_plan(task.objective, think=plan_think)
            )
            task.plan = plan
            task.add_history("planned", f"Created {len(plan.steps)}-step plan.")
        except Exception as exc:
            task.state = AgentTaskState.FAILED
            task.error = f"Planning failed: {exc}"
            task.final_summary = task.error
            task.completed_at = utc_now_iso()
            task.add_history("plan_failed", str(exc))
            await self.store.save(task)
            self._emit(task, "failed", task.error)
            return task

        if mode == AutonomyMode.ASSISTED and not task.plan_approved:
            task.state = AgentTaskState.WAITING_FOR_APPROVAL
            task.add_history("awaiting_plan_approval", "ASSISTED mode requires plan approval.")
            await self.store.save(task)
            self._emit(task, "waiting_for_approval", "Plan ready; awaiting approval to proceed.")
            return task

        return await self._execute_loop(task)

    async def approve_task(
        self,
        task_id: str,
        approval_id: Optional[str] = None,
    ) -> AgentTask:
        """Approve a waiting plan or consequential step and resume execution."""
        task = await self.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.state != AgentTaskState.WAITING_FOR_APPROVAL:
            raise ValueError(f"Task '{task_id}' is in state {task.state.value}, not WAITING_FOR_APPROVAL.")

        self._active_tasks[task.task_id] = task
        self._non_idempotent_executed.setdefault(task.task_id, set())

        if task.pending_approval_id:
            aid = approval_id or task.pending_approval_id
            self.tools.approvals.approve(aid)
            task.add_history("step_approved", f"Approved step '{task.pending_step_id}' ({aid}).")
            return await self._execute_loop(task, granted_approval_id=aid)

        task.plan_approved = True
        task.add_history("plan_approved", "Execution plan approved.")
        return await self._execute_loop(task)

    async def pause_task(self, task_id: str) -> AgentTask:
        task = await self.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        self._pause_flags.add(task_id)
        if task.state in (AgentTaskState.PENDING, AgentTaskState.PLANNING, AgentTaskState.RUNNING, AgentTaskState.WAITING_FOR_APPROVAL):
            task.state = AgentTaskState.PAUSED
            task.add_history("paused", "Task paused by user.")
            await self.store.save(task)
            self._emit(task, "paused", "Task paused.")
        return task

    async def resume_task(self, task_id: str, personality_id: Optional[str] = None) -> AgentTask:
        task = await self.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.state != AgentTaskState.PAUSED:
            raise ValueError(f"Task '{task_id}' cannot be resumed from state {task.state.value}.")
        self._pause_flags.discard(task_id)
        self._active_tasks[task.task_id] = task
        self._non_idempotent_executed.setdefault(task.task_id, set())
        if personality_id:
            task.personality_id = personality_id
        task.add_history("resumed", "Task resumed.")
        return await self._execute_loop(task)

    async def cancel_task(self, task_id: str) -> AgentTask:
        task = await self.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        self._cancel_flags.add(task_id)
        task.state = AgentTaskState.CANCELLED
        task.completed_at = utc_now_iso()
        if task.plan:
            for s in task.plan.steps:
                if s.status in (StepStatus.PENDING, StepStatus.RUNNING, StepStatus.WAITING_FOR_APPROVAL):
                    s.status = StepStatus.CANCELLED
        task.final_summary = "Task cancelled."
        task.add_history("cancelled", "Task cancelled by user.")
        await self.store.save(task)
        self._emit(task, "cancelled", "Task cancelled.")
        return task

    async def retry_task(self, task_id: str, personality_id: Optional[str] = None) -> AgentTask:
        """Retry a failed, partially completed, or cancelled task without re-running completed non-idempotent steps."""
        task = await self.get_task(task_id)
        if task is None:
            raise KeyError(f"Task '{task_id}' not found.")
        if task.state not in (
            AgentTaskState.FAILED,
            AgentTaskState.PARTIALLY_COMPLETED,
            AgentTaskState.CANCELLED,
        ):
            raise ValueError(f"Task '{task_id}' in state {task.state.value} cannot be retried.")

        self._cancel_flags.discard(task_id)
        self._pause_flags.discard(task_id)
        self._active_tasks[task.task_id] = task
        executed_non_idem: Set[str] = set()
        if task.plan:
            for s in task.plan.steps:
                if s.status == StepStatus.COMPLETED and not s.idempotent:
                    executed_non_idem.add(s.step_id)
                elif s.status in (StepStatus.FAILED, StepStatus.CANCELLED, StepStatus.WAITING_FOR_APPROVAL):
                    s.status = StepStatus.PENDING
                    s.error = None
        self._non_idempotent_executed[task.task_id] = executed_non_idem

        if personality_id:
            task.personality_id = personality_id
        task.error = None
        task.completed_at = None
        task.pending_approval_id = None
        task.pending_step_id = None
        task.add_history("retried", "Retrying incomplete steps without repeating completed external actions.")

        if task.plan is None:
            try:
                task.plan = await self.planner.create_plan(task.objective)
            except Exception as exc:
                task.state = AgentTaskState.FAILED
                task.error = f"Re-planning failed: {exc}"
                task.final_summary = task.error
                task.completed_at = utc_now_iso()
                await self.store.save(task)
                self._emit(task, "failed", task.error)
                return task

        return await self._execute_loop(task)

    async def clear_finished_tasks(
        self,
        task_ids: Optional[List[str]] = None,
    ) -> int:
        """Delete finished (completed/failed/cancelled) task records without interrupting running tasks."""
        finished_states = {
            AgentTaskState.COMPLETED,
            AgentTaskState.PARTIALLY_COMPLETED,
            AgentTaskState.FAILED,
            AgentTaskState.CANCELLED,
        }
        all_tasks = await self.store.list_tasks(limit=200)
        target_set = {t.strip() for t in (task_ids or []) if t.strip()}
        deleted = 0
        for t in all_tasks:
            if t.state not in finished_states:
                continue
            if target_set and t.task_id not in target_set:
                continue
            if await self.store.delete(t.task_id):
                self._active_tasks.pop(t.task_id, None)
                deleted += 1
        return deleted

    @staticmethod
    def sanitize_task_for_api(task: AgentTask) -> Dict[str, Any]:
        """Serialize a task with sensitive tool arguments redacted for dashboard display."""
        payload = task.model_dump()
        plan = payload.get("plan")
        if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
            for step in plan["steps"]:
                if isinstance(step, dict) and isinstance(step.get("arguments"), dict):
                    step["arguments"] = redact_sensitive_args(step["arguments"])
        return payload

    def _resolve_step_arguments(self, task: AgentTask, step: PlanStep) -> Dict[str, Any]:
        """Resolve `{{step_id.output}}` references from this task's own isolated steps only."""
        assert task.plan is not None
        outputs_by_id = {
            s.step_id: s.result_output
            for s in task.plan.steps
            if s.status == StepStatus.COMPLETED
        }
        resolved = copy.deepcopy(step.arguments)

        def _subst(val: Any) -> Any:
            if isinstance(val, str):
                return _TEMPLATE_RE.sub(
                    lambda m: outputs_by_id.get(m.group(1), m.group(0)),
                    val,
                )
            if isinstance(val, dict):
                return {k: _subst(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_subst(v) for v in val]
            return val

        return _subst(resolved)

    async def _run_single_step(
        self,
        task: AgentTask,
        step: PlanStep,
        granted_approval_id: Optional[str] = None,
    ) -> Optional[ConfirmationRequiredError]:
        """Execute a single step with timeout, idempotency guard, and verification."""
        if task.tool_calls_used >= self.max_tool_calls:
            step.status = StepStatus.FAILED
            step.error = f"Execution budget exceeded ({self.max_tool_calls} tool calls)."
            return None

        step.status = StepStatus.RUNNING
        step.attempts += 1
        self._emit(task, "step_started", f"Starting: {step.title}", step_id=step.step_id)

        if not step.tool_name:
            # Synthesis-only step (no tool call): summarize verified prior outputs
            assert task.plan is not None
            prior = [
                f"{s.title}: {s.result_output}"
                for s in task.plan.steps
                if s.step_id in step.depends_on and s.status == StepStatus.COMPLETED
            ]
            step.result_output = "\n".join(prior) if prior else step.description
            step.verified = True
            step.status = StepStatus.COMPLETED
            return None

        resolved_args = self._resolve_step_arguments(task, step)
        args_hash = canonical_args_hash(step.tool_name, resolved_args)

        if not step.idempotent and args_hash in self._non_idempotent_executed.get(task.task_id, set()):
            step.status = StepStatus.SKIPPED
            step.result_output = "Skipped duplicate non-idempotent operation."
            step.verified = True
            return None

        aid = granted_approval_id if task.pending_step_id == step.step_id else None
        task.tool_calls_used += 1

        try:
            res: ToolResult = await asyncio.wait_for(
                self.tools.execute(
                    step.tool_name,
                    resolved_args,
                    session_id=task.session_id,
                    personality_id=task.personality_id,
                    approval_id=aid,
                ),
                timeout=self.step_timeout_seconds,
            )
            step.result_output = res.output
            step.result_data = res.data
            step.verified = res.verified
            if res.success:
                step.status = StepStatus.COMPLETED
                if not step.idempotent:
                    self._non_idempotent_executed.setdefault(task.task_id, set()).add(args_hash)
                if task.pending_step_id == step.step_id:
                    task.pending_approval_id = None
                    task.pending_step_id = None
            else:
                step.status = StepStatus.FAILED
                step.error = res.error or res.output
        except ConfirmationRequiredError as exc:
            step.status = StepStatus.WAITING_FOR_APPROVAL
            task.state = AgentTaskState.WAITING_FOR_APPROVAL
            task.pending_approval_id = exc.approval.approval_id
            task.pending_step_id = step.step_id
            return exc
        except (BlockedActionError, EmergencyStopActiveError) as exc:
            step.status = StepStatus.FAILED
            step.error = str(exc)
            step.result_output = str(exc)
        except asyncio.TimeoutError:
            step.status = StepStatus.FAILED
            step.error = f"Step '{step.step_id}' timed out after {self.step_timeout_seconds}s."
        except Exception as exc:
            step.status = StepStatus.FAILED
            step.error = str(exc)

        return None

    async def _execute_loop(
        self,
        task: AgentTask,
        granted_approval_id: Optional[str] = None,
    ) -> AgentTask:
        assert task.plan is not None
        task.state = AgentTaskState.RUNNING
        await self.store.save(task)

        while True:
            if task.task_id in self._cancel_flags:
                return await self.cancel_task(task.task_id)
            if task.task_id in self._pause_flags:
                task.state = AgentTaskState.PAUSED
                await self.store.save(task)
                return task
            try:
                self.tools.emergency_stop.check()
            except EmergencyStopActiveError as exc:
                task.state = AgentTaskState.CANCELLED
                task.error = str(exc)
                task.final_summary = str(exc)
                task.completed_at = utc_now_iso()
                await self.store.save(task)
                self._emit(task, "emergency_stop", str(exc))
                return task

            by_id = {s.step_id: s for s in task.plan.steps}
            ready_steps = [
                s
                for s in task.plan.steps
                if s.status in (StepStatus.PENDING, StepStatus.WAITING_FOR_APPROVAL)
                and all(by_id[d].status == StepStatus.COMPLETED for d in s.depends_on)
            ]

            if not ready_steps:
                break

            # Execute safe independent steps concurrently; consequential/approval steps sequentially
            safe_batch = [
                s for s in ready_steps
                if s.risk_level == RiskLevel.SAFE and s.status == StepStatus.PENDING
            ]
            if len(safe_batch) > 1:
                await asyncio.gather(*(self._run_single_step(task, s) for s in safe_batch))
                executed_batch = safe_batch
            else:
                step = ready_steps[0]
                conf_err = await self._run_single_step(task, step, granted_approval_id=granted_approval_id)
                granted_approval_id = None
                if conf_err is not None:
                    task.recalculate_progress()
                    task.add_history("waiting_for_approval", conf_err.approval.summary)
                    await self.store.save(task)
                    self._emit(
                        task,
                        "waiting_for_approval",
                        f"Approval required: {conf_err.approval.summary}",
                        step_id=step.step_id,
                    )
                    return task
                executed_batch = [step]

            # Evaluate outcomes, retry transient idempotent failures, or replan
            for s in executed_batch:
                if s.status == StepStatus.COMPLETED:
                    task.recalculate_progress()
                    task.add_history("step_completed", f"{s.title}: {s.result_output[:160]}")
                    self._emit(task, "step_completed", f"Completed: {s.title}", step_id=s.step_id)
                elif s.status == StepStatus.FAILED:
                    err_low = (s.error or "").lower()
                    if (
                        s.idempotent
                        and s.attempts <= self.max_step_retries
                        and "blocked" not in err_low
                        and "budget exceeded" not in err_low
                        and "emergency stop" not in err_low
                    ):
                        s.status = StepStatus.PENDING
                        task.add_history("step_retry", f"Retrying {s.step_id}: {s.error}")
                        continue

                    if (
                        task.replans_used < self.max_replans
                        and "blocked" not in err_low
                        and "budget exceeded" not in err_low
                    ):
                        task.replans_used += 1
                        completed = [x for x in task.plan.steps if x.status == StepStatus.COMPLETED]
                        try:
                            revised = await self.planner.replan(
                                task.objective,
                                completed,
                                s,
                                s.error or "Unknown failure",
                            )
                            # Revalidate approvals whenever replanning alters the plan
                            task.pending_approval_id = None
                            task.pending_step_id = None
                            task.plan = ExecutionPlan(
                                objective=task.objective,
                                reasoning_summary=revised.reasoning_summary,
                                steps=completed + revised.steps,
                            )
                            task.add_history("replanned", f"Replanned after {s.step_id} failed.")
                            self._emit(task, "replanned", f"Adjusted plan after {s.title} failed.")
                            break
                        except (PlanValidationError, Exception) as rep_exc:
                            task.add_history("replan_failed", str(rep_exc))

                    # Mark downstream dependent steps as SKIPPED
                    failed_ids = {s.step_id}
                    for cand in task.plan.steps:
                        if cand.status == StepStatus.PENDING and any(d in failed_ids for d in cand.depends_on):
                            cand.status = StepStatus.SKIPPED
                            failed_ids.add(cand.step_id)

            await self.store.save(task)

        return await self._finalize_task(task)

    async def _finalize_task(self, task: AgentTask) -> AgentTask:
        assert task.plan is not None
        completed = [s for s in task.plan.steps if s.status == StepStatus.COMPLETED]
        failed = [s for s in task.plan.steps if s.status == StepStatus.FAILED]

        task.recalculate_progress()
        task.completed_at = utc_now_iso()

        if not failed and all(
            s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
            for s in task.plan.steps
        ):
            task.state = AgentTaskState.COMPLETED
        elif completed:
            task.state = AgentTaskState.PARTIALLY_COMPLETED
            if failed:
                task.error = failed[0].error
        else:
            task.state = AgentTaskState.FAILED
            task.error = failed[0].error if failed else "Task produced no completed steps."

        summary_lines = [
            f"- {s.title}: {s.result_output[:240]}" for s in completed
        ]
        if failed:
            summary_lines.extend(
                f"- {s.title} (failed): {s.error}" for s in failed
            )
        task.final_summary = "\n".join(summary_lines) if summary_lines else "No steps executed."
        task.add_history("finalized", f"State={task.state.value}, progress={task.progress}")
        await self.store.save(task)

        # Record verified outcome in persistent memory
        if self.memory is not None and self.memory.is_enabled:
            await self.memory.record_task(
                session_id=task.session_id,
                personality_id=task.personality_id,
                description=task.objective,
                tool_name="agent_orchestrator",
                status=task.state.value.lower(),
                verified_result=task.final_summary[:400],
            )
            if task.state == AgentTaskState.COMPLETED and len(completed) >= 2:
                workflow = " -> ".join(s.tool_name or s.title for s in completed)
                await self.memory.remember(
                    f"Completed workflow for '{task.objective}': {workflow}",
                    category=MemoryCategory.PROCEDURAL,
                    source_type="tool_verified",
                    source_ref=task.task_id,
                    personality_id=task.personality_id,
                    trusted=True,
                    importance=0.75,
                )

        self._emit(task, task.state.value.lower(), task.final_summary)
        return task
