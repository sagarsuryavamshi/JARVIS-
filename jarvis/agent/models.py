"""Data models, state definitions, and scoped execution context for Phase 6 & 11.1 task planning."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from jarvis.tools.security import RiskLevel, frame_untrusted_content

TaskCategory = Literal[
    "simple_conversation",
    "direct_action",
    "multi_step",
    "complex_reasoning",
]
TaskComplexity = Literal["simple", "moderate", "complex"]
AgentRoleId = Literal[
    "coordinator",
    "research",
    "coding",
    "analysis",
    "document",
    "system",
    "verification",
]
AgentStatus = Literal[
    "idle",
    "running",
    "completed",
    "failed",
    "cancelled",
    "timed_out",
    "disabled",
]
RoutingMode = Literal[
    "direct_response",
    "direct_tool",
    "single_agent",
    "multi_agent",
]
VisualActivity = Literal[
    "queued",
    "planning",
    "running",
    "researching",
    "analyzing",
    "generating",
    "waiting_for_approval",
    "recovering",
    "verifying",
    "completed",
    "partially_completed",
    "failed",
    "cancelling",
    "cancelled",
]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AutonomyMode(str, Enum):
    """Configurable autonomy levels for multi-step task execution."""

    ASSISTED = "assisted"
    INTELLIGENT = "intelligent"
    AUTONOMOUS = "autonomous"


class AgentTaskState(str, Enum):
    """Lifecycle states for persistent multi-step agent tasks."""

    PENDING = "PENDING"
    QUEUED = "QUEUED"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    RECOVERING = "RECOVERING"
    VERIFYING = "VERIFYING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    WAITING_FOR_CLARIFICATION = "WAITING_FOR_CLARIFICATION"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    CANCELLING = "CANCELLING"
    CANCELLED = "CANCELLED"


class VerificationStatus(str, Enum):
    """Authoritative completion verification outcome (Phase 11.7)."""

    VERIFIED = "verified"
    PARTIALLY_VERIFIED = "partially_verified"
    UNVERIFIED = "unverified"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


class VerificationReport(BaseModel):
    """Structured deterministic + evidence-backed verification result."""

    status: VerificationStatus = VerificationStatus.NOT_APPLICABLE
    summary: str = ""
    evidence: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    missing_requirements: List[str] = Field(default_factory=list)
    checks_run: List[str] = Field(default_factory=list)


class StepStatus(str, Enum):
    """Execution status of an individual plan step."""

    PENDING = "PENDING"
    READY = "READY"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    CANCELLED = "CANCELLED"


class PlanStep(BaseModel):
    """Single validated step in an autonomous execution plan."""

    step_id: str = Field(..., min_length=1, max_length=32)
    title: str = Field(..., min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    tool_name: Optional[str] = Field(default=None, max_length=100)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    depends_on: List[str] = Field(default_factory=list)
    expected_output: str = Field(default="", max_length=300)
    success_criteria: str = Field(default="", max_length=300)
    risk_level: RiskLevel = RiskLevel.SAFE
    idempotent: bool = True
    read_only: bool = True
    requires_llm: bool = False
    permission_required: bool = False
    assigned_agent: Optional[str] = Field(default=None, max_length=32)

    status: StepStatus = StepStatus.PENDING
    result_output: str = ""
    result_data: Dict[str, Any] = Field(default_factory=dict)
    verified: bool = False
    verification_status: VerificationStatus = VerificationStatus.NOT_APPLICABLE
    verification_notes: str = ""
    activity_label: Optional[str] = None
    attempts: int = 0
    error: Optional[str] = None
    last_failure_category: Optional[str] = None


class AgentDefinition(BaseModel):
    """Metadata, capabilities, I/O types, restrictions, and tool allowlist for a specialist agent."""

    agent_id: str = Field(..., min_length=1, max_length=32)
    name: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., max_length=300)
    responsibilities: List[str] = Field(default_factory=list)
    instructions: str = Field(default="", max_length=1200)
    capabilities: List[str] = Field(default_factory=list)
    input_types: List[str] = Field(default_factory=lambda: ["text"])
    output_types: List[str] = Field(default_factory=lambda: ["text"])
    resource_tier: Literal["lightweight", "llm", "system"] = "lightweight"
    restrictions: List[str] = Field(default_factory=list)
    allowed_tools: List[str] = Field(default_factory=list)
    read_only: bool = True
    enabled: bool = True
    default_timeout_seconds: float = 35.0


class AgentRequest(BaseModel):
    """Structured inter-agent dispatch payload constructed by the Coordinator/Orchestrator."""

    task_id: str
    step_id: str
    assigned_agent: str
    objective: str
    relevant_input: str = ""
    required_capabilities: List[str] = Field(default_factory=list)
    expected_output: str = ""
    constraints: List[str] = Field(default_factory=list)
    tool_name: Optional[str] = None
    arguments: Dict[str, Any] = Field(default_factory=dict)
    source_references: List[str] = Field(default_factory=list)
    applicable_permissions: List[str] = Field(default_factory=list)
    session_id: str = "default"
    personality_id: str = "jarvis"
    approval_id: Optional[str] = None
    requires_llm: bool = False
    read_only: bool = True
    expected_paths: List[str] = Field(default_factory=list)
    call_depth: int = 0


class DelegationMetrics(BaseModel):
    """Lightweight non-sensitive delegation & routing performance metrics."""

    routing_mode: RoutingMode = "multi_agent"
    routing_ms: float = 0.0
    execution_ms: float = 0.0
    agents_selected: List[str] = Field(default_factory=list)
    agent_count: int = 0
    model_calls: int = 0
    avoided_agents: int = 0
    fallbacks_used: int = 0
    recoveries_used: int = 0
    partial_completion: bool = False


class AgentResult(BaseModel):
    """Structured output returned by any specialized agent to the Coordinator."""

    agent_id: str
    status: AgentStatus = "completed"
    result: str = ""
    evidence: List[str] = Field(default_factory=list)
    source_references: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    duration_ms: float = 0.0
    data: Dict[str, Any] = Field(default_factory=dict)
    verified: bool = False


class ExecutionPlan(BaseModel):
    """Structured, dependency-validated multi-step execution plan."""

    task_id: Optional[str] = None
    original_request: str = ""
    objective: str
    complexity: TaskComplexity = "moderate"
    required_capabilities: List[str] = Field(default_factory=list)
    permission_requirements: List[str] = Field(default_factory=list)
    completion_criteria: str = ""
    steps: List[PlanStep] = Field(default_factory=list)
    reasoning_summary: str = ""
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    status: str = "ready"


class ExecutionContext:
    """Bounded, conversation-isolated temporary execution scratchpad for one planned task."""

    def __init__(
        self,
        *,
        task_id: str,
        session_id: str,
        max_chars: int = 12000,
        per_entry_chars: int = 2400,
    ) -> None:
        self.task_id = task_id
        self.session_id = session_id
        self.max_chars = max(1000, int(max_chars))
        self.per_entry_chars = max(400, int(per_entry_chars))
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._order: List[str] = []

    @property
    def total_chars(self) -> int:
        return sum(len(str(e.get("output", ""))) for e in self._entries.values())

    def record(
        self,
        step_id: str,
        *,
        title: str,
        output: str,
        data: Optional[Dict[str, Any]] = None,
        untrusted: bool = False,
        source_ref: Optional[str] = None,
    ) -> None:
        compact = (output or "").strip()
        if len(compact) > self.per_entry_chars:
            compact = compact[: self.per_entry_chars - 16].rstrip() + "\n...[compacted]"
        if step_id in self._entries:
            self._order = [x for x in self._order if x != step_id]
        self._entries[step_id] = {
            "title": title,
            "output": compact,
            "data": dict(data or {}),
            "untrusted": bool(untrusted),
            "source_ref": source_ref or "",
        }
        self._order.append(step_id)
        while self.total_chars > self.max_chars and len(self._order) > 1:
            oldest = self._order.pop(0)
            self._entries.pop(oldest, None)

    def get_output(self, step_id: str, *, frame_untrusted: bool = False) -> Optional[str]:
        item = self._entries.get(step_id)
        if item is None:
            return None
        out = str(item.get("output") or "")
        if frame_untrusted and item.get("untrusted") and out:
            src = item.get("source_ref") or item.get("title") or step_id
            return frame_untrusted_content(out, source=str(src))
        return out

    def render_for_step(self, dep_ids: Sequence[str]) -> str:
        chunks: List[str] = []
        for dep in dep_ids:
            item = self._entries.get(dep)
            if not item:
                continue
            body = str(item.get("output") or "")
            if item.get("untrusted") and body:
                body = frame_untrusted_content(body, source=str(item.get("source_ref") or item.get("title") or dep))
            chunks.append(f"[{dep}: {item.get('title')}]\n{body}")
        return "\n\n".join(chunks)

    def clear(self) -> None:
        self._entries.clear()
        self._order.clear()


class AgentTask(BaseModel):
    """Persistent, context-isolated autonomous task record."""

    task_id: str
    session_id: str
    personality_id: str
    objective: str
    title: str = ""
    category: TaskCategory = "multi_step"
    complexity: TaskComplexity = "moderate"
    autonomy_mode: AutonomyMode = AutonomyMode.INTELLIGENT
    state: AgentTaskState = AgentTaskState.PENDING
    activity: str = "planning"
    current_step_id: Optional[str] = None
    current_step_title: Optional[str] = None
    plan: Optional[ExecutionPlan] = None
    progress: float = 0.0
    tool_calls_used: int = 0
    replans_used: int = 0
    recovery_attempts: int = 0
    failure_records: List[Dict[str, Any]] = Field(default_factory=list)
    planning_ms: Optional[float] = None
    routing_mode: RoutingMode = "multi_agent"
    delegation_metrics: Optional[DelegationMetrics] = None
    clarification_question: Optional[str] = None
    pending_approval_id: Optional[str] = None
    pending_step_id: Optional[str] = None
    plan_approved: bool = False
    verification_status: VerificationStatus = VerificationStatus.NOT_APPLICABLE
    verification_summary: str = ""
    verification_evidence: List[str] = Field(default_factory=list)
    result_references: List[Dict[str, Any]] = Field(default_factory=list)
    cancellable: bool = True
    event_seq: int = 0
    history: List[Dict[str, Any]] = Field(default_factory=list)
    final_summary: str = ""
    error: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    completed_at: Optional[str] = None

    def add_history(self, event: str, detail: str = "") -> None:
        self.updated_at = utc_now_iso()
        self.history.append(
            {
                "timestamp": self.updated_at,
                "state": self.state.value,
                "event": event,
                "detail": detail[:400],
            }
        )

    def recalculate_progress(self) -> float:
        if not self.plan or not self.plan.steps:
            self.progress = 1.0 if self.state == AgentTaskState.COMPLETED else 0.0
            return self.progress
        done = sum(
            1
            for s in self.plan.steps
            if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        self.progress = round(done / len(self.plan.steps), 3)
        return self.progress

    def to_progress_snapshot(
        self,
        *,
        pending_approval: Optional[Dict[str, Any]] = None,
        sanitized_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Serialize a sanitized, user-facing progress snapshot (never exposes raw prompts or reasoning)."""
        steps_list = list(self.plan.steps) if self.plan and self.plan.steps else []
        completed_steps = sum(
            1
            for s in steps_list
            if s.status in (StepStatus.COMPLETED, StepStatus.SKIPPED)
        )
        total_steps = len(steps_list)
        terminal = self.state in (
            AgentTaskState.COMPLETED,
            AgentTaskState.PARTIALLY_COMPLETED,
            AgentTaskState.FAILED,
            AgentTaskState.CANCELLED,
            AgentTaskState.WAITING_FOR_CLARIFICATION,
        )
        is_cancellable = bool(
            self.cancellable
            and not terminal
            and self.state != AgentTaskState.CANCELLING
        )
        clean_title = (self.title or self.objective or "Working on task").strip()
        if len(clean_title) > 96:
            clean_title = clean_title[:93].rstrip() + "..."
        clean_desc = (self.objective or clean_title).strip()
        if len(clean_desc) > 220:
            clean_desc = clean_desc[:217].rstrip() + "..."

        simple_single_step = (
            total_steps == 1
            and self.complexity == "simple"
            and self.state
            not in (
                AgentTaskState.WAITING_FOR_APPROVAL,
                AgentTaskState.RECOVERING,
                AgentTaskState.VERIFYING,
                AgentTaskState.CANCELLING,
            )
        )

        return {
            "task_id": self.task_id,
            "conversation_id": self.session_id,
            "title": clean_title,
            "description": clean_desc,
            "category": self.category,
            "complexity": self.complexity,
            "state": self.state.value.lower(),
            "activity": (self.activity or self.state.value).lower(),
            "current_step_id": self.current_step_id,
            "current_step": self.current_step_title,
            "completed_steps": completed_steps,
            "total_steps": total_steps,
            "known_total": total_steps > 0,
            "progress": self.progress if total_steps > 0 else None,
            "started_at": self.created_at,
            "updated_at": self.updated_at,
            "completed_at": self.completed_at,
            "cancellable": is_cancellable,
            "cancelling": self.state == AgentTaskState.CANCELLING,
            "verification_status": self.verification_status.value,
            "verification_summary": self.verification_summary[:240] if self.verification_summary else "",
            "error": sanitized_error if sanitized_error is not None else self.error,
            "result_references": list(self.result_references[:12]),
            "event_seq": self.event_seq,
            "eligible": False
            if simple_single_step
            else bool(
                total_steps >= 2
                or self.category in ("multi_step", "complex_reasoning")
                or self.state
                in (
                    AgentTaskState.WAITING_FOR_APPROVAL,
                    AgentTaskState.RECOVERING,
                    AgentTaskState.VERIFYING,
                    AgentTaskState.CANCELLING,
                )
            ),
            "steps": [
                {
                    "step_id": s.step_id,
                    "title": s.title[:120],
                    "status": s.status.value.lower(),
                    "verification_status": s.verification_status.value,
                    "activity": (s.activity_label or s.status.value).lower(),
                    "error": (s.error[:200] if s.error else None),
                }
                for s in steps_list
            ],
            "pending_approval": pending_approval,
        }
