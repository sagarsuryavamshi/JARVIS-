"""Data models and state definitions for Phase 6 autonomous multi-step execution."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from jarvis.tools.security import RiskLevel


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
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    WAITING_FOR_APPROVAL = "WAITING_FOR_APPROVAL"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PARTIALLY_COMPLETED = "PARTIALLY_COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class StepStatus(str, Enum):
    """Execution status of an individual plan step."""

    PENDING = "PENDING"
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

    status: StepStatus = StepStatus.PENDING
    result_output: str = ""
    result_data: Dict[str, Any] = Field(default_factory=dict)
    verified: bool = False
    attempts: int = 0
    error: Optional[str] = None


class ExecutionPlan(BaseModel):
    """Structured, dependency-validated multi-step execution plan."""

    objective: str
    steps: List[PlanStep] = Field(default_factory=list)
    reasoning_summary: str = ""


class AgentTask(BaseModel):
    """Persistent, context-isolated autonomous task record."""

    task_id: str
    session_id: str
    personality_id: str
    objective: str
    autonomy_mode: AutonomyMode = AutonomyMode.INTELLIGENT
    state: AgentTaskState = AgentTaskState.PENDING
    plan: Optional[ExecutionPlan] = None
    progress: float = 0.0
    tool_calls_used: int = 0
    replans_used: int = 0
    pending_approval_id: Optional[str] = None
    pending_step_id: Optional[str] = None
    plan_approved: bool = False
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
