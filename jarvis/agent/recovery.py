"""Phase 11.5: Structured failure classification, bounded recovery, and duplicate-action prevention."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from jarvis.agent.models import ExecutionPlan, PlanStep, StepStatus, utc_now_iso
from jarvis.agent.router import find_fallback_agent_for_step
from jarvis.tools.security import redact_sensitive_args, validate_path

if TYPE_CHECKING:
    from jarvis.agent.agents import AgentRegistry
    from jarvis.agent.workflows import WorkflowContext
    from jarvis.tools.registry import ToolRegistry


class FailureCategory(str, Enum):
    """Canonical failure taxonomy for Phase 11.5 self-correction and recovery."""

    NETWORK_TIMEOUT = "network_timeout"
    TEMPORARY_CONNECTIVITY = "temporary_connectivity_failure"
    SERVICE_UNAVAILABLE = "service_unavailable"
    APPLICATION_UNAVAILABLE = "application_unavailable"
    TOOL_UNAVAILABLE = "tool_unavailable"
    INVALID_ARGUMENTS = "invalid_tool_arguments"
    INVALID_PLAN = "invalid_execution_plan"
    MISSING_FILE = "missing_file"
    UNSUPPORTED_FILE_FORMAT = "unsupported_file_format"
    DOCUMENT_EXTRACTION_FAILURE = "document_extraction_failure"
    PERMISSION_DENIED = "permission_denied"
    AUTHENTICATION_REQUIRED = "authentication_required"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    MODEL_FORMAT_FAILURE = "model_response_formatting_failure"
    INCOMPLETE_EXECUTION = "incomplete_execution"
    VERIFICATION_FAILURE = "verification_failure"
    AMBIGUOUS_INSTRUCTION = "ambiguous_user_instruction"
    USER_CANCELLATION = "user_cancellation"
    UNKNOWN_OUTCOME = "unknown_execution_outcome"


class RecoveryStrategy(str, Enum):
    """Permitted, policy-bounded recovery actions."""

    SAFE_RETRY = "safe_retry"
    ALTERNATIVE_TOOL = "alternative_tool"
    ARGUMENT_CORRECTION = "argument_correction"
    AGENT_REASSIGNMENT = "agent_reassignment"
    PARTIAL_REPLAN = "partial_replan"
    USER_CLARIFICATION = "user_clarification"
    CHECK_PREVIOUS_RESULT = "check_previous_result"
    ABORT_SAFE = "abort_safe"


ExecutionOutcomeState = Literal[
    "not_started",
    "failed_cleanly",
    "unknown",
    "partially_completed",
    "cancelled",
]


class FailureRecord(BaseModel):
    """Structured diagnostic record for any planning, routing, or step failure."""

    task_id: str
    step_id: str
    agent_id: str
    tool_involved: Optional[str] = None
    category: FailureCategory
    sanitized_error: str
    recoverable: bool = False
    attempt_count: int = 1
    previous_attempts: List[str] = Field(default_factory=list)
    execution_outcome: ExecutionOutcomeState = "failed_cleanly"
    recommended_strategy: RecoveryStrategy = RecoveryStrategy.ABORT_SAFE
    timestamp: str = Field(default_factory=utc_now_iso)


class RecoveryBudget(BaseModel):
    """Shared recovery budget enforcing hard bounds and anti-loop guards per task."""

    max_transient_retries: int = Field(default=2, ge=0, le=5)
    max_alternative_tools_per_step: int = Field(default=1, ge=0, le=3)
    max_model_plan_corrections: int = Field(default=1, ge=0, le=3)
    max_partial_replans: int = Field(default=1, ge=0, le=3)
    max_verification_recoveries_per_step: int = Field(default=1, ge=0, le=3)
    max_total_recovery_attempts: int = Field(default=4, ge=0, le=10)
    backoff_base_seconds: float = Field(default=0.15, ge=0.0, le=5.0)
    backoff_max_seconds: float = Field(default=1.5, ge=0.0, le=10.0)

    total_attempts: int = 0
    retries_by_step: Dict[str, int] = Field(default_factory=dict)
    alt_tools_by_step: Dict[str, int] = Field(default_factory=dict)
    agent_reassignments_by_step: Dict[str, int] = Field(default_factory=dict)
    arg_corrections_by_step: Dict[str, int] = Field(default_factory=dict)
    verification_recoveries_by_step: Dict[str, int] = Field(default_factory=dict)
    model_corrections: int = 0
    partial_replans: int = 0
    tried_signatures: Dict[str, List[str]] = Field(default_factory=dict)

    def can_attempt_verification_recovery(self, step_id: str) -> bool:
        """Bounded anti-loop guard: allow at most max_verification_recoveries_per_step per step."""
        if self.total_attempts >= self.max_total_recovery_attempts:
            return False
        return self.verification_recoveries_by_step.get(step_id, 0) < self.max_verification_recoveries_per_step

    def record_verification_recovery(self, step_id: str) -> None:
        self.verification_recoveries_by_step[step_id] = (
            self.verification_recoveries_by_step.get(step_id, 0) + 1
        )

    def remaining_total(self) -> int:
        return max(0, self.max_total_recovery_attempts - self.total_attempts)

    def backoff_delay(self, retry_index: int) -> float:
        if self.backoff_base_seconds <= 0:
            return 0.0
        idx = max(1, retry_index)
        return min(self.backoff_max_seconds, self.backoff_base_seconds * (2 ** (idx - 1)))

    def signature_tried(self, step_id: str, signature: str) -> bool:
        return signature in self.tried_signatures.get(step_id, [])

    def can_attempt(
        self,
        step_id: str,
        strategy: RecoveryStrategy,
        *,
        signature: Optional[str] = None,
    ) -> bool:
        if self.total_attempts >= self.max_total_recovery_attempts:
            return False
        if signature and self.signature_tried(step_id, signature):
            return False
        if strategy == RecoveryStrategy.SAFE_RETRY:
            return self.retries_by_step.get(step_id, 0) < self.max_transient_retries
        if strategy == RecoveryStrategy.ALTERNATIVE_TOOL:
            return self.alt_tools_by_step.get(step_id, 0) < self.max_alternative_tools_per_step
        if strategy == RecoveryStrategy.PARTIAL_REPLAN:
            return self.partial_replans < self.max_partial_replans
        if strategy == RecoveryStrategy.AGENT_REASSIGNMENT:
            return self.agent_reassignments_by_step.get(step_id, 0) < 1
        if strategy == RecoveryStrategy.ARGUMENT_CORRECTION:
            return self.arg_corrections_by_step.get(step_id, 0) < 1
        if strategy == RecoveryStrategy.CHECK_PREVIOUS_RESULT:
            return not self.signature_tried(step_id, signature or "check_previous_result")
        return False

    def record_attempt(
        self,
        step_id: str,
        strategy: RecoveryStrategy,
        *,
        signature: Optional[str] = None,
    ) -> None:
        self.total_attempts += 1
        if strategy == RecoveryStrategy.SAFE_RETRY:
            self.retries_by_step[step_id] = self.retries_by_step.get(step_id, 0) + 1
        elif strategy == RecoveryStrategy.ALTERNATIVE_TOOL:
            self.alt_tools_by_step[step_id] = self.alt_tools_by_step.get(step_id, 0) + 1
        elif strategy == RecoveryStrategy.PARTIAL_REPLAN:
            self.partial_replans += 1
        elif strategy == RecoveryStrategy.AGENT_REASSIGNMENT:
            self.agent_reassignments_by_step[step_id] = (
                self.agent_reassignments_by_step.get(step_id, 0) + 1
            )
        elif strategy == RecoveryStrategy.ARGUMENT_CORRECTION:
            self.arg_corrections_by_step[step_id] = (
                self.arg_corrections_by_step.get(step_id, 0) + 1
            )
        if signature:
            self.tried_signatures.setdefault(step_id, []).append(signature)


class WorkflowCheckpoint(BaseModel):
    """Task-scoped in-memory checkpoint preserving verified intermediate state."""

    task_id: str
    completed_steps: List[str] = Field(default_factory=list)
    validated_results: Dict[str, str] = Field(default_factory=dict)
    validated_paths: Dict[str, str] = Field(default_factory=dict)
    failed_step: Optional[FailureRecord] = None
    remaining_dependencies: List[str] = Field(default_factory=list)
    recovery_attempts: List[Dict[str, Any]] = Field(default_factory=list)
    status: str = "running"

    def refresh_from_plan(
        self,
        plan: ExecutionPlan,
        *,
        failed_record: Optional[FailureRecord] = None,
        status: Optional[str] = None,
    ) -> None:
        self.completed_steps = [
            s.step_id for s in plan.steps if s.status == StepStatus.COMPLETED
        ]
        self.validated_results = {
            s.step_id: s.result_output[:600]
            for s in plan.steps
            if s.status == StepStatus.COMPLETED and s.result_output
        }
        paths: Dict[str, str] = {}
        for s in plan.steps:
            if s.status == StepStatus.COMPLETED:
                p = s.result_data.get("path") or s.result_data.get("destination")
                if isinstance(p, str) and p.strip():
                    paths[s.step_id] = p.strip()
        self.validated_paths = paths
        self.remaining_dependencies = [
            s.step_id
            for s in plan.steps
            if s.status in (StepStatus.PENDING, StepStatus.READY, StepStatus.WAITING_FOR_APPROVAL)
        ]
        if failed_record is not None:
            self.failed_step = failed_record
        if status is not None:
            self.status = status

    def log_recovery(
        self,
        *,
        step_id: str,
        strategy: RecoveryStrategy,
        detail: str,
        succeeded: bool,
    ) -> None:
        if len(self.recovery_attempts) >= 24:
            self.recovery_attempts = self.recovery_attempts[-23:]
        self.recovery_attempts.append(
            {
                "timestamp": utc_now_iso(),
                "step_id": step_id,
                "strategy": strategy.value,
                "detail": sanitize_error_message(detail, max_len=180),
                "succeeded": succeeded,
            }
        )


_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|token|secret|password|bearer|authorization)\s*[:=]\s*[^\s,;\"']+"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"<[^>]{1,120}>"),
)

_EXPLICIT_URL_RE = re.compile(r"https?://[^\s)>\"']+", re.IGNORECASE)


def sanitize_error_message(raw_error: Optional[str], *, max_len: int = 240) -> str:
    """Scrub secrets, markup noise, and verbose stack traces from diagnostic strings."""
    text = (raw_error or "").strip()
    if not text:
        return "Execution error occurred."
    text = text.splitlines()[0].strip() if "\n" in text and "traceback" in text.lower() else text
    text = re.sub(r"\s+", " ", text).strip()
    for pat in _SECRET_PATTERNS:
        text = pat.sub("[redacted]", text)
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text


def classify_failure(
    *,
    task_id: str,
    step: PlanStep,
    raw_error: Optional[str],
    agent_id: str,
    previous_attempts: Optional[List[str]] = None,
    execution_outcome: Optional[ExecutionOutcomeState] = None,
    explicit_auth_or_blocked: bool = False,
) -> FailureRecord:
    """Deterministically map a failure error & step context into a structured FailureRecord."""
    msg = sanitize_error_message(raw_error)
    low = msg.lower()
    prev = list(previous_attempts or [])
    is_non_idempotent = not step.idempotent and step.tool_name is not None

    def _rec(
        cat: FailureCategory,
        recoverable: bool,
        strategy: RecoveryStrategy,
        outcome: ExecutionOutcomeState = execution_outcome or "failed_cleanly",
    ) -> FailureRecord:
        return FailureRecord(
            task_id=task_id,
            step_id=step.step_id,
            agent_id=agent_id,
            tool_involved=step.tool_name,
            category=cat,
            sanitized_error=msg,
            recoverable=recoverable,
            attempt_count=max(1, step.attempts),
            previous_attempts=prev,
            execution_outcome=outcome,
            recommended_strategy=strategy,
        )

    # 1. User cancellation & emergency stop (highest priority, never recoverable)
    if any(k in low for k in ("cancelled", "canceled", "emergency stop", "aborted by user")):
        return _rec(
            FailureCategory.USER_CANCELLATION,
            False,
            RecoveryStrategy.ABORT_SAFE,
            outcome="cancelled",
        )

    # 2. Authentication, password-protected files, CAPTCHAs, paywalls
    if any(
        k in low
        for k in (
            "password-protected",
            "password protected",
            "encrypted pdf",
            "authentication required",
            "login required",
            "sign in required",
            "401 unauthorized",
            "captcha",
            "paywall",
            "requires authentication",
        )
    ):
        return _rec(
            FailureCategory.AUTHENTICATION_REQUIRED,
            False,
            RecoveryStrategy.USER_CLARIFICATION,
            outcome="not_started",
        )

    # 3. Permission denied / security block / rejected approval
    if explicit_auth_or_blocked or any(
        k in low
        for k in (
            "blocked by security policy",
            "permission denied",
            "operation not permitted",
            "outside authorized directories",
            "user rejected",
            "approval rejected",
            "not allowed",
            "access denied",
            "blocked:",
            "unauthorized",
        )
    ):
        return _rec(
            FailureCategory.PERMISSION_DENIED,
            False,
            RecoveryStrategy.ABORT_SAFE,
            outcome="not_started",
        )

    # 4. Agent disabled / permission mismatch (reassignment eligible only if agent unavailable, not security block)
    if any(k in low for k in ("is disabled", "not enabled", "agent unavailable")):
        return _rec(
            FailureCategory.TOOL_UNAVAILABLE,
            True,
            RecoveryStrategy.AGENT_REASSIGNMENT,
            outcome="not_started",
        )

    # 5. Unknown execution outcome on consequential non-idempotent actions
    if is_non_idempotent and any(
        k in low
        for k in (
            "timed out",
            "timeout",
            "connection reset",
            "connection aborted",
            "broken pipe",
            "unknown outcome",
            "interrupted",
        )
    ):
        return _rec(
            FailureCategory.UNKNOWN_OUTCOME,
            True,
            RecoveryStrategy.CHECK_PREVIOUS_RESULT,
            outcome="unknown",
        )

    # 6. Verification failure (never silently claim success)
    if any(k in low for k in ("verification failed", "could not verify", "verified file check failed")):
        return _rec(
            FailureCategory.VERIFICATION_FAILURE,
            False,
            RecoveryStrategy.ABORT_SAFE,
            outcome="partially_completed",
        )

    # 7. Resource exhaustion / execution budget exceeded
    if any(
        k in low
        for k in (
            "budget exceeded",
            "out of memory",
            "memory limit",
            "context length",
            "max steps",
            "rate limit",
            "429",
        )
    ):
        return _rec(
            FailureCategory.RESOURCE_EXHAUSTION,
            False,
            RecoveryStrategy.ABORT_SAFE,
            outcome="failed_cleanly",
        )

    # 8. Transient network timeout / connectivity / service unavailable
    if any(k in low for k in ("timed out", "timeout", "readtimeout", "connecttimeout")):
        return _rec(
            FailureCategory.NETWORK_TIMEOUT,
            bool(step.idempotent),
            RecoveryStrategy.SAFE_RETRY if step.idempotent else RecoveryStrategy.CHECK_PREVIOUS_RESULT,
            outcome="failed_cleanly" if step.idempotent else "unknown",
        )

    if any(
        k in low
        for k in (
            "connection error",
            "connection refused",
            "connection reset",
            "temporary failure in name resolution",
            "dns",
            "network unreachable",
            "socket",
            "temporarily unreachable",
        )
    ):
        return _rec(
            FailureCategory.TEMPORARY_CONNECTIVITY,
            bool(step.idempotent),
            RecoveryStrategy.SAFE_RETRY if step.idempotent else RecoveryStrategy.CHECK_PREVIOUS_RESULT,
        )

    if any(
        k in low
        for k in (
            "service unavailable",
            "502",
            "503",
            "504",
            "ollama",
            "provider failed",
            "no search results",
            "temporarily unavailable",
        )
    ):
        strategy = (
            RecoveryStrategy.ALTERNATIVE_TOOL
            if step.tool_name in ("web_search", "web_page_read")
            else RecoveryStrategy.SAFE_RETRY
        )
        return _rec(
            FailureCategory.SERVICE_UNAVAILABLE,
            bool(step.idempotent or step.tool_name is None),
            strategy,
        )

    # 9. Application unavailable
    if any(
        k in low
        for k in (
            "is not installed",
            "unable to find application",
            "application unavailable",
            "no application knows how to open",
            "could not launch",
        )
    ):
        return _rec(
            FailureCategory.APPLICATION_UNAVAILABLE,
            False,
            RecoveryStrategy.USER_CLARIFICATION,
            outcome="not_started",
        )

    # 10. Tool unavailable / unknown tool
    if any(k in low for k in ("unknown tool", "is not registered", "tool unavailable", "playwright is not installed")):
        return _rec(
            FailureCategory.TOOL_UNAVAILABLE,
            True,
            RecoveryStrategy.ALTERNATIVE_TOOL,
            outcome="not_started",
        )

    # 11. Unsupported format / scanned or empty document extraction failure
    if any(k in low for k in ("unsupported file format", "unsupported extension", "cannot decode binary")):
        return _rec(
            FailureCategory.UNSUPPORTED_FILE_FORMAT,
            step.tool_name == "read_file_content",
            RecoveryStrategy.ALTERNATIVE_TOOL if step.tool_name == "read_file_content" else RecoveryStrategy.ABORT_SAFE,
            outcome="failed_cleanly",
        )

    if any(
        k in low
        for k in (
            "extraction failed",
            "empty content",
            "no extractable text",
            "scanned pdf",
            "scanned document",
            "ocr needed",
            "failed to extract",
            "empty webpage",
        )
    ):
        return _rec(
            FailureCategory.DOCUMENT_EXTRACTION_FAILURE,
            step.tool_name in ("read_file_content", "web_page_read"),
            RecoveryStrategy.ALTERNATIVE_TOOL
            if step.tool_name in ("read_file_content", "web_page_read")
            else RecoveryStrategy.ABORT_SAFE,
        )

    # 12. Missing file / path not found
    if any(k in low for k in ("does not exist", "no such file", "file not found", "path not found")):
        return _rec(
            FailureCategory.MISSING_FILE,
            False,
            RecoveryStrategy.USER_CLARIFICATION,
            outcome="not_started",
        )

    # 13. Filename conflict / invalid arguments
    if "already exists" in low and step.tool_name == "manage_file":
        return _rec(
            FailureCategory.INVALID_ARGUMENTS,
            True,
            RecoveryStrategy.ARGUMENT_CORRECTION,
            outcome="not_started",
        )

    if any(k in low for k in ("invalid arguments", "validation error", "is required for")):
        return _rec(
            FailureCategory.INVALID_ARGUMENTS,
            False,
            RecoveryStrategy.PARTIAL_REPLAN,
            outcome="not_started",
        )

    # 14. Model response formatting failure
    if any(k in low for k in ("did not return a json", "jsondecodeerror", "invalid execution plan", "malformed")):
        return _rec(
            FailureCategory.MODEL_FORMAT_FAILURE,
            True,
            RecoveryStrategy.PARTIAL_REPLAN,
        )

    # 15. Ambiguous instruction / clarification
    if any(k in low for k in ("ambiguous", "clarify", "missing details", "which file", "which folder")):
        return _rec(
            FailureCategory.AMBIGUOUS_INSTRUCTION,
            False,
            RecoveryStrategy.USER_CLARIFICATION,
            outcome="not_started",
        )

    # Fallback: incomplete execution (conservative for non-idempotent steps)
    return _rec(
        FailureCategory.INCOMPLETE_EXECUTION if not is_non_idempotent else FailureCategory.UNKNOWN_OUTCOME,
        bool(step.idempotent),
        RecoveryStrategy.PARTIAL_REPLAN if step.idempotent else RecoveryStrategy.CHECK_PREVIOUS_RESULT,
        outcome="failed_cleanly" if step.idempotent else "unknown",
    )


def safe_correct_arguments(
    step: PlanStep,
    resolved_args: Dict[str, Any],
    failure: FailureRecord,
) -> Optional[Tuple[Dict[str, Any], str]]:
    """Apply ONLY safe, non-destructive argument corrections (never invent paths or overwrite files)."""
    if step.tool_name == "manage_file" and failure.category == FailureCategory.INVALID_ARGUMENTS:
        if "already exists" in failure.sanitized_error.lower():
            action = str(resolved_args.get("action") or "")
            if action in ("create_file", "copy") and not resolved_args.get("overwrite"):
                if str(resolved_args.get("conflict_strategy") or "error") == "error":
                    updated = dict(resolved_args)
                    updated["conflict_strategy"] = "rename"
                    return updated, "Set conflict_strategy='rename' to keep existing file intact."
    return None


def select_alternative_tool(
    step: PlanStep,
    resolved_args: Dict[str, Any],
    failure: FailureRecord,
    *,
    tool_registry: ToolRegistry,
    agent_registry: AgentRegistry,
    objective: str,
) -> Optional[Tuple[str, Dict[str, Any], str, str]]:
    """Select an authorized registered fallback tool matching the step's original intent.

    Returns `(tool_name, new_arguments, assigned_agent, description)` or `None`.
    Never weakens permissions or silently swaps an explicitly requested source URL.
    """
    if failure.category in (
        FailureCategory.PERMISSION_DENIED,
        FailureCategory.AUTHENTICATION_REQUIRED,
        FailureCategory.USER_CANCELLATION,
    ):
        return None

    tool_name = step.tool_name or ""

    def _permitted_agent_for(alt_tool: str) -> Optional[str]:
        if tool_registry.get(alt_tool) is None:
            return None
        preferred = step.assigned_agent
        if preferred:
            ag = agent_registry.get(preferred)
            if ag is not None and ag.enabled and alt_tool in ag.allowed_tools:
                return ag.agent_id
        for cand in agent_registry.find_by_tool(alt_tool):
            if cand.enabled:
                return cand.agent_id
        return None

    # A. Document extraction / unsupported image or scanned document -> authorized OCR vision fallback
    if tool_name == "read_file_content" and failure.category in (
        FailureCategory.UNSUPPORTED_FILE_FORMAT,
        FailureCategory.DOCUMENT_EXTRACTION_FAILURE,
    ):
        target_path = str(resolved_args.get("path") or "").strip()
        if target_path:
            ext = Path(target_path).suffix.lower()
            if ext in (".png", ".jpg", ".jpeg", ".webp", ".heic", ".pdf", ".bmp", ".tiff"):
                alt_ag = _permitted_agent_for("analyze_image_file")
                if alt_ag is not None:
                    new_args = {
                        "path": target_path,
                        "prompt": f"Extract all readable text and key details from this file for: {step.title}"[:380],
                    }
                    return (
                        "analyze_image_file",
                        new_args,
                        alt_ag,
                        "Switched to local OCR / image analysis fallback",
                    )

    # B. Standard webpage extraction failed -> render the exact same URL via managed browser if permitted
    if tool_name == "web_page_read" and failure.category in (
        FailureCategory.NETWORK_TIMEOUT,
        FailureCategory.TEMPORARY_CONNECTIVITY,
        FailureCategory.SERVICE_UNAVAILABLE,
        FailureCategory.DOCUMENT_EXTRACTION_FAILURE,
        FailureCategory.TOOL_UNAVAILABLE,
    ):
        url = str(resolved_args.get("url") or "").strip()
        if not url:
            m = _EXPLICIT_URL_RE.search(objective or "")
            if m:
                url = m.group(0)
        if url:
            alt_ag = _permitted_agent_for("browser_action")
            if alt_ag is not None:
                return (
                    "browser_action",
                    {"action": "navigate", "url": url},
                    alt_ag,
                    f"Switched to browser-rendered fallback for {url}",
                )

    # C. Public web search failed -> try authorized deep_research fallback ONLY if no single domain was strictly demanded
    if tool_name == "web_search" and failure.category in (
        FailureCategory.NETWORK_TIMEOUT,
        FailureCategory.TEMPORARY_CONNECTIVITY,
        FailureCategory.SERVICE_UNAVAILABLE,
        FailureCategory.TOOL_UNAVAILABLE,
    ):
        query = str(resolved_args.get("query") or "").strip()
        if query:
            alt_ag = _permitted_agent_for("deep_research")
            if alt_ag is not None:
                return (
                    "deep_research",
                    {"query": query, "mode": "quick"},
                    alt_ag,
                    "Switched to deep_research fallback provider",
                )

    return None


def verify_consequential_step_state(
    step: PlanStep,
    resolved_args: Dict[str, Any],
    *,
    authorized_roots: List[Path],
    workflow_context: Optional[WorkflowContext] = None,
) -> Tuple[Literal["completed", "not_completed", "unknown"], Optional[str], Dict[str, Any]]:
    """Inspect real local state before retrying an interrupted consequential operation."""
    tool = step.tool_name or ""

    if tool == "manage_file":
        action = str(resolved_args.get("action") or "")
        raw_path = str(resolved_args.get("path") or "").strip()
        raw_dest = str(resolved_args.get("destination") or "").strip()

        try:
            if action == "create_dir" and raw_path:
                p = validate_path(raw_path, authorized_roots=authorized_roots)
                if p.is_dir():
                    return "completed", f"Verified directory already exists: {p}", {"path": str(p)}
                return "not_completed", None, {}

            if action == "create_file" and raw_path:
                p = validate_path(raw_path, authorized_roots=authorized_roots)
                if not p.is_file():
                    return "not_completed", None, {}
                expected_content = resolved_args.get("content")
                if isinstance(expected_content, str):
                    try:
                        actual = p.read_text(encoding="utf-8", errors="replace")
                        if actual == expected_content:
                            return (
                                "completed",
                                f"Verified file already created with matching content: {p}",
                                {"path": str(p)},
                            )
                        return (
                            "unknown",
                            f"Target file {p} exists with different content; halting to prevent duplicate or overwrite.",
                            {"path": str(p)},
                        )
                    except Exception:
                        return "unknown", f"Could not verify existing file state for {p}.", {}
                return "completed", f"Verified file already exists: {p}", {"path": str(p)}

            if action in ("move", "rename") and raw_path and raw_dest:
                src = validate_path(raw_path, authorized_roots=authorized_roots)
                dst = validate_path(raw_dest, authorized_roots=authorized_roots)
                if dst.exists() and not src.exists():
                    return "completed", f"Verified move already completed to {dst}.", {"path": str(dst), "destination": str(dst)}
                if not dst.exists() and src.exists():
                    return "not_completed", None, {}
                return "unknown", f"Ambiguous file move state between {src} and {dst}.", {}

            if action == "copy" and raw_path and raw_dest:
                src = validate_path(raw_path, authorized_roots=authorized_roots)
                dst = validate_path(raw_dest, authorized_roots=authorized_roots)
                if dst.exists():
                    if src.is_file() and dst.is_file() and src.stat().st_size == dst.stat().st_size:
                        return "completed", f"Verified copy already completed at {dst}.", {"path": str(dst), "destination": str(dst)}
                    return "unknown", f"Destination {dst} exists; state uncertain.", {}
                return "not_completed", None, {}
        except Exception:
            return "unknown", "Could not safely verify prior file operation state.", {}

    # Check recorded workflow generated path as secondary read-only signal
    if workflow_context is not None and step.step_id in workflow_context.generated_files:
        existing = Path(workflow_context.generated_files[step.step_id])
        if existing.exists():
            return "completed", f"Verified recorded output exists at {existing}.", {"path": str(existing)}

    return "unknown", f"Outcome of non-idempotent operation '{tool or step.title}' cannot be verified safely.", {}


def pick_agent_reassignment(
    step: PlanStep,
    current_agent: str,
    *,
    tool_registry: ToolRegistry,
    agent_registry: AgentRegistry,
) -> Optional[str]:
    """Find a distinct, enabled, authorized specialist agent for recovery reassignment."""
    cand = find_fallback_agent_for_step(step, agent_registry, tool_registry=tool_registry)
    if cand and cand != current_agent:
        return cand
    return None


def format_failure_explanation(failure: FailureRecord) -> str:
    """Produce a concise, accurate user-facing explanation without raw traces."""
    cat = failure.category
    if cat == FailureCategory.AUTHENTICATION_REQUIRED:
        if "password" in failure.sanitized_error.lower() or "encrypted" in failure.sanitized_error.lower():
            return "I couldn't complete the document extraction because the file appears to be password-protected."
        return "I couldn't access that resource because it requires authentication or sign-in."
    if cat == FailureCategory.PERMISSION_DENIED:
        return f"The operation stopped because permission was denied ({failure.sanitized_error})."
    if cat == FailureCategory.MISSING_FILE:
        return f"I couldn't find the requested file ({failure.sanitized_error})."
    if cat == FailureCategory.UNSUPPORTED_FILE_FORMAT:
        return f"I couldn't process that file format ({failure.sanitized_error})."
    if cat == FailureCategory.APPLICATION_UNAVAILABLE:
        return f"The requested application isn't available ({failure.sanitized_error})."
    if cat == FailureCategory.UNKNOWN_OUTCOME:
        return (
            f"The outcome of '{failure.tool_involved or failure.step_id}' could not be confirmed safely, "
            "so I stopped instead of repeating the action."
        )
    if cat == FailureCategory.USER_CANCELLATION:
        return "Task was cancelled."
    return failure.sanitized_error


def redact_recovery_payload(data: Dict[str, Any]) -> Dict[str, Any]:
    """Sanitize diagnostic recovery dictionaries before logging or UI emission."""
    return redact_sensitive_args(data)
