"""Modular, schema-validated tool registry with risk checks and audit logging."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Type

from pydantic import BaseModel, ValidationError

from jarvis.tools.security import (
    ApprovalManager,
    AuditLogger,
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopController,
    RiskLevel,
    default_authorized_roots,
)

logger = logging.getLogger("jarvis.tools.registry")


@dataclass
class ToolContext:
    """Runtime execution context passed to every tool handler."""

    session_id: str
    personality_id: str
    authorized_roots: List[Path] = field(default_factory=default_authorized_roots)
    approval_manager: Optional[ApprovalManager] = None
    emergency_stop: Optional[EmergencyStopController] = None
    server_registry: Optional[Dict[str, Any]] = None


@dataclass
class ToolResult:
    """Structured, verified outcome returned by a tool handler."""

    success: bool
    output: str
    data: Dict[str, Any] = field(default_factory=dict)
    verified: bool = True
    error: Optional[str] = None


ToolHandler = Callable[[Any, ToolContext], Awaitable[ToolResult]]
RiskEvaluator = Callable[[Any], RiskLevel]
SummaryBuilder = Callable[[Any], str]


@dataclass
class ToolDefinition:
    """Schema-validated tool registration."""

    name: str
    description: str
    parameters_model: Type[BaseModel]
    handler: ToolHandler
    risk_level: RiskLevel = RiskLevel.SAFE
    risk_evaluator: Optional[RiskEvaluator] = None
    summary_builder: Optional[SummaryBuilder] = None
    timeout_seconds: float = 30.0
    category: str = "general"

    def evaluate_risk(self, args: BaseModel) -> RiskLevel:
        if self.risk_evaluator is not None:
            return self.risk_evaluator(args)
        return self.risk_level

    def build_summary(self, args: BaseModel) -> str:
        if self.summary_builder is not None:
            return self.summary_builder(args)
        return f"Execute {self.name} with {args.model_dump()}"

    def to_ollama_schema(self) -> Dict[str, Any]:
        """Serialize into Ollama's native `/api/chat` `tools` JSON schema."""
        schema = self.parameters_model.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


class ToolRegistry:
    """Central registry managing tools, validation, approvals, timeouts, and audit logs."""

    def __init__(
        self,
        approval_manager: Optional[ApprovalManager] = None,
        emergency_stop: Optional[EmergencyStopController] = None,
        audit_logger: Optional[AuditLogger] = None,
        authorized_roots: Optional[List[Path]] = None,
    ) -> None:
        self._tools: Dict[str, ToolDefinition] = {}
        self.approvals = approval_manager or ApprovalManager()
        self.emergency_stop = emergency_stop or EmergencyStopController()
        self.audit = audit_logger or AuditLogger()
        self.authorized_roots = authorized_roots or default_authorized_roots()
        self.active_servers: Dict[str, Any] = {}

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_tools(self) -> List[ToolDefinition]:
        return list(self._tools.values())

    def get_ollama_tools(self) -> List[Dict[str, Any]]:
        return [t.to_ollama_schema() for t in self._tools.values()]

    async def execute(
        self,
        name: str,
        raw_arguments: Dict[str, Any],
        *,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> ToolResult:
        """Validate, authorize, execute with timeout, and audit a tool call."""
        self.emergency_stop.check()

        tool = self._tools.get(name)
        if tool is None:
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=RiskLevel.BLOCKED,
                arguments=raw_arguments or {},
                status="unknown_tool",
                error=f"Tool '{name}' is not registered.",
            )
            return ToolResult(
                success=False,
                verified=False,
                output=f"Unknown tool '{name}'.",
                error=f"Tool '{name}' is not registered.",
            )

        try:
            validated = tool.parameters_model.model_validate(raw_arguments or {})
        except ValidationError as exc:
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=tool.risk_level,
                arguments=raw_arguments or {},
                status="validation_error",
                error=str(exc),
            )
            return ToolResult(
                success=False,
                verified=False,
                output=f"Invalid arguments for '{name}': {exc}",
                error=str(exc),
            )

        args_dict = validated.model_dump()
        risk = tool.evaluate_risk(validated)

        if risk == RiskLevel.BLOCKED:
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=risk,
                arguments=args_dict,
                status="blocked",
                error="Action blocked by security policy.",
            )
            raise BlockedActionError(f"Action '{name}' is blocked by security policy.")

        if risk == RiskLevel.CONFIRMATION_REQUIRED:
            approved = self.approvals.consume_if_approved(approval_id, name, args_dict)
            if not approved:
                pending = self.approvals.create_pending(
                    tool_name=name,
                    arguments=args_dict,
                    session_id=session_id,
                    summary=tool.build_summary(validated),
                )
                self.audit.record(
                    session_id=session_id,
                    personality_id=personality_id,
                    tool_name=name,
                    risk_level=risk,
                    arguments=args_dict,
                    status="pending_confirmation",
                )
                raise ConfirmationRequiredError(pending)

        ctx = ToolContext(
            session_id=session_id,
            personality_id=personality_id,
            authorized_roots=self.authorized_roots,
            approval_manager=self.approvals,
            emergency_stop=self.emergency_stop,
            server_registry=self.active_servers,
        )

        t0 = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                tool.handler(validated, ctx),
                timeout=tool.timeout_seconds,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=risk,
                arguments=args_dict,
                status="success" if result.success else "failed",
                duration_ms=elapsed_ms,
                error=result.error,
            )
            return result
        except asyncio.TimeoutError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = f"Tool '{name}' timed out after {tool.timeout_seconds:.1f}s."
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=risk,
                arguments=args_dict,
                status="timeout",
                duration_ms=elapsed_ms,
                error=err,
            )
            return ToolResult(success=False, verified=False, output=err, error=err)
        except asyncio.CancelledError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=risk,
                arguments=args_dict,
                status="cancelled",
                duration_ms=elapsed_ms,
                error="Cancelled by user or emergency stop.",
            )
            raise
        except BlockedActionError:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=RiskLevel.BLOCKED,
                arguments=args_dict,
                status="blocked",
                duration_ms=elapsed_ms,
            )
            raise
        except ConfirmationRequiredError:
            raise
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            err = f"Tool '{name}' error: {exc}"
            logger.exception("Tool execution failure in %s", name)
            self.audit.record(
                session_id=session_id,
                personality_id=personality_id,
                tool_name=name,
                risk_level=risk,
                arguments=args_dict,
                status="error",
                duration_ms=elapsed_ms,
                error=err,
            )
            return ToolResult(success=False, verified=False, output=err, error=err)
