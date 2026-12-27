"""Hybrid intelligent task router, capability matcher, and fallback selector (Phase 11.3)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set

from jarvis.agent.models import PlanStep, RoutingMode, TaskCategory, TaskComplexity
from jarvis.agent.planner import (
    TaskClassification,
    classify_task_request,
    detect_missing_clarification,
)

if TYPE_CHECKING:
    from jarvis.agent.agents import AgentRegistry
    from jarvis.tools.registry import ToolRegistry

# Deterministic tie-breaking & specificity order across built-in specialists
_AGENT_PRIORITY_ORDER: Dict[str, int] = {
    "coding": 1,
    "document": 2,
    "research": 3,
    "system": 4,
    "analysis": 5,
    "verification": 6,
    "coordinator": 7,
}

_CAPABILITY_SIGNALS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "coding",
        "code_analysis",
        re.compile(
            r"\b(?:python|javascript|typescript|rust|java|c\+\+|code|codebase|script|function|"
            r"class|bug|error|traceback|syntax|refactor|debug|directory|repo|repository|"
            r"\.py|\.ts|\.tsx|\.rs|\.js)\b|कोड|बग|त्रुटि",
            re.IGNORECASE,
        ),
    ),
    (
        "research",
        "web_search",
        re.compile(
            r"\b(?:research|search|internet|web|webpage|website|online|latest|recent|news|"
            r"article|sources?|documentation|docs|dhundho|khojo)\b|खोजो|ढूंढो|इंटरनेट",
            re.IGNORECASE,
        ),
    ),
    (
        "document",
        "document_analysis",
        re.compile(
            r"\b(?:pdf|doc|docx|pptx|xlsx|csv|notes|revision|summary|summarize|summarise|"
            r"report|document|draft|export|save\b.{0,30}\b(?:documents|desktop|file|folder))\b|"
            r"सारांश|रिपोर्ट|नोट्स|दस्तावेज़",
            re.IGNORECASE,
        ),
    ),
    (
        "analysis",
        "comparison",
        re.compile(
            r"\b(?:compare|contrast|evaluate|recommend|pros?\s+and\s+cons?|trade[- ]?offs?|"
            r"advantages|disadvantages|difference|differences|analyze|analyse|best|suitable|"
            r"calculate|tulna|behtar)\b|तुलना|विश्लेषण|अंतर|बेहतर",
            re.IGNORECASE,
        ),
    ),
    (
        "system",
        "macos_control",
        re.compile(
            r"\b(?:spotify|chrome|safari|vscode|calculator|battery|application|app|volume|brightness|bluetooth|"
            r"wifi|wi-fi|timer|alarm|downloads(?:\s+folder)?|documents(?:\s+folder)?|organize|trash|kholo|"
            r"band\s+karo|chalu\s+karo)\b|खोलो|बंद\s+करो|टाइमर",
            re.IGNORECASE,
        ),
    ),
    (
        "verification",
        "verification",
        re.compile(
            r"\b(?:verify|validate|verified|confirm\s+(?:saved|created|exists|output)|"
            r"double[- ]?check)\b|सत्यापित",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class RoutingDecision:
    """Result of HybridTaskRouter selecting the minimum sufficient execution path."""

    mode: RoutingMode
    category: TaskCategory
    complexity: TaskComplexity
    language: str
    selected_agents: List[str] = field(default_factory=list)
    primary_agent: Optional[str] = None
    required_capabilities: List[str] = field(default_factory=list)
    needs_planning: bool = False
    use_deep_reasoning: bool = False
    routing_ms: float = 0.0
    avoided_agents: int = 0
    unavailable_capabilities: List[str] = field(default_factory=list)
    clarification_question: Optional[str] = None
    reason: str = ""
    classification: Optional[TaskClassification] = None


def extract_required_capabilities(
    message: str,
    *,
    has_attachments: bool = False,
    has_document_context: bool = False,
) -> tuple[List[str], Dict[str, List[str]]]:
    """Deterministically infer required capabilities and candidate specialist roles from NL."""
    caps: List[str] = []
    role_caps: Dict[str, List[str]] = {}
    low = (message or "").lower()

    for role, cap_name, pattern in _CAPABILITY_SIGNALS:
        if pattern.search(low):
            if cap_name not in caps:
                caps.append(cap_name)
            role_caps.setdefault(role, []).append(cap_name)

    if (has_attachments or has_document_context) and "document_analysis" not in caps:
        caps.append("document_analysis")
        role_caps.setdefault("document", []).append("document_analysis")

    # Saving reports or generated documents implies verification when explicitly requested or saving to folder
    if (
        "document" in role_caps
        and re.search(r"\b(?:save|export|write|store|verified?)\b", low)
        and "verification" not in caps
    ):
        caps.append("verification")
        role_caps.setdefault("verification", []).append("verification")

    return caps, role_caps


def select_best_agent_for_capability(
    capability: str,
    agent_registry: AgentRegistry,
    *,
    tool_registry: Optional[ToolRegistry] = None,
    required_tool: Optional[str] = None,
    excluded: Optional[Set[str]] = None,
) -> Optional[str]:
    """Pick the highest-priority enabled specialist supporting `capability` (and optional `required_tool`)."""
    excluded_ids = excluded or set()
    candidates = agent_registry.find_by_capability(capability, enabled_only=True)
    if not candidates and required_tool:
        candidates = agent_registry.find_by_tool(required_tool, enabled_only=True)

    filtered = []
    for ag in candidates:
        if ag.agent_id in excluded_ids:
            continue
        if required_tool:
            if required_tool not in ag.allowed_tools:
                continue
            if tool_registry is not None and (
                tool_registry.get(required_tool) is None
                or not tool_registry.is_tool_platform_supported(required_tool)
            ):
                continue
        filtered.append(ag)

    if not filtered:
        return None
    filtered.sort(
        key=lambda a: (
            _AGENT_PRIORITY_ORDER.get(a.agent_id, 99),
            0 if a.definition.resource_tier == "lightweight" else 1,
            len(a.allowed_tools),
        )
    )
    return filtered[0].agent_id


def find_fallback_agent_for_step(
    step: PlanStep,
    agent_registry: AgentRegistry,
    *,
    tool_registry: Optional[ToolRegistry] = None,
    excluded: Optional[Set[str]] = None,
) -> Optional[str]:
    """Find an enabled authorized fallback specialist if the step's primary agent is disabled/unavailable."""
    excluded_ids = set(excluded or set())
    if step.assigned_agent:
        excluded_ids.add(step.assigned_agent)

    if step.tool_name:
        if tool_registry is not None and (
            tool_registry.get(step.tool_name) is None
            or not tool_registry.is_tool_platform_supported(step.tool_name)
        ):
            return None
        owners = [
            ag
            for ag in agent_registry.find_by_tool(step.tool_name, enabled_only=True)
            if ag.agent_id not in excluded_ids
        ]
        if not owners:
            return None
        owners.sort(key=lambda a: (_AGENT_PRIORITY_ORDER.get(a.agent_id, 99), len(a.allowed_tools)))
        return owners[0].agent_id

    # Tool-less reasoning/verification/document fallback respects specialization safely
    role_hints = {
        "analysis": ("coordinator", "document"),
        "document": ("analysis", "coordinator"),
        "coding": ("analysis",),
        "verification": ("coordinator",),
        "coordinator": ("analysis",),
    }
    for cand_id in role_hints.get(step.assigned_agent or "", ()):
        if cand_id in excluded_ids:
            continue
        ag = agent_registry.get(cand_id)
        if ag is not None and ag.enabled:
            return ag.agent_id
    return None


class HybridTaskRouter:
    """Routes requests across direct_response, direct_tool, single_agent, and multi_agent efficiently."""

    def __init__(
        self,
        *,
        agent_registry: Optional[AgentRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
    ) -> None:
        self.agent_registry = agent_registry
        self.tool_registry = tool_registry

    def route(
        self,
        message: str,
        *,
        has_attachments: bool = False,
        has_document_context: bool = False,
        classification: Optional[TaskClassification] = None,
    ) -> RoutingDecision:
        t0 = time.monotonic()
        cls = classification or classify_task_request(
            message,
            has_attachments=has_attachments,
            has_document_context=has_document_context,
        )
        total_enabled = (
            len(self.agent_registry.list_agents(enabled_only=True))
            if self.agent_registry is not None
            else 7
        )

        # Priority 1A: Pure conversational greetings / pleasantries (no specialist signals)
        caps, role_caps = extract_required_capabilities(
            message,
            has_attachments=has_attachments,
            has_document_context=has_document_context,
        )
        if cls.category == "simple_conversation" and not caps:
            ms = round((time.monotonic() - t0) * 1000.0, 3)
            return RoutingDecision(
                mode="direct_response",
                category=cls.category,
                complexity=cls.complexity,
                language=cls.language,
                selected_agents=[],
                needs_planning=False,
                use_deep_reasoning=cls.use_deep_reasoning,
                routing_ms=ms,
                avoided_agents=total_enabled,
                reason=cls.reason,
                classification=cls,
            )

        # Priority 1B: Direct single-action command fast path (0 multi-agent planning)
        if cls.category == "direct_action":
            ms = round((time.monotonic() - t0) * 1000.0, 3)
            return RoutingDecision(
                mode="direct_tool",
                category=cls.category,
                complexity=cls.complexity,
                language=cls.language,
                selected_agents=[],
                needs_planning=False,
                use_deep_reasoning=False,
                routing_ms=ms,
                avoided_agents=total_enabled,
                clarification_question=cls.missing_info_hint,
                reason=cls.reason,
                classification=cls,
            )

        # Priority 2: Deterministic capability matching

        selected: List[str] = []
        unavailable: List[str] = []
        if self.agent_registry is not None:
            for cap in caps:
                # Prefer specific natural role first, else lookup fallback by capability
                preferred_roles = [r for r, rcaps in role_caps.items() if cap in rcaps]
                chosen: Optional[str] = None
                for pr in preferred_roles:
                    ag = self.agent_registry.get(pr)
                    if ag is not None and ag.enabled:
                        if (
                            self.tool_registry is not None
                            and cap == "macos_control"
                            and not self.tool_registry.is_tool_platform_supported("manage_application")
                        ):
                            continue
                        chosen = ag.agent_id
                        break
                if chosen is None:
                    chosen = select_best_agent_for_capability(
                        cap,
                        self.agent_registry,
                        tool_registry=self.tool_registry,
                    )
                if chosen is not None:
                    if chosen not in selected:
                        selected.append(chosen)
                else:
                    unavailable.append(cap)
        else:
            selected = sorted(role_caps.keys(), key=lambda k: _AGENT_PRIORITY_ORDER.get(k, 99))

        # Ambiguity check before launching multi-agent planning
        clarify = cls.missing_info_hint or detect_missing_clarification(
            message,
            has_attachments=has_attachments,
            has_document_context=has_document_context,
        )

        # Pure single-capability vs genuine multi-agent distinction
        if not cls.needs_planning and len(selected) <= 1:
            primary = selected[0] if selected else ("analysis" if cls.use_deep_reasoning else None)
            final_selected = [primary] if primary else []
            ms = round((time.monotonic() - t0) * 1000.0, 3)
            return RoutingDecision(
                mode="single_agent",
                category=cls.category,
                complexity=cls.complexity,
                language=cls.language,
                selected_agents=final_selected,
                primary_agent=primary,
                required_capabilities=caps,
                needs_planning=False,
                use_deep_reasoning=cls.use_deep_reasoning,
                routing_ms=ms,
                avoided_agents=max(0, total_enabled - len(final_selected)),
                unavailable_capabilities=unavailable,
                clarification_question=clarify,
                reason="Single specialized capability suffices cleanly.",
                classification=cls,
            )

        # Multi-step / multi-capability objective -> Coordinator + minimum specialist set
        if not selected:
            selected = ["analysis"] if cls.use_deep_reasoning else ["coordinator"]
        if len(selected) > 1 and "coordinator" not in selected:
            selected.append("coordinator")
        selected.sort(key=lambda r: _AGENT_PRIORITY_ORDER.get(r, 99))

        mode: RoutingMode = "single_agent" if (len(selected) == 1 and not cls.needs_planning) else "multi_agent"
        ms = round((time.monotonic() - t0) * 1000.0, 3)
        return RoutingDecision(
            mode=mode,
            category=cls.category,
            complexity=cls.complexity,
            language=cls.language,
            selected_agents=selected,
            primary_agent=selected[0],
            required_capabilities=caps,
            needs_planning=cls.needs_planning or mode == "multi_agent",
            use_deep_reasoning=cls.use_deep_reasoning,
            routing_ms=ms,
            avoided_agents=max(0, total_enabled - len(selected)),
            unavailable_capabilities=unavailable,
            clarification_question=clarify,
            reason=f"Hybrid capability match selected {len(selected)} minimal specialist(s).",
            classification=cls,
        )
