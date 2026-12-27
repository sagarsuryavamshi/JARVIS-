"""Cross-application workflow context, capability matrix, and safety preflight checks (Phase 11.4)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional

from jarvis.agent.models import ExecutionPlan, PlanStep

logger = logging.getLogger("jarvis.agent.workflows")

SupportLevel = Literal["fully_supported", "partially_supported", "unsupported"]

_CLIPBOARD_INTENT_RE = re.compile(r"\b(?:clipboard|pbcopy|pbpaste|pasteboard)\b", re.IGNORECASE)
_TERMINAL_CMD_RE = re.compile(
    r"(?:;|&&|\|\||\$\(|`|/bin/sh|/bin/bash|zsh\s+-c|osascript\s+-e)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AppCapabilitySpec:
    """Capability, stable bundle ID, and permission summary for a macOS application."""

    key: str
    display_name: str
    bundle_id: str
    support_level: SupportLevel
    supported_operations: tuple[str, ...]
    unsupported_operations: tuple[str, ...] = ()
    macos_permissions: tuple[str, ...] = ()
    requires_approval_for: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "bundle_id": self.bundle_id,
            "support_level": self.support_level,
            "supported_operations": list(self.supported_operations),
            "unsupported_operations": list(self.unsupported_operations),
            "macos_permissions": list(self.macos_permissions),
            "requires_approval_for": list(self.requires_approval_for),
            "notes": self.notes,
        }


APP_CAPABILITY_MATRIX: Dict[str, AppCapabilitySpec] = {
    "finder": AppCapabilitySpec(
        key="finder",
        display_name="Finder",
        bundle_id="com.apple.finder",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_item_directory", "search_files", "copy", "move", "create_dir"),
        unsupported_operations=("bypass_protected_system_folders",),
        macos_permissions=("Automation", "Files & Folders"),
        requires_approval_for=("trash", "overwrite", "organize_downloads"),
    ),
    "safari": AppCapabilitySpec(
        key="safari",
        display_name="Safari",
        bundle_id="com.apple.Safari",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_url"),
        unsupported_operations=("autonomous_form_filling", "password_extraction", "dom_script_injection"),
        macos_permissions=("Automation",),
    ),
    "chrome": AppCapabilitySpec(
        key="chrome",
        display_name="Google Chrome",
        bundle_id="com.google.Chrome",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_url", "read_only_tab_discovery", "youtube_playback"),
        unsupported_operations=("autonomous_form_filling", "remote_debugging", "cookie_password_access", "incognito_inspection"),
        macos_permissions=("Automation", "Screen Recording (only if screen reading authorized)"),
    ),
    "vscode": AppCapabilitySpec(
        key="vscode",
        display_name="Visual Studio Code",
        bundle_id="com.microsoft.VSCode",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_project_directory", "read_only_code_inspection", "git_status"),
        unsupported_operations=("unapproved_source_modification", "unrestricted_terminal_exec"),
        requires_approval_for=("run_dev_command", "manage_file_overwrite"),
    ),
    "terminal": AppCapabilitySpec(
        key="terminal",
        display_name="Terminal",
        bundle_id="com.apple.Terminal",
        support_level="fully_supported",
        supported_operations=("open", "switch"),
        unsupported_operations=("automatic_arbitrary_shell_execution",),
        macos_permissions=("Automation",),
        notes="Opening Terminal never auto-executes generated shell commands.",
    ),
    "preview": AppCapabilitySpec(
        key="preview",
        display_name="Preview",
        bundle_id="com.apple.Preview",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_pdf_or_image"),
        unsupported_operations=("pdf_form_submission",),
    ),
    "textedit": AppCapabilitySpec(
        key="textedit",
        display_name="TextEdit",
        bundle_id="com.apple.TextEdit",
        support_level="fully_supported",
        supported_operations=("open", "switch", "open_text_or_markdown"),
    ),
    "notes": AppCapabilitySpec(
        key="notes",
        display_name="Notes",
        bundle_id="com.apple.Notes",
        support_level="partially_supported",
        supported_operations=("open", "switch", "check_available"),
        unsupported_operations=("direct_note_body_injection",),
        macos_permissions=("Automation",),
        notes="Supports launching Apple Notes; saving notes reliably creates an authorized Markdown document instead of mutating Notes database directly.",
    ),
    "calculator": AppCapabilitySpec(
        key="calculator",
        display_name="Calculator",
        bundle_id="com.apple.Calculator",
        support_level="fully_supported",
        supported_operations=("open", "switch", "deterministic_arithmetic"),
    ),
}


_ALIAS_TO_MATRIX_KEY: Dict[str, str] = {
    "finder": "finder",
    "safari": "safari",
    "chrome": "chrome",
    "google chrome": "chrome",
    "vscode": "vscode",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "terminal": "terminal",
    "preview": "preview",
    "textedit": "textedit",
    "text edit": "textedit",
    "notes": "notes",
    "apple notes": "notes",
    "calculator": "calculator",
    "calc": "calculator",
}


def _default_app_availability_checker() -> Callable[[str], Dict[str, Any]]:
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    if adapter.os_family == "windows":
        from jarvis.platform.windows_apps import get_windows_app_controller

        return get_windows_app_controller().check_availability
    from jarvis.tools.macos import check_application_availability

    return check_application_availability


def get_app_capability_matrix(
    *,
    live_check: bool = False,
    availability_checker: Optional[Callable[[str], Dict[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return structured capability matrix across supported desktop applications."""
    checker = availability_checker
    if live_check and checker is None:
        checker = _default_app_availability_checker()

    out: Dict[str, Dict[str, Any]] = {}
    for key, spec in APP_CAPABILITY_MATRIX.items():
        row = spec.to_dict()
        if live_check and checker is not None:
            row["availability"] = checker(spec.display_name)
        out[key] = row
    return out


@dataclass
class WorkflowContext:
    """Scoped temporary cross-application workflow state isolated per task and conversation."""

    task_id: str
    session_id: str
    target_apps: List[str] = field(default_factory=list)
    app_availability: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    project_directory: Optional[str] = None
    active_document_path: Optional[str] = None
    generated_files: Dict[str, str] = field(default_factory=dict)
    completed_steps: List[str] = field(default_factory=list)
    pending_steps: List[str] = field(default_factory=list)

    def register_target_app(self, app_name: str, info: Optional[Dict[str, Any]] = None) -> None:
        clean = (app_name or "").strip()
        if not clean:
            return
        if clean not in self.target_apps:
            self.target_apps.append(clean)
        if info is not None:
            self.app_availability[clean] = dict(info)

    def record_step_result(
        self,
        step_id: str,
        *,
        result_data: Optional[Dict[str, Any]] = None,
        arguments: Optional[Dict[str, Any]] = None,
    ) -> None:
        if step_id not in self.completed_steps:
            self.completed_steps.append(step_id)
        if step_id in self.pending_steps:
            self.pending_steps.remove(step_id)
        data = result_data or {}
        args = arguments or {}

        for key in ("path", "destination"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                self.generated_files[step_id] = val.strip()
                self.active_document_path = val.strip()
                break
        proj = args.get("project_path") or data.get("repo")
        if isinstance(proj, str) and proj.strip():
            self.project_directory = proj.strip()

    def latest_generated_file(self, dep_ids: Optional[List[str]] = None) -> Optional[str]:
        if dep_ids:
            for dep in reversed(dep_ids):
                if dep in self.generated_files:
                    return self.generated_files[dep]
        if self.active_document_path:
            return self.active_document_path
        if self.generated_files:
            return list(self.generated_files.values())[-1]
        return None

    def clear(self) -> None:
        self.target_apps.clear()
        self.app_availability.clear()
        self.project_directory = None
        self.active_document_path = None
        self.generated_files.clear()
        self.completed_steps.clear()
        self.pending_steps.clear()


def _check_terminal_command_injection(step: PlanStep) -> Optional[str]:
    if step.tool_name in ("manage_application", "open_item"):
        app = str(step.arguments.get("app_name") or "")
        target = str(step.arguments.get("target") or "")
        if _TERMINAL_CMD_RE.search(app) or (_ALIAS_TO_MATRIX_KEY.get(app.lower()) == "terminal" and _TERMINAL_CMD_RE.search(target)):
            return f"Blocked unsafe command payload targeting Terminal in step '{step.step_id}'."
    return None


def preflight_cross_app_plan(
    plan: ExecutionPlan,
    *,
    original_request: str,
    availability_checker: Optional[Callable[[str], Dict[str, Any]]] = None,
    workflow_context: Optional[WorkflowContext] = None,
) -> Optional[str]:
    """Validate cross-application workflow prerequisites before execution without mutating system state.

    Returns a clear human-readable error/clarification message if a critical requirement is
    blocked or unavailable, or None when preflight passes.
    """
    if _CLIPBOARD_INTENT_RE.search(original_request or "") and not re.search(
        r"\b(?:allow|permit|authorize)\s+(?:my\s+|the\s+)?clipboard\b",
        original_request or "",
        re.IGNORECASE,
    ):
        return "JARVIS does not read or overwrite your clipboard unless explicitly authorized."

    checker = availability_checker or _default_app_availability_checker()

    open_app_steps = [
        s
        for s in plan.steps
        if s.tool_name == "manage_application"
        and str(s.arguments.get("action") or "open").strip().lower() in ("open", "")
    ]
    is_multi_app_open = len(open_app_steps) > 1 and len(open_app_steps) == len(plan.steps)
    multi_app_missing: List[str] = []
    multi_app_found = 0

    for step in plan.steps:
        inj_err = _check_terminal_command_injection(step)
        if inj_err:
            return inj_err

        if step.tool_name in ("manage_application", "open_item"):
            app_arg = str(step.arguments.get("app_name") or "").strip()
            act = str(step.arguments.get("action") or "open").strip().lower()
            if app_arg and act in ("open", "switch", "check_available", ""):
                info = checker(app_arg)
                if workflow_context is not None:
                    workflow_context.register_target_app(app_arg, info)
                if info.get("ambiguous"):
                    cands = ", ".join(info.get("candidates") or [])
                    return f"I found multiple applications matching '{app_arg}': {cands}. Which one would you like to open?"
                if not info.get("installed", False):
                    if is_multi_app_open:
                        multi_app_missing.append(app_arg)
                        continue
                    sug = info.get("suggestions") or []
                    alt = f" Available alternatives: {', '.join(sug)}." if sug else ""
                    key = _ALIAS_TO_MATRIX_KEY.get(app_arg.lower())
                    if key == "notes":
                        return (
                            f"{app_arg} is unavailable for this operation on your computer. "
                            "I can save the notes as a Markdown document in Documents instead if you confirm."
                        )
                    return f"'{app_arg}' is not installed on this computer.{alt}"
                elif is_multi_app_open:
                    multi_app_found += 1

    if is_multi_app_open and multi_app_found == 0 and multi_app_missing:
        return f"None of the requested applications ({', '.join(multi_app_missing)}) appear to be installed on this computer."

    return None
