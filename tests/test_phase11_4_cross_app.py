"""Phase 11.4 — Cross-Application Workflows, Capability Resolution & Approval Safety Tests."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import pytest
from pydantic import BaseModel

from jarvis.agent import (
    AgentOrchestrator,
    AgentTaskState,
    AgentTaskStore,
    AutonomyMode,
    ExecutionPlan,
    HybridTaskRouter,
    PlanStep,
    StepStatus,
    get_app_capability_matrix,
    preflight_cross_app_plan,
)
from jarvis.tools.files import register_file_tools
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel


@dataclass
class _FakeResp:
    content: str
    model: str = "qwen3:8b"
    total_duration_ms: float = 9.0
    prompt_eval_count: int = 35
    eval_count: int = 30
    tool_calls: List[Any] = field(default_factory=list)


class _StubOllama:
    def __init__(self, scripted: List[str] | None = None) -> None:
        self.scripted = list(scripted or [])
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> _FakeResp:
        self.calls.append({"messages": messages, **kwargs})
        await asyncio.sleep(0.01)
        txt = self.scripted.pop(0) if self.scripted else "# Summary Notes\n- Key FastAPI JWT & OAuth2 points."
        return _FakeResp(content=txt)


class _SearchArgs(BaseModel):
    query: str


class _ManageAppArgs(BaseModel):
    action: str = "open"
    app_name: str = ""


class _OpenItemArgs(BaseModel):
    target: str
    app_name: str | None = None


class _OpenVSCodeArgs(BaseModel):
    project_path: str


def _make_cross_app_env(
    tmp_path: Path,
    *,
    installed_apps: set[str] | None = None,
    slow_research_s: float = 0.0,
) -> tuple[ToolRegistry, Dict[str, Any]]:
    apps = installed_apps if installed_apps is not None else {
        "Finder", "Safari", "Google Chrome", "Visual Studio Code",
        "Terminal", "Preview", "TextEdit", "Calculator", "Spotify",
    }
    state: Dict[str, Any] = {
        "order": [],
        "opened_apps": [],
        "opened_items": [],
        "vscode_paths": [],
        "installed_apps": apps,
    }
    reg = ToolRegistry(authorized_roots=[tmp_path])
    register_file_tools(reg)

    async def _web_search(args: _SearchArgs, ctx: ToolContext) -> ToolResult:
        if slow_research_s:
            await asyncio.sleep(slow_research_s)
        state["order"].append(("web_search", args.query))
        return ToolResult(
            success=True,
            output=f"FastAPI OAuth2 & JWT docs overview for {args.query}.",
            data={"url": "https://fastapi.tiangolo.com/tutorial/security/"},
        )

    async def _manage_app(args: _ManageAppArgs, ctx: ToolContext) -> ToolResult:
        state["order"].append(("manage_application", args.app_name))
        if args.app_name not in state["installed_apps"]:
            return ToolResult(success=False, verified=False, output=f"'{args.app_name}' not installed", error="not installed")
        if args.action == "open":
            state["opened_apps"].append(args.app_name)
        return ToolResult(success=True, verified=True, output=f"Opened {args.app_name}.", data={"app_name": args.app_name})

    async def _open_item(args: _OpenItemArgs, ctx: ToolContext) -> ToolResult:
        state["order"].append(("open_item", args.target, args.app_name))
        if args.app_name and args.app_name not in state["installed_apps"]:
            return ToolResult(success=False, verified=False, output=f"Application '{args.app_name}' is unavailable.", error="unavailable")
        if not args.target.startswith(("http://", "https://")) and not Path(args.target).exists():
            return ToolResult(success=False, verified=False, output=f"File missing: {args.target}", error="missing file")
        state["opened_items"].append((args.target, args.app_name))
        return ToolResult(success=True, verified=True, output=f"Opened {args.target}.", data={"target": args.target, "app_name": args.app_name})

    async def _open_vscode(args: _OpenVSCodeArgs, ctx: ToolContext) -> ToolResult:
        p = Path(args.project_path)
        if not p.exists():
            return ToolResult(success=False, verified=False, output="Project path does not exist.", error="missing project")
        state["order"].append(("open_vscode", str(p)))
        state["vscode_paths"].append(str(p))
        return ToolResult(success=True, verified=True, output=f"Opened {p} in Visual Studio Code.")

    reg.register(ToolDefinition("web_search", "Web search.", _SearchArgs, _web_search, RiskLevel.SAFE, category="web"))
    reg.register(ToolDefinition("manage_application", "App control.", _ManageAppArgs, _manage_app, RiskLevel.SAFE, category="macos"))
    reg.register(ToolDefinition("open_item", "Open file or URL.", _OpenItemArgs, _open_item, RiskLevel.SAFE, category="macos"))
    reg.register(ToolDefinition("open_vscode", "Open VS Code project.", _OpenVSCodeArgs, _open_vscode, RiskLevel.SAFE, category="developer"))
    return reg, state


def _fake_checker(installed: set[str]):
    def _chk(name: str) -> Dict[str, Any]:
        clean = {"vscode": "Visual Studio Code", "vs code": "Visual Studio Code", "chrome": "Google Chrome", "notes": "Notes", "apple notes": "Notes"}.get(name.lower(), name)
        return {
            "installed": clean in installed or name in installed,
            "running": False,
            "app_name": clean,
            "bundle_id": "",
            "path": f"/Applications/{clean}.app" if (clean in installed or name in installed) else "",
            "suggestions": ["TextEdit", "Preview"] if clean not in installed else [],
        }

    return _chk


def test_1_2_and_15_cross_app_routing_capability_matrix_and_direct_bypass(tmp_path: Path) -> None:
    """1, 2 & 15. Cross-app workflows route to multi_agent while single apps bypass; capability matrix accurately classifies apps."""
    reg, state = _make_cross_app_env(tmp_path)
    router = HybridTaskRouter(tool_registry=reg)

    # 15. Direct single-app launch bypasses workflow planner cleanly
    d_single = router.route("Open Spotify")
    assert d_single.mode == "direct_tool" and d_single.needs_planning is False

    # 1. Cross-app commands trigger structured multi-step workflows
    for req in (
        "Research FastAPI authentication, prepare notes, save them in Documents and open the saved file",
        "Open VS Code, Spotify and Chrome",
        "Open my JARVIS project in VS Code, open Terminal and show me the FastAPI documentation",
        "Organize the PDFs in my Downloads folder",
        "Compare these websites, create a report and open it in Preview",
    ):
        d = router.route(req)
        assert d.needs_planning is True, f"Expected planning=True for: {req}"

    # 2. Capability matrix with mock live availability check
    matrix = get_app_capability_matrix(live_check=True, availability_checker=_fake_checker(state["installed_apps"]))
    assert matrix["vscode"]["support_level"] == "fully_supported"
    assert matrix["terminal"]["support_level"] == "fully_supported"
    assert "automatic_arbitrary_shell_execution" in matrix["terminal"]["unsupported_operations"]
    assert matrix["notes"]["support_level"] == "partially_supported"
    assert matrix["preview"]["availability"]["installed"] is True


@pytest.mark.asyncio
async def test_3_4_and_11_research_to_doc_transfer_and_dependency_order(tmp_path: Path) -> None:
    """3, 4 & 11. Research -> Notes -> Save -> Verify -> Open passes generated path via WorkflowContext in exact order."""
    reg, state = _make_cross_app_env(tmp_path)
    docs_dir = tmp_path / "Documents"
    out_file = docs_dir / "fastapi_auth_notes.md"
    orch = AgentOrchestrator(
        ollama=_StubOllama(["# FastAPI Auth Notes\nUse OAuth2PasswordBearer + PyJWT."]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "wf.db")),
        app_availability_checker=_fake_checker(state["installed_apps"]),
    )

    plan = ExecutionPlan(
        objective="Research FastAPI authentication, prepare notes, save in Documents, verify, and open in Preview",
        steps=[
            PlanStep(step_id="s1", title="Research FastAPI auth", assigned_agent="research", tool_name="web_search", arguments={"query": "FastAPI authentication"}),
            PlanStep(step_id="s2", title="Prepare structured notes", assigned_agent="document", tool_name=None, depends_on=["s1"]),
            PlanStep(step_id="s3", title="Save notes in Documents", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(out_file), "content": "{{s2.output}}"}, depends_on=["s2"]),
            PlanStep(step_id="s4", title="Verify saved notes", assigned_agent="verification", tool_name=None, depends_on=["s3"]),
            PlanStep(step_id="s5", title="Open saved file in Preview", assigned_agent="system", tool_name="open_item", arguments={"target": "{{s3.path}}", "app_name": "Preview"}, depends_on=["s4"]),
        ],
    )
    task = await orch.create_and_run_task("Research FastAPI authentication and open notes", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert out_file.is_file()
    assert state["opened_items"] == [(str(out_file), "Preview")]
    # Verify exact dependency ordering across all 5 steps in task history
    completed_titles = [
        h["detail"].split(":")[0]
        for h in task.history
        if h.get("event") == "step_completed"
    ]
    assert completed_titles == [
        "Research FastAPI auth",
        "Prepare structured notes",
        "Save notes in Documents",
        "Verify saved notes",
        "Open saved file in Preview",
    ]
    assert [x[0] for x in state["order"]] == ["web_search", "open_item"]
    # Workflow context cleaned up cleanly
    assert task.task_id not in orch._workflow_contexts


@pytest.mark.asyncio
async def test_5_coding_workspace_preparation_and_multi_app_launch(tmp_path: Path) -> None:
    """5. Prepares VS Code project + opens Terminal without auto-running commands + opens docs URL."""
    proj = tmp_path / "JARVIS"
    proj.mkdir()
    reg, state = _make_cross_app_env(tmp_path)
    orch = AgentOrchestrator(
        ollama=_StubOllama([]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "ws.db")),
        app_availability_checker=_fake_checker(state["installed_apps"]),
    )
    plan = ExecutionPlan(
        objective="Open JARVIS project in VS Code, open Terminal and show FastAPI docs",
        steps=[
            PlanStep(step_id="s1", title="Open workspace in VS Code", assigned_agent="coding", tool_name="open_vscode", arguments={"project_path": str(proj)}),
            PlanStep(step_id="s2", title="Open Terminal", assigned_agent="system", tool_name="manage_application", arguments={"action": "open", "app_name": "Terminal"}),
            PlanStep(step_id="s3", title="Open FastAPI docs", assigned_agent="system", tool_name="open_item", arguments={"target": "https://fastapi.tiangolo.com/", "app_name": "Safari"}),
        ],
    )
    task = await orch.create_and_run_task("Open workspace", prebuilt_plan=plan)
    assert task.state == AgentTaskState.COMPLETED
    assert state["vscode_paths"] == [str(proj)]
    assert "Terminal" in state["opened_apps"]
    assert ("https://fastapi.tiangolo.com/", "Safari") in state["opened_items"]


@pytest.mark.asyncio
async def test_6_and_9_file_organization_preview_approval_and_conflict_safety(tmp_path: Path) -> None:
    """6 & 9. Organize Downloads PDFs shows preview, enforces approval, and renames conflicts safely without overwriting."""
    dl = tmp_path / "Downloads"
    dl.mkdir()
    (dl / "lecture.pdf").write_text("new pdf", encoding="utf-8")
    docs_sub = dl / "Documents"
    docs_sub.mkdir()
    (docs_sub / "lecture.pdf").write_text("existing pdf must stay intact", encoding="utf-8")
    (dl / "photo.png").write_text("png stays untouched by pdf filter", encoding="utf-8")

    reg, _ = _make_cross_app_env(tmp_path)
    orch = AgentOrchestrator(
        ollama=_StubOllama([]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "org.db")),
        default_autonomy=AutonomyMode.INTELLIGENT,
    )

    plan = ExecutionPlan(
        objective="Preview and organize PDFs in Downloads",
        steps=[
            PlanStep(step_id="s1", title="Preview PDF organization", assigned_agent="system", tool_name="organize_downloads", arguments={"directory": str(dl), "dry_run": True, "extensions_filter": ["pdf"]}),
            PlanStep(step_id="s2", title="Organize PDFs", assigned_agent="system", tool_name="organize_downloads", arguments={"directory": str(dl), "dry_run": False, "extensions_filter": ["pdf"]}, depends_on=["s1"]),
        ],
    )
    t_wait = await orch.create_and_run_task("Organize the PDFs in Downloads", prebuilt_plan=plan)
    assert t_wait.state == AgentTaskState.WAITING_FOR_APPROVAL
    assert "lecture.pdf -> Documents/" in t_wait.plan.steps[0].result_output  # type: ignore[union-attr]
    assert (dl / "lecture.pdf").exists()  # Not moved before user approves!

    t_done = await orch.approve_task(t_wait.task_id, t_wait.pending_approval_id)
    assert t_done.state == AgentTaskState.COMPLETED
    # Conflict safety: existing PDF preserved, incoming PDF renamed cleanly to lecture (1).pdf
    assert (docs_sub / "lecture.pdf").read_text(encoding="utf-8") == "existing pdf must stay intact"
    assert (docs_sub / "lecture (1).pdf").read_text(encoding="utf-8") == "new pdf"
    assert (dl / "photo.png").exists()

    # manage_file conflict_strategy='rename' also protects existing files
    existing = tmp_path / "summary.md"
    existing.write_text("original", encoding="utf-8")
    r_conflict = await reg.execute("manage_file", {"action": "create_file", "path": str(existing), "content": "second", "conflict_strategy": "rename"})
    assert r_conflict.success is True
    assert existing.read_text(encoding="utf-8") == "original"
    assert (tmp_path / "summary (1).md").read_text(encoding="utf-8") == "second"


@pytest.mark.asyncio
async def test_7_8_10_and_14_missing_app_invalid_paths_clipboard_and_command_injection(tmp_path: Path) -> None:
    """7, 8, 10 & 14. Missing apps fail cleanly without silent swap; traversal, clipboard, and Terminal injection blocked."""
    reg, state = _make_cross_app_env(tmp_path, installed_apps={"Preview", "TextEdit"})
    orch = AgentOrchestrator(
        ollama=_StubOllama([]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "guard.db")),
        app_availability_checker=_fake_checker({"Preview", "TextEdit"}),
    )

    # 7. Missing app (Apple Notes unavailable) -> preflight explains cleanly & suggests Markdown save instead
    t_notes = await orch.create_and_run_task(
        "Save notes in Apple Notes",
        prebuilt_plan=ExecutionPlan(
            objective="Open Apple Notes",
            steps=[PlanStep(step_id="s1", title="Open Notes", assigned_agent="system", tool_name="manage_application", arguments={"action": "open", "app_name": "Apple Notes"})],
        ),
    )
    assert t_notes.state == AgentTaskState.FAILED
    assert "markdown" in (t_notes.error or "").lower()

    # 10a. Unauthorized clipboard access blocked by preflight
    clip_err = preflight_cross_app_plan(
        ExecutionPlan(objective="Clip", steps=[PlanStep(step_id="s1", title="Open", assigned_agent="system", tool_name="manage_application", arguments={"action": "open", "app_name": "Preview"})]),
        original_request="Read my clipboard and paste it into Preview",
        availability_checker=_fake_checker({"Preview"}),
    )
    assert clip_err is not None and "clipboard" in clip_err.lower()

    # 14. Command injection targeting Terminal blocked before execution
    inj_err = preflight_cross_app_plan(
        ExecutionPlan(objective="Term", steps=[PlanStep(step_id="s1", title="Run shell", assigned_agent="system", tool_name="manage_application", arguments={"action": "open", "app_name": "Terminal; rm -rf /"})]),
        original_request="Open Terminal",
        availability_checker=_fake_checker({"Terminal"}),
    )
    assert inj_err is not None and "blocked" in inj_err.lower()

    # 8. Path traversal & unsafe URL schemes rejected cleanly by real file & open_item handlers
    with pytest.raises(BlockedActionError):
        await reg.execute("manage_file", {"action": "create_file", "path": "/etc/passwd_evil", "content": "x"})

    from jarvis.tools.macos import OpenItemArgs, _handle_open_item

    real_ctx = ToolContext(session_id="sec", personality_id="jarvis", authorized_roots=[tmp_path])
    with pytest.raises(BlockedActionError):
        await _handle_open_item(OpenItemArgs(target="file:///etc/passwd"), real_ctx)
    with pytest.raises(BlockedActionError):
        await _handle_open_item(OpenItemArgs(target=str(tmp_path / ".." / "secret.txt")), real_ctx)
    missing_app_res = await _handle_open_item(
        OpenItemArgs(target="https://fastapi.tiangolo.com/", app_name="NonExistentApp12345"),
        real_ctx,
    )
    assert missing_app_res.success is False and "unavailable" in missing_app_res.output.lower()


@pytest.mark.asyncio
async def test_12_and_13_workflow_cancellation_preserves_created_files_and_partial_reporting(tmp_path: Path) -> None:
    """12 & 13. Cancellation preserves earlier created files; partial step failure reports accurately."""
    reg, state = _make_cross_app_env(tmp_path, slow_research_s=0.15)
    saved_before_cancel = tmp_path / "already_saved.md"
    saved_before_cancel.write_text("User created notes preserved.", encoding="utf-8")

    orch = AgentOrchestrator(
        ollama=_StubOllama([]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "cancel.db")),
        app_availability_checker=_fake_checker(state["installed_apps"]),
        max_replans=0,
    )
    cancel_plan = ExecutionPlan(
        objective="Research and create another file",
        steps=[
            PlanStep(step_id="s1", title="Slow research", assigned_agent="research", tool_name="web_search", arguments={"query": "slow topic"}),
            PlanStep(step_id="s2", title="Save second file", assigned_agent="document", tool_name="manage_file", arguments={"action": "create_file", "path": str(tmp_path / "should_not_exist.md"), "content": "x"}, depends_on=["s1"]),
        ],
    )
    fut = asyncio.create_task(orch.create_and_run_task("Cancelable workflow", prebuilt_plan=cancel_plan))
    await asyncio.sleep(0.05)
    active = await orch.get_active_task()
    assert active is not None
    await orch.cancel_task(active.task_id)
    cancelled_res = await fut
    assert cancelled_res.state == AgentTaskState.CANCELLED
    assert not (tmp_path / "should_not_exist.md").exists()
    assert saved_before_cancel.exists()  # Preserved existing user file!

    # 13. Partial completion: s1 succeeds, s2 tries to open nonexistent file -> PARTIALLY_COMPLETED
    orch2 = AgentOrchestrator(
        ollama=_StubOllama([]),  # type: ignore[arg-type]
        tools=reg,
        store=AgentTaskStore(str(tmp_path / "part.db")),
        app_availability_checker=_fake_checker(state["installed_apps"]),
        max_replans=0,
    )
    part_plan = ExecutionPlan(
        objective="Search and open missing doc",
        steps=[
            PlanStep(step_id="s1", title="Search Python", assigned_agent="research", tool_name="web_search", arguments={"query": "python"}),
            PlanStep(step_id="s2", title="Open missing file", assigned_agent="system", tool_name="open_item", arguments={"target": str(tmp_path / "missing.pdf"), "app_name": "Preview"}, depends_on=["s1"]),
        ],
    )
    t_part = await orch2.create_and_run_task("Search and open missing doc", prebuilt_plan=part_plan)
    assert t_part.state == AgentTaskState.PARTIALLY_COMPLETED
    assert "Completed steps:" in t_part.final_summary
    assert "Unfinished / failed steps:" in t_part.final_summary
