"""Restricted developer tools (VS Code, Git status, allowlisted commands & local servers)."""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel, check_command_safety, validate_path

ALLOWED_DEV_COMMANDS: Dict[str, List[str]] = {
    "pytest": [sys.executable, "-m", "pytest"],
    "python": [sys.executable],
    "git_status": ["git", "status", "--short", "--branch"],
    "git_log": ["git", "log", "-n", "5", "--oneline"],
}


class OpenVSCodeArgs(BaseModel):
    project_path: str = Field(..., min_length=1, max_length=500)


class GitStatusArgs(BaseModel):
    repo_path: Optional[str] = Field(default=None, max_length=500)


class RunDevCommandArgs(BaseModel):
    command: Literal["pytest", "python", "git_status", "git_log"]
    args: List[str] = Field(default_factory=list, max_length=12)
    cwd: Optional[str] = Field(default=None, max_length=500)


class ManageDevServerArgs(BaseModel):
    action: Literal["start", "stop", "list"]
    name: Optional[str] = Field(default="dev-server", max_length=64)
    server_type: Literal["http_server", "uvicorn"] = "http_server"
    cwd: Optional[str] = Field(default=None, max_length=500)
    port: int = Field(default=8080, ge=1024, le=65535)
    app_target: Optional[str] = Field(default="jarvis.main:app", max_length=120)


async def _handle_open_vscode(args: OpenVSCodeArgs, ctx: ToolContext) -> ToolResult:
    resolved = validate_path(args.project_path, authorized_roots=ctx.authorized_roots, must_exist=True)
    res = await asyncio.to_thread(
        subprocess.run,
        ["open", "-a", "Visual Studio Code", str(resolved)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
    return ToolResult(success=True, verified=True, output=f"Opened {resolved} in Visual Studio Code.")


async def _handle_git_status(args: GitStatusArgs, ctx: ToolContext) -> ToolResult:
    repo = validate_path(args.repo_path or str(Path.cwd()), authorized_roots=ctx.authorized_roots, must_exist=True)
    st = await asyncio.to_thread(
        subprocess.run,
        ["git", "-C", str(repo), "status", "--short", "--branch"],
        capture_output=True,
        text=True,
        check=False,
    )
    if st.returncode != 0:
        return ToolResult(success=False, verified=False, output=st.stderr.strip(), error=st.stderr)
    log_res = await asyncio.to_thread(
        subprocess.run,
        ["git", "-C", str(repo), "log", "-n", "3", "--oneline"],
        capture_output=True,
        text=True,
        check=False,
    )
    output = f"Repository: {repo}\n{st.stdout.strip()}\nRecent commits:\n{log_res.stdout.strip()}"
    return ToolResult(success=True, output=output, data={"repo": str(repo), "status": st.stdout.strip()})


async def _handle_run_dev_command(args: RunDevCommandArgs, ctx: ToolContext) -> ToolResult:
    cwd = validate_path(args.cwd or str(Path.cwd()), authorized_roots=ctx.authorized_roots, must_exist=True)

    for arg in args.args:
        check_command_safety(arg)
        if arg in ("-c", "--command") and args.command == "python":
            raise BlockedActionError("Inline `python -c` execution is blocked; run a validated script file instead.")

    base = list(ALLOWED_DEV_COMMANDS[args.command])
    cmd = base + list(args.args)
    res = await asyncio.to_thread(
        subprocess.run,
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=25.0,
        check=False,
    )
    combined = (res.stdout + "\n" + res.stderr).strip()
    if len(combined) > 3000:
        combined = combined[-3000:]
    return ToolResult(
        success=(res.returncode == 0),
        verified=True,
        output=f"Exit code {res.returncode}:\n{combined}",
        data={"returncode": res.returncode},
        error=None if res.returncode == 0 else f"Exited with code {res.returncode}",
    )


async def _handle_manage_dev_server(args: ManageDevServerArgs, ctx: ToolContext) -> ToolResult:
    servers = ctx.server_registry if ctx.server_registry is not None else {}

    if args.action == "list":
        alive = {name: proc.pid for name, proc in servers.items() if proc.poll() is None}
        return ToolResult(success=True, output=f"Running dev servers: {alive or 'none'}", data={"servers": alive})

    name = (args.name or "dev-server").strip()
    if args.action == "stop":
        proc = servers.pop(name, None)
        if proc is None or proc.poll() is not None:
            return ToolResult(success=False, verified=False, output=f"No running server named '{name}'.")
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        return ToolResult(success=True, verified=True, output=f"Stopped dev server '{name}'.")

    if args.action == "start":
        if name in servers and servers[name].poll() is None:
            return ToolResult(success=False, verified=False, output=f"Server '{name}' is already running (PID {servers[name].pid}).")
        cwd = validate_path(args.cwd or str(Path.cwd()), authorized_roots=ctx.authorized_roots, must_exist=True)
        if args.server_type == "http_server":
            cmd = [sys.executable, "-m", "http.server", str(args.port), "--bind", "127.0.0.1"]
        else:
            target = (args.app_target or "jarvis.main:app").strip()
            check_command_safety(target)
            cmd = [sys.executable, "-m", "uvicorn", target, "--host", "127.0.0.1", "--port", str(args.port)]

        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        await asyncio.sleep(0.5)
        if proc.poll() is not None:
            return ToolResult(success=False, verified=False, output=f"Server '{name}' exited immediately with code {proc.returncode}.")
        servers[name] = proc
        return ToolResult(
            success=True,
            verified=True,
            output=f"Started '{name}' on http://127.0.0.1:{args.port} (PID {proc.pid}).",
            data={"name": name, "pid": proc.pid, "port": args.port},
        )

    return ToolResult(success=False, verified=False, output="Unsupported server action.")


def register_developer_tools(registry) -> None:
    """Register restricted developer tools."""
    registry.register(
        ToolDefinition(
            name="open_vscode",
            description=(
                "Open a specific authorized project directory in Visual Studio Code (requires project_path). "
                "To simply launch the Visual Studio Code app without a folder, use manage_application."
            ),
            parameters_model=OpenVSCodeArgs,
            handler=_handle_open_vscode,
            risk_level=RiskLevel.SAFE,
            category="developer",
        )
    )
    registry.register(
        ToolDefinition(
            name="git_status",
            description="Retrieve Git repository branch, status, and recent commits for an authorized directory.",
            parameters_model=GitStatusArgs,
            handler=_handle_git_status,
            risk_level=RiskLevel.SAFE,
            category="developer",
        )
    )
    registry.register(
        ToolDefinition(
            name="run_dev_command",
            description="Run an allowlisted development command (pytest, python script, git_status, git_log) in an authorized directory.",
            parameters_model=RunDevCommandArgs,
            handler=_handle_run_dev_command,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=30.0,
            category="developer",
        )
    )
    registry.register(
        ToolDefinition(
            name="manage_dev_server",
            description="Start, stop, or list local development servers (http_server or uvicorn) bound to 127.0.0.1.",
            parameters_model=ManageDevServerArgs,
            handler=_handle_manage_dev_server,
            risk_level=RiskLevel.SAFE,
            category="developer",
        )
    )
