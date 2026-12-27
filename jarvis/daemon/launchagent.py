"""User-level macOS LaunchAgent management for always-ready background operation."""

from __future__ import annotations

import os
import platform as _platform
import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

LAUNCH_AGENT_LABEL = "com.jarvis.assistant"


def get_plist_path() -> Path:
    """Return the user-level LaunchAgent plist path."""
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"


def build_plist_dict(
    project_dir: Optional[Path] = None,
    python_executable: Optional[str] = None,
    run_at_load: bool = True,
) -> Dict[str, Any]:
    """Build the LaunchAgent plist dictionary for running the assistant in standby."""
    root = (project_dir or Path.cwd()).resolve()
    py_exec = python_executable or sys.executable
    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    return {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": [py_exec, "-m", "jarvis.daemon.service"],
        "WorkingDirectory": str(root),
        "RunAtLoad": run_at_load,
        "KeepAlive": {"SuccessfulExit": False},
        "StandardOutPath": str(log_dir / "daemon.stdout.log"),
        "StandardErrorPath": str(log_dir / "daemon.stderr.log"),
        "EnvironmentVariables": {
            "PATH": os.environ.get("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"),
        },
    }


def install_launch_agent(
    project_dir: Optional[Path] = None,
    python_executable: Optional[str] = None,
    run_at_load: bool = True,
) -> Path:
    """Write the user-level LaunchAgent plist to ~/Library/LaunchAgents/."""
    plist_file = get_plist_path()
    plist_file.parent.mkdir(parents=True, exist_ok=True)
    data = build_plist_dict(
        project_dir=project_dir,
        python_executable=python_executable,
        run_at_load=run_at_load,
    )
    with open(plist_file, "wb") as handle:
        plistlib.dump(data, handle)
    return plist_file


def uninstall_launch_agent() -> bool:
    """Unload (if loaded) and remove the LaunchAgent plist."""
    plist_file = get_plist_path()
    if plist_file.exists():
        launchctl_stop()
        plist_file.unlink()
        return True
    return False


def _run_launchctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["launchctl", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def launchctl_start() -> str:
    """Load and start the LaunchAgent."""
    if _platform.system() != "Darwin":
        return "LaunchAgent management is supported on macOS only."
    plist_file = get_plist_path()
    if not plist_file.exists():
        install_launch_agent()
    uid = os.getuid()
    res = _run_launchctl("bootstrap", f"gui/{uid}", str(plist_file))
    if res.returncode != 0 and "already bootstrapped" not in res.stderr.lower():
        # Fallback for older macOS launchctl syntax
        res = _run_launchctl("load", str(plist_file))
    return (res.stdout or res.stderr).strip() or "Started"


def launchctl_stop() -> str:
    """Stop and unload the LaunchAgent."""
    if _platform.system() != "Darwin":
        return "LaunchAgent management is supported on macOS only."
    plist_file = get_plist_path()
    uid = os.getuid()
    res = _run_launchctl("bootout", f"gui/{uid}/{LAUNCH_AGENT_LABEL}")
    if res.returncode != 0 and plist_file.exists():
        res = _run_launchctl("unload", str(plist_file))
    return (res.stdout or res.stderr).strip() or "Stopped"


def launchctl_restart() -> str:
    """Restart the LaunchAgent."""
    launchctl_stop()
    return launchctl_start()


def launchctl_status() -> Dict[str, Any]:
    """Return LaunchAgent installation and running status."""
    if _platform.system() != "Darwin":
        return {
            "label": LAUNCH_AGENT_LABEL,
            "supported": False,
            "installed": False,
            "plist_path": str(get_plist_path()),
            "running": False,
        }
    plist_file = get_plist_path()
    uid = os.getuid()
    res = _run_launchctl("print", f"gui/{uid}/{LAUNCH_AGENT_LABEL}")
    running = res.returncode == 0
    return {
        "label": LAUNCH_AGENT_LABEL,
        "installed": plist_file.is_file(),
        "plist_path": str(plist_file),
        "running": running,
    }
