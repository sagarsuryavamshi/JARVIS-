"""Tests for universal macOS app discovery, resolution, and verified launching."""

from __future__ import annotations

import platform
from pathlib import Path
from unittest.mock import patch

import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine, extract_app_launch_request
from jarvis.tools.macos import InstalledApp, resolve_macos_app, suggest_macos_apps


def test_extract_app_launch_request_cases() -> None:
    assert extract_app_launch_request("open the app store for me.") == ("app store", False, "open")
    assert extract_app_launch_request("open the notes app.") == ("notes", True, "open")
    assert extract_app_launch_request("Open Safari for me.") == ("Safari", False, "open")
    assert extract_app_launch_request("I said to open system settings") == ("system settings", False, "open")
    assert extract_app_launch_request("I meant open google chrome.") == ("google chrome", False, "open")
    assert extract_app_launch_request("switch to Visual Studio Code") == ("Visual Studio Code", False, "switch")

    # Non-app / multi-step / URL / path requests must NOT be hijacked
    assert extract_app_launch_request("open camera") is None
    assert extract_app_launch_request("open youtube.com") is None
    assert extract_app_launch_request("open ~/Downloads/report.pdf") is None
    assert extract_app_launch_request("open vscode in ~/Developer/JARVIS") is None
    assert extract_app_launch_request("open safari and search for python") is None
    assert extract_app_launch_request("open a web app") is None
    assert extract_app_launch_request("what is the weather today?") is None


@pytest.mark.skipif(platform.system() != "Darwin", reason="macOS app bundle test")
def test_resolve_macos_apps_on_this_machine() -> None:
    assert resolve_macos_app("Safari") is not None
    notes = resolve_macos_app("notes app")
    assert notes is not None and notes.name == "Notes"

    store = resolve_macos_app("app store")
    assert store is not None and store.name == "App Store"

    settings = resolve_macos_app("system settings")
    assert settings is not None and settings.name == "System Settings"
    assert settings.bundle_id == "com.apple.systempreferences"

    finder = resolve_macos_app("Finder")
    assert finder is not None and finder.name == "Finder"

    # Voice typo tolerance when explicitly marked as an app
    typo_notes = resolve_macos_app("nodes", explicit_app_hint=True)
    assert typo_notes is not None and typo_notes.name == "Notes"

    if (Path("/Applications/Visual Studio Code.app")).is_dir():
        vscode = resolve_macos_app("vs code")
        assert vscode is not None and vscode.name == "Visual Studio Code"


@pytest.mark.asyncio
async def test_manage_application_launch_and_verification(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    engine = JarvisEngine(settings)

    fake_app = InstalledApp(
        name="App Store",
        path=Path("/System/Applications/App Store.app"),
        bundle_id="com.apple.AppStore",
        priority=10,
    )

    class _ProcRes:
        def __init__(self, code: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = code
            self.stdout = stdout
            self.stderr = stderr

    try:
        with (
            patch("jarvis.tools.macos.resolve_macos_app", return_value=fake_app),
            patch("jarvis.tools.macos._run_exec", return_value=_ProcRes(0)) as mock_exec,
            patch("jarvis.tools.macos._is_app_running_native", return_value=True),
        ):
            res = await engine.tools.execute("manage_application", {"action": "open", "app_name": "app store"})
            assert res.success is True
            assert res.verified is True
            assert res.data["bundle_id"] == "com.apple.AppStore"
            mock_exec.assert_called_once_with(["open", "/System/Applications/App Store.app"])

        # Missing app reports failure honestly with suggestions instead of pretending
        with (
            patch("jarvis.tools.macos.resolve_macos_app", return_value=None),
            patch("jarvis.tools.macos._run_exec", return_value=_ProcRes(1, stderr="Unable to find application")),
            patch("jarvis.tools.macos.suggest_macos_apps", return_value=["Notes"]),
        ):
            bad = await engine.tools.execute("manage_application", {"action": "open", "app_name": "NoSuchAppXYZ"})
            assert bad.success is False
            assert bad.verified is False
            assert "Did you mean: Notes?" in bad.output
    finally:
        await engine.shutdown()


@pytest.mark.asyncio
async def test_engine_direct_app_launch_never_hallucinates(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    engine = JarvisEngine(settings)

    fake_notes = InstalledApp(
        name="Notes",
        path=Path("/System/Applications/Notes.app"),
        bundle_id="com.apple.Notes",
        priority=10,
    )

    class _ProcRes:
        def __init__(self, code: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = code
            self.stdout = stdout
            self.stderr = stderr

    try:
        with (
            patch("jarvis.core.engine.resolve_macos_app", return_value=fake_notes),
            patch("jarvis.tools.macos.resolve_macos_app", return_value=fake_notes),
            patch("jarvis.tools.macos._run_exec", return_value=_ProcRes(0)),
            patch("jarvis.tools.macos._is_app_running_native", return_value=True),
        ):
            chunks = []
            tools_used = []
            async for ev in engine.chat_stream("open the notes app.", session_id="app-test", temporary=True):
                if ev.content:
                    chunks.append(ev.content)
                if ev.tools_used:
                    tools_used.extend(ev.tools_used)

            reply = "".join(chunks)
            assert "Notes is open" in reply
            assert tools_used == ["manage_application"]

            # Non-streaming path also executes & verifies rather than relying on LLM whim
            reply_obj = await engine.chat("open the notes app.", session_id="app-test-2")
            assert "Notes is open" in reply_obj.content
            assert reply_obj.tools_used == ["manage_application"]

        # When explicit app is not installed on disk, do not fabricate opening
        with (
            patch("jarvis.core.engine.resolve_macos_app", return_value=None),
            patch("jarvis.core.engine.suggest_macos_apps", return_value=[]),
        ):
            chunks2 = []
            async for ev in engine.chat_stream("open the FakeMissingThing app", session_id="app-test-3", temporary=True):
                if ev.content:
                    chunks2.append(ev.content)
            assert "couldn't find" in "".join(chunks2).lower()
    finally:
        await engine.shutdown()
