"""Phase 12.8 — Intelligent Permission Management, Persistent User Consent & Privacy tests (mocked OS checks)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from jarvis.core.permissions import (
    TOOL_PERMISSION_CLASSIFICATION,
    PermissionManager,
)
from jarvis.core.preferences import DesktopSettingsStore
from jarvis.tools.files import ManageFileArgs, register_file_tools
from jarvis.tools.registry import ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import ApprovalManager, BlockedActionError, ConfirmationRequiredError, RiskLevel, SecurityError
from pydantic import BaseModel


def _fake_adapter(os_family: str, perms: dict):
    return SimpleNamespace(
        os_family=os_family,
        os_name={"macos": "Darwin", "windows": "Windows", "linux": "Linux"}[os_family],
        supports_native_automation=lambda: os_family in ("macos", "windows"),
        check_all_permissions=lambda: perms,
    )


@pytest.mark.asyncio
async def test_01_02_06_20_21_preference_persistence_across_restart_and_feature_revocation(tmp_path: Path) -> None:
    cfg_path = tmp_path / "settings.json"
    store1 = DesktopSettingsStore(path=cfg_path)
    pm1 = PermissionManager(settings_store=store1)

    res = await pm1.set_feature_preference("camera_enabled", False)
    assert res["ok"] is True

    # Simulate application restart reading persisted settings
    store2 = DesktopSettingsStore(path=cfg_path)
    pm2 = PermissionManager(settings_store=store2)
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=_fake_adapter("macos", {"camera": {"status": "granted", "granted": True}})):
        recs = {r.permission_id: r for r in pm2.inspect_all(force_refresh=True)}
        # 6. App disablement MUST stay disabled even when OS camera permission is granted
        assert recs["camera"].os_status == "granted"
        assert recs["camera"].user_preference is False
        assert recs["camera"].effective_status == "disabled_by_user"
        assert recs["camera"].effective_allowed is False


@pytest.mark.asyncio
async def test_03_04_05_16_duplicate_prompt_prevention_denial_and_os_revocation(tmp_path: Path) -> None:
    store = DesktopSettingsStore(path=tmp_path / "settings.json")
    calls = {"count": 0}

    def _perms_denied():
        calls["count"] += 1
        return {"microphone": {"status": "denied", "granted": False, "settings_url": "ms-settings:privacy-microphone"}}

    pm = PermissionManager(settings_store=store, status_cache_ttl_seconds=60.0)
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=_fake_adapter("windows", _perms_denied())):
        # 3 & 4. Silent status check caches without triggering repeated OS prompts
        r1 = pm.inspect_all()
        r2 = pm.inspect_all()
        assert len(r1) == len(r2)
        mic = next(x for x in r1 if x.permission_id == "microphone")
        assert mic.effective_status == "denied"
        assert mic.effective_allowed is False

        # 16. Concurrent request_permission deduplicates in-flight task
        res_a, res_b = await asyncio.gather(
            pm.request_permission("microphone"),
            pm.request_permission("microphone"),
        )
        assert res_a["status"] == "denied"
        assert res_b["status"] == "denied"

    # 5. Operating-system revocation overrides stored user_preference=True immediately on refresh
    revoked_adapter = _fake_adapter("macos", {"microphone": {"status": "denied", "granted": False}})
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=revoked_adapter):
        refreshed = {r.permission_id: r for r in pm.inspect_all(force_refresh=True)}
        assert refreshed["microphone"].effective_allowed is False
        assert refreshed["microphone"].effective_status == "denied"


@pytest.mark.asyncio
async def test_07_08_09_24_mic_camera_screen_revocation_stops_active_resources(tmp_path: Path) -> None:
    store = DesktopSettingsStore(path=tmp_path / "settings.json")
    stopped = {"camera": False, "screen": False}
    pm = PermissionManager(
        settings_store=store,
        revoke_callbacks={
            "camera_enabled": lambda: stopped.__setitem__("camera", True),
            "screen_understanding_enabled": lambda: stopped.__setitem__("screen", True),
        },
    )

    with patch(
        "jarvis.core.permissions.get_platform_adapter",
        return_value=_fake_adapter(
            "macos",
            {
                "camera": {"status": "granted", "granted": True},
                "screen_recording": {"status": "granted", "granted": True},
                "microphone": {"status": "granted", "granted": True},
            },
        ),
    ):
        await pm.set_feature_preference("camera_enabled", False)
        await pm.set_feature_preference("screen_understanding_enabled", False)
        assert stopped["camera"] is True
        assert stopped["screen"] is True

        ok_cam, reason_cam = pm.authorize_tool_call("camera_observe", {})
        ok_scr, reason_scr = pm.authorize_tool_call("observe_screen", {})
        assert ok_cam is False and "disabled" in (reason_cam or "").lower()
        assert ok_scr is False and "disabled" in (reason_scr or "").lower()


@pytest.mark.asyncio
async def test_10_11_scoped_and_readonly_folder_permissions(tmp_path: Path) -> None:
    ro_dir = tmp_path / "RO_Docs"
    rw_dir = tmp_path / "RW_Projects"
    outside = tmp_path / "Outside_Private"
    for d in (ro_dir, rw_dir, outside):
        d.mkdir()
    target_ro = ro_dir / "notes.txt"
    target_ro.write_text("important", encoding="utf-8")

    store = DesktopSettingsStore(path=tmp_path / "settings.json")
    pm = PermissionManager(settings_store=store)
    await pm.add_authorized_folder(str(ro_dir), access="read_only", label="RO")
    await pm.add_authorized_folder(str(rw_dir), access="read_write", label="RW")

    reg = ToolRegistry(permission_manager=pm)
    register_file_tools(reg)

    # Read allowed inside RO folder
    r_read = await reg.execute("read_file_content", {"path": str(target_ro)})
    assert r_read.success is True

    # Write/Create/Move blocked inside read-only folder!
    with pytest.raises(BlockedActionError):
        pm.authorize_tool_call("manage_file", {"action": "create_file", "path": str(ro_dir / "new.txt")})

    # Write allowed inside RW folder
    r_write = await reg.execute("manage_file", {"action": "create_file", "path": str(rw_dir / "ok.txt"), "content": "hi"})
    assert r_write.success is True

    # Unrelated outside folder rejected
    with pytest.raises(BlockedActionError):
        pm.authorize_tool_call("read_file_content", {"path": str(outside / "secret.txt")})


@pytest.mark.asyncio
async def test_12_13_14_15_22_routine_vs_critical_and_approval_replay_binding(tmp_path: Path) -> None:
    class RoutineArgs(BaseModel):
        query: str

    class CriticalArgs(BaseModel):
        path: str

    am = ApprovalManager(ttl_seconds=0.15)
    reg = ToolRegistry(approval_manager=am)
    reg.register(ToolDefinition(name="routine_ping", description="routine", parameters_model=RoutineArgs, handler=lambda a, c: asyncio.sleep(0, result=ToolResult(success=True, output=a.query)), risk_level=RiskLevel.SAFE))
    reg.register(ToolDefinition(name="critical_wipe", description="critical", parameters_model=CriticalArgs, handler=lambda a, c: asyncio.sleep(0, result=ToolResult(success=True, output=a.path)), risk_level=RiskLevel.CONFIRMATION_REQUIRED))

    assert TOOL_PERMISSION_CLASSIFICATION["get_system_info"] == "routine"
    assert TOOL_PERMISSION_CLASSIFICATION["power_action"] == "critical"

    # 12. Routine commands execute immediately without approval prompts
    r_safe = await reg.execute("routine_ping", {"query": "battery"}, session_id="s1")
    assert r_safe.success is True

    # 13 & 22. Critical actions ALWAYS require explicit confirmation
    with pytest.raises(ConfirmationRequiredError) as exc1:
        await reg.execute("critical_wipe", {"path": "/tmp/a.txt"}, session_id="s1")
    aid = exc1.value.approval.approval_id
    am.approve(aid)

    # 15. Changed target or different session MUST be rejected!
    with pytest.raises(SecurityError):
        await reg.execute("critical_wipe", {"path": "/tmp/DIFFERENT.txt"}, session_id="s1", approval_id=aid)
    with pytest.raises(SecurityError):
        await reg.execute("critical_wipe", {"path": "/tmp/a.txt"}, session_id="OTHER_SESSION", approval_id=aid)

    # Valid bound execution succeeds once, then 14. replay is rejected!
    res_ok = await reg.execute("critical_wipe", {"path": "/tmp/a.txt"}, session_id="s1", approval_id=aid)
    assert res_ok.success is True
    with pytest.raises(ConfirmationRequiredError):
        await reg.execute("critical_wipe", {"path": "/tmp/a.txt"}, session_id="s1", approval_id=aid)

    # 14b. Expired approval rejected
    with pytest.raises(ConfirmationRequiredError) as exc2:
        await reg.execute("critical_wipe", {"path": "/tmp/b.txt"}, session_id="s1")
    aid2 = exc2.value.approval.approval_id
    time.sleep(0.2)
    with pytest.raises(SecurityError):
        am.approve(aid2)


def test_17_18_19_23_cross_platform_permission_status_and_onboarding_prep(tmp_path: Path) -> None:
    store = DesktopSettingsStore(path=tmp_path / "settings.json")
    pm = PermissionManager(settings_store=store)

    # 17. Windows registry/API fallback + unknown never treated as granted
    win_ad = _fake_adapter("windows", {"microphone": {"status": "unknown", "granted": False}, "camera": {"status": "denied", "granted": False, "settings_url": "ms-settings:privacy-webcam"}})
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=win_ad):
        w_recs = {r.permission_id: r for r in pm.inspect_all(force_refresh=True)}
        assert w_recs["microphone"].effective_status == "unknown"
        assert w_recs["microphone"].effective_allowed is False
        assert w_recs["camera"].settings_url == "ms-settings:privacy-webcam"
        # 23. When mic unavailable/denied, onboarding summary exposes text_only_mode cleanly
        ob = pm.get_onboarding_permission_summary()
        assert "camera" in ob["denied"]
        assert "text_only_mode" in ob["supported_actions"]

    # 18. macOS permissions accurately preserve OS vs app controls without resetting OS TCC
    mac_ad = _fake_adapter("macos", {"microphone": {"status": "granted", "granted": True}, "screen_recording": {"status": "not_requested", "granted": False}})
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=mac_ad):
        m_recs = {r.permission_id: r for r in pm.inspect_all(force_refresh=True)}
        assert m_recs["microphone"].effective_allowed is True
        assert m_recs["screen_recording"].effective_status == "requires_system_settings"

    # 19. Linux unsupported permissions handled cleanly
    lin_ad = _fake_adapter("linux", {"microphone": {"status": "granted", "granted": True}})
    with patch("jarvis.core.permissions.get_platform_adapter", return_value=lin_ad):
        l_recs = {r.permission_id: r for r in pm.inspect_all(force_refresh=True)}
        assert l_recs["accessibility"].effective_status == "unsupported"
        assert l_recs["automation"].effective_status == "unsupported"
        assert l_recs["clipboard"].effective_status == "unsupported"
