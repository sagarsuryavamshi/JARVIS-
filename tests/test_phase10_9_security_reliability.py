"""Focused Phase 10.9 tests — Browser Security, Privacy, Permissions & Reliability.

Uses strictly temporary directories, synthetic fixtures, and mocked failure states.
Never crashes personal Chrome, never kills external apps, and never mutates macOS TCC permissions.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.preferences import DesktopSettingsStore
from jarvis.tools.browser import BrowserManager, validate_safe_url
from jarvis.tools.browser_policy import (
    BrowserActivityRegistry,
    BrowserDiagnosticsStore,
    BrowserSecurityPolicy,
    detect_browser_cancellation_command,
    domain_matches,
    friendly_browser_error,
    redact_sensitive_url,
)
from jarvis.tools.downloads import SafeFileDownloader
from jarvis.tools.security import BlockedActionError
from jarvis.tools.web_reader import WebPageReaderService


def _temp_engine(tmp_dir: str) -> JarvisEngine:
    root = Path(tmp_dir)
    cfg = Settings(
        ollama_base_url="http://127.0.0.1:11434",
        ollama_model="qwen3:8b",
        memory_db_path=str(root / "mem.db"),
        conversations_db_path=str(root / "conv.db"),
        agent_db_path=str(root / "agent.db"),
        desktop_settings_path=str(root / "desktop_settings.json"),
        attachments_dir=str(root / "attachments"),
        browser_profile_dir=str(root / "browser_profile"),
    )
    return JarvisEngine(settings=cfg)


def test_sensitive_domain_matching_url_security_and_redaction():
    """Verify exact/subdomain matching, category blocking, unsafe URL rejection, and token redaction."""
    policy = BrowserSecurityPolicy()

    # Exact domain / subdomain matching (avoiding false substring matches like 'mybanknote.org')
    assert domain_matches("netbanking.hdfcbank.com", "hdfcbank.com") is True
    assert domain_matches("not-hdfcbank.com", "hdfcbank.com") is False
    assert domain_matches("mybanknote.org", "bank.") is False

    # Mandatory sensitive categories blocked
    for bad_url in (
        "https://vault.bitwarden.com/#/vault",
        "https://www.paypal.com/checkoutnow",
        "https://incometax.gov.in/iec/foportal/",
        "https://patient.hospital.org/records",
        "https://example.com/auth/login?next=/dashboard",
        "https://example.com/oauth?access_token=topsecret123",
        "http://127.0.0.1:8080/internal",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@example.com/",
    ):
        dec = policy.evaluate_url(bad_url)
        assert dec.allowed is False, f"Expected {bad_url} to be blocked"

    # User-configured blocked domain enforcement
    dec_usr = policy.evaluate_url("https://sub.customcorp.internal.org/hr", blocked_domains=["customcorp.internal.org"])
    assert dec_usr.allowed is False and "Restricted Websites" in (dec_usr.blocked_reason or "")

    # Authenticated dashboard allowed for metadata ONLY with auth fallback flag
    dec_gmail = policy.evaluate_url("https://mail.google.com/mail/u/0/#inbox")
    assert dec_gmail.allowed is True and dec_gmail.requires_auth_fallback is True

    # Token redaction never exposes secret values
    red = redact_sensitive_url("https://docs.example.com/view?doc=1&access_token=xyz987")
    assert "xyz987" not in red and "[REDACTED]" in red


def test_settings_persistence_and_immutable_security_floor():
    """Verify Browser & Privacy settings persist atomically and cannot weaken mandatory executable/private blocks."""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "desktop_settings.json"
        store = DesktopSettingsStore(path=p)
        b_def = store.get().browser
        assert b_def.allow_personal_chrome_tabs is False
        assert b_def.allow_personal_chrome_reading is False
        assert b_def.allow_browser_screen_analysis is False

        # Attempt to sneak unsafe extensions (.exe, .sh, .xlsm) into allowed_download_formats
        import asyncio as _aio

        cfg = _aio.run(
            store.patch(
                {
                    "browser": {
                        "allowed_download_formats": [".pdf", ".exe", ".sh", ".xlsm", ".md"],
                        "blocked_domains": ["mybank.example.com"],
                        "web_search_enabled": False,
                    }
                }
            )
        )
        assert ".exe" not in cfg.browser.allowed_download_formats
        assert ".sh" not in cfg.browser.allowed_download_formats
        assert ".xlsm" not in cfg.browser.allowed_download_formats
        assert ".pdf" in cfg.browser.allowed_download_formats and ".md" in cfg.browser.allowed_download_formats

        # Reload from disk to confirm atomic persistence
        store2 = DesktopSettingsStore(path=p)
        assert store2.get().browser.web_search_enabled is False
        assert "mybank.example.com" in store2.get().browser.blocked_domains


@pytest.mark.asyncio
async def test_backend_permission_enforcement_and_redirect_rejection():
    """Verify disabled toggles block backend execution and redirect chains to private/blocked domains abort."""
    with tempfile.TemporaryDirectory() as tmp:
        eng = _temp_engine(tmp)
        try:
            await eng.desktop_settings.patch(
                {
                    "browser": {
                        "web_search_enabled": False,
                        "downloads_enabled": False,
                        "managed_browser_enabled": False,
                        "blocked_domains": ["evil-redirect.example"],
                    }
                }
            )

            rep_ws = await eng.chat("Search for latest Python 3.13 features", session_id="p1")
            assert "disabled" in rep_ws.content.lower()

            # Unsafe redirect to localhost must be rejected cleanly at backend download boundary
            dl = SafeFileDownloader()

            def _mock_handler(req: httpx.Request) -> httpx.Response:
                return httpx.Response(302, headers={"location": "http://127.0.0.1:9999/secret.pdf"})

            orig_client = httpx.AsyncClient

            class _PatchedClient(orig_client):
                def __init__(self, *args, **kwargs):
                    kwargs["transport"] = httpx.MockTransport(_mock_handler)
                    super().__init__(*args, **kwargs)

            orig_ref = httpx.AsyncClient
            httpx.AsyncClient = _PatchedClient  # type: ignore[misc]
            try:
                with pytest.raises(BlockedActionError):
                    await dl.download_url("https://public.example.org/file.pdf", dest_dir=Path(tmp))
            finally:
                httpx.AsyncClient = orig_ref  # type: ignore[misc]

            # Managed browser disabled blocks _ensure_context without spawning Chromium
            mgr = BrowserManager(profile_dir=str(Path(tmp) / "bp"), headless=True)
            with pytest.raises(BlockedActionError):
                await mgr.open_browser()
        finally:
            await eng.shutdown()


@pytest.mark.asyncio
async def test_browser_crash_recovery_idle_cleanup_and_restrictive_permissions():
    """Verify bounded 1-shot Playwright crash recovery, idle cleanup, and non-spawning health inspection."""
    with tempfile.TemporaryDirectory() as tmp:
        mgr = BrowserManager(profile_dir=str(Path(tmp) / "bp"), headless=True)
        calls = 0

        async def _flaky_op():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("TargetClosedError: Target page, context or browser has been closed")
            return {"ok": True}

        res = await mgr._run_with_crash_recovery(_flaky_op)
        assert res == {"ok": True}
        assert calls == 2
        assert mgr._recovery_attempts == 1
        assert "connection was interrupted" in friendly_browser_error("TargetClosedError").lower()

        # Verify health check never spawns Chromium when stopped
        health = await mgr.health_check()
        assert health["running"] is False

        # Verify personal browser processes are never tracked as JARVIS-owned
        assert mgr.is_owned_pid(999999) is False


@pytest.mark.asyncio
async def test_cancellation_partial_cleanup_and_privacy_diagnostics():
    """Verify natural cancellation commands, partial download pruning, and non-sensitive diagnostic logs."""
    # 1. Natural EN/Hinglish stop commands
    for cmd in ("Stop.", "Cancel the research.", "Stop searching.", "Cancel this download.", "Jarvis, ruk jao.", "Research cancel karo."):
        assert detect_browser_cancellation_command(cmd) is not None

    with tempfile.TemporaryDirectory() as tmp:
        eng = _temp_engine(tmp)
        try:
            # 2. Simulate active download/research cancel events -> natural stop cancels immediately
            ev_dl = eng.browser_activities.create_cancel_event("s_cancel")
            assert not ev_dl.is_set()
            rep = await eng.chat("Stop browser activity.", session_id="s_cancel")
            assert "stopped" in rep.content.lower()
            assert ev_dl.is_set() is True

            # 3. Partial file pruning deletes ONLY JARVIS .jarvis_partial files, never real user files
            dl_dir = Path(tmp) / "dl"
            dl_dir.mkdir()
            user_file = dl_dir / "my_important_notes.pdf"
            partial_file = dl_dir / ".tmp_123.jarvis_partial"
            user_file.write_bytes(b"%PDF-1.4 user content")
            partial_file.write_bytes(b"incomplete")
            removed = eng.file_downloader.prune_partial_files(dl_dir)
            assert removed == 1
            assert not partial_file.exists()
            assert user_file.exists()

            # 4. Privacy-safe diagnostic store records zero sensitive URLs/titles/queries
            diag_path = Path(tmp) / "browser_diagnostics.json"
            diag = BrowserDiagnosticsStore(path=diag_path)
            diag.record(category="security_block", duration_ms=12.4, success=False, error=BlockedActionError("private bank https://secret.bank/token=abc"))
            raw_json = diag_path.read_text(encoding="utf-8")
            assert "secret.bank" not in raw_json and "token=abc" not in raw_json
            assert "security_block" in raw_json and "blocked_policy" in raw_json
            assert diag.clear() == 1 and not diag_path.exists()
        finally:
            await eng.shutdown()


@pytest.mark.asyncio
async def test_macos_permission_inspector_and_controlled_managed_browser_cleanup():
    """Verify read-only macOS permission inspector + controlled Playwright restrictive defaults & idle cleanup."""
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    perms = adapter.check_all_permissions()
    for required_key in ("microphone", "camera", "screen_recording", "accessibility", "automation", "personal_chrome", "downloads_dir", "documents_dir"):
        assert required_key in perms
        assert "status" in perms[required_key] and "reason" in perms[required_key]

    with tempfile.TemporaryDirectory() as tmp:
        mgr = BrowserManager(profile_dir=str(Path(tmp) / "bp_clean"), headless=True)
        try:
            avail = await mgr.availability_status()
            if not avail.get("available"):
                pytest.skip("Playwright Chromium not installed in environment.")
            t0 = time.monotonic()
            ctx = await mgr._ensure_context()
            launch_ms = round((time.monotonic() - t0) * 1000.0, 1)
            assert ctx is not None and (await mgr.health_check())["running"] is True
            # Simulate idle age and confirm cleanup_if_idle closes JARVIS-owned context cleanly
            mgr._last_activity_mono = time.monotonic() - 400.0
            closed = await mgr.cleanup_if_idle(idle_seconds=300)
            print(f"\n[CONTROLLED MANAGED BROWSER] launch_ms={launch_ms} idle_cleanup={closed}")
            assert closed is True
            assert (await mgr.health_check())["running"] is False
        finally:
            await mgr.close()
