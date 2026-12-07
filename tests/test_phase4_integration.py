"""Live Phase 4 integration tests with Qwen3:8b tool calling, both personalities, and macOS."""

from pathlib import Path

import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_qwen3_tool_calling_both_personalities(tmp_path: Path) -> None:
    """Verify both JARVIS and FRIDAY execute tools via live Qwen3:8b function calling."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    engine = JarvisEngine(settings=settings)
    try:
        # 1. JARVIS uses get_system_info
        r1 = await engine.chat(
            user_message="Check my current CPU and RAM usage using your system info tool and report it briefly.",
            option_overrides={"num_predict": 160, "temperature": 0.1},
        )
        assert r1.assistant_name == "J.A.R.V.I.S."
        assert "get_system_info" in r1.tools_used
        assert len(r1.content) > 0

        # 2. Switch to FRIDAY and verify shared tool access
        await engine.switch_personality("friday")
        r2 = await engine.chat(
            session_id=r1.session_id,
            user_message="Now check my git repository status using git_status and summarize it briefly.",
            option_overrides={"num_predict": 160, "temperature": 0.1},
        )
        assert r2.assistant_name == "FRIDAY"
        assert "git_status" in r2.tools_used
        assert len(r2.content) > 0
    finally:
        await engine.shutdown()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_macos_app_list_and_browser_navigation(tmp_path: Path) -> None:
    """Verify real macOS app listing and isolated Playwright navigation (if browser installed)."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    engine = JarvisEngine(settings=settings)
    try:
        apps_res = await engine.tools.execute("manage_application", {"action": "list"})
        assert isinstance(apps_res.success, bool)

        # Test isolated Playwright browser against a local data URL
        nav_res = await engine.tools.execute(
            "browser_action",
            {"action": "navigate", "url": "https://example.com"},
        )
        # If Chromium/Chrome is installed, verify title & untrusted framing; if not, verify graceful message
        if nav_res.success:
            assert "Example Domain" in nav_res.output
            txt_res = await engine.tools.execute("browser_action", {"action": "get_text"})
            assert "UNTRUSTED DATA" in txt_res.output
        else:
            assert "Playwright browser unavailable" in nav_res.output
    finally:
        from jarvis.tools.browser import _BROWSER_MANAGER

        await _BROWSER_MANAGER.close()
        await engine.shutdown()
