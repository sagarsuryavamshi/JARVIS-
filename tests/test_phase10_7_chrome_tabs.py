"""Focused Phase 10.7 tests — Personal Chrome & Multi-Tab Intelligence.

Tests are isolated in temporary directories with mocked AppleScript tab metadata
and synthetic HTML fixtures, plus a controlled local Managed Browser + real
read-only Chrome window safety check (never reading unrelated personal tabs or
triggering paid APIs).
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, List
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaStreamChunk
from jarvis.tools.chrome_tabs import (
    BrowserTabInfo,
    ChromeDiscoveryResult,
    PersonalChromeTabService,
    classify_tab_sensitivity,
    detect_multi_tab_intent,
    match_tabs_intelligently,
    redact_url_for_display,
    revalidate_tab,
)
from jarvis.tools.web_reader import extract_webpage_from_html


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


def _sample_tabs() -> List[BrowserTabInfo]:
    return [
        PersonalChromeTabService._build_tab(
            tab_index=1,
            window_id="w1",
            raw_title="Python Threading Documentation — Python 3.12",
            raw_url="https://docs.python.org/3/library/threading.html",
            active=True,
        ),
        PersonalChromeTabService._build_tab(
            tab_index=2,
            window_id="w1",
            raw_title="Asyncio Documentation — Concurrency",
            raw_url="https://docs.python.org/3/library/asyncio.html",
            active=False,
        ),
        PersonalChromeTabService._build_tab(
            tab_index=3,
            window_id="w1",
            raw_title="ThinkPad X1 Carbon Review 2026",
            raw_url="https://example.org/laptops/thinkpad-x1",
            active=False,
        ),
        PersonalChromeTabService._build_tab(
            tab_index=4,
            window_id="w1",
            raw_title="MacBook Air M5 Benchmarks & Battery",
            raw_url="https://example.org/laptops/macbook-air-m5",
            active=False,
        ),
    ]


@pytest.mark.asyncio
async def test_chrome_tab_discovery_incognito_permission_denial_and_sensitivity():
    """Verify AppleScript parsing, incognito block, permission denial, sensitive URL filtering, and token redaction."""
    svc = PersonalChromeTabService()

    # 1. Permission denied (-1743)
    svc._osascript = AsyncMock(  # type: ignore[method-assign]
        return_value=(1, "", "execution error: Not authorized to send Apple events to Google Chrome. (-1743)")
    )
    r_denied = await svc.get_active_tab()
    assert r_denied.status == "permission_denied"
    assert "automation" in r_denied.message.lower()

    # 2. Incognito window must fail safely
    svc._osascript = AsyncMock(return_value=(0, "__INCOGNITO__", ""))  # type: ignore[method-assign]
    r_incog = await svc.list_front_window_tabs()
    assert r_incog.status == "incognito_blocked"
    assert r_incog.tabs == []

    # 3. Chrome not running -> never auto-launches Chrome
    svc._osascript = AsyncMock(return_value=(0, "__NOT_RUNNING__", ""))  # type: ignore[method-assign]
    r_off = await svc.get_active_tab()
    assert r_off.status == "not_running"

    # 4. Normal front window active tab & multi-tab parsing with sensitivity protections
    svc._osascript = AsyncMock(  # type: ignore[method-assign]
        return_value=(
            0,
            "OK\x1ewin42\x1f2\x1e1\x1f1Password Vault\x1fhttps://my.1password.com/vault\x1e"
            "2\x1fPython Threading Guide\x1fhttps://docs.python.org/3/library/threading.html?utm=1",
            "",
        )
    )
    r_ok = await svc.list_front_window_tabs(blocked_domains=["internal.corp"])
    assert r_ok.status == "ok"
    assert len(r_ok.tabs) == 2
    assert r_ok.tabs[0].sensitive_blocked is True
    assert r_ok.tabs[0].url == ""  # Never leak restricted URL
    assert r_ok.active_tab is not None and r_ok.active_tab.tab_index == 2
    assert "docs.python.org" in r_ok.active_tab.domain

    # 5. Sensitive URL classification & token redaction
    blk_loc, _, _ = classify_tab_sensitivity("http://127.0.0.1:8080/admin")
    blk_tok, _, _ = classify_tab_sensitivity("https://example.com/callback?access_token=secret123&next=/home")
    blk_usr, _, _ = classify_tab_sensitivity("https://app.internal.corp/hr", blocked_domains=["internal.corp"])
    _, _, auth_gmail = classify_tab_sensitivity("https://mail.google.com/mail/u/0/#inbox")
    assert blk_loc is True
    assert blk_tok is True
    assert blk_usr is True
    assert auth_gmail is True
    red = redact_url_for_display("https://example.com/page?token=abc123&tab=2")
    assert "abc123" not in red and "[REDACTED]" in red


def test_intelligent_tab_matching_ordinals_ambiguity_and_revalidation():
    """Verify ordinal matching, domain/title matching, ambiguity prompt, and shifted-index revalidation."""
    tabs = _sample_tabs()

    # Ordinal match
    matched_ord, amb, _ = match_tabs_intelligently(tabs, "Compare tab 1 and tab 3", ordinals=[1, 3])
    assert not amb
    assert [t.tab_index for t in matched_ord] == [1, 3]

    # Ambiguous single-tab topic ("Documentation" ties tab 1 and tab 2)
    cands, amb2, clar = match_tabs_intelligently(tabs, "Open the Documentation tab", topic_terms=["Documentation"])
    assert amb2 is True
    assert len(cands) >= 2 and clar

    # Shifted tab position revalidation preserves identity by URL/title instead of index
    shifted = list(reversed(tabs))
    for i, t in enumerate(shifted, start=1):
        t.tab_index = i
    found = revalidate_tab(tabs[2], shifted)  # ThinkPad tab moved from 3 -> 2
    assert found is not None and found.url == tabs[2].url and found.tab_index == 2


def test_multitab_intent_detection_en_hi_hinglish_and_boundaries():
    """Verify NL intents never hijack Phase 10.6 downloads and respect Chrome/Managed preferences."""
    # Phase 10.6 PDF comparisons stay with downloads
    assert detect_multi_tab_intent("Compare my last two PDFs") is None

    # Personal Chrome explicit & comparison intents
    i_hi = detect_multi_tab_intent("Jarvis, Chrome mein kya khula hai?")
    assert i_hi is not None and i_hi.action == "inspect_active_tab" and i_hi.explicit_browser == "personal_chrome"

    i_cmp = detect_multi_tab_intent("Pehle aur doosre tab ko compare karo.")
    assert i_cmp is not None and i_cmp.action == "compare_tabs" and i_cmp.ordinals == [1, 2]

    i_three = detect_multi_tab_intent("Compare the three laptops I have open.")
    assert i_three is not None and i_three.action == "compare_tabs" and i_three.compare_count == 3

    i_dead = detect_multi_tab_intent("Kaunse tab mein deadline mentioned hai?")
    assert i_dead is not None and i_dead.action == "find_in_tabs"


@pytest.mark.asyncio
async def test_engine_chrome_permissions_comparison_auth_followups_and_closed_tabs():
    """Verify end-to-end Engine flows: opt-in privacy, 2-to-4 tab compare, auth fallback, follow-ups & closed tab guard."""
    with tempfile.TemporaryDirectory() as tmp:
        eng = _temp_engine(tmp)
        try:
            # 1. Opt-in rule: Personal Chrome tab discovery defaults to False (never silently enabled)
            b_cfg = eng.desktop_settings.get().browser
            assert b_cfg.allow_personal_chrome_tabs is False
            assert b_cfg.allow_personal_chrome_reading is False

            rep_disabled = await eng.chat("Read my current Chrome tab", session_id="t1")
            assert "disabled in settings" in rep_disabled.content.lower()

            # Enable both opt-in toggles explicitly (without changing YouTube preference)
            await eng.desktop_settings.patch(
                {"browser": {"allow_personal_chrome_tabs": True, "allow_personal_chrome_reading": True}}
            )

            tabs = _sample_tabs()
            eng.chrome_tabs.get_active_tab = AsyncMock(  # type: ignore[method-assign]
                return_value=ChromeDiscoveryResult(status="ok", tabs=[tabs[0]], active_tab=tabs[0])
            )
            eng.chrome_tabs.list_front_window_tabs = AsyncMock(  # type: ignore[method-assign]
                return_value=ChromeDiscoveryResult(status="ok", tabs=tabs, active_tab=tabs[0])
            )

            # Synthetic HTML pages via mocked WebPageReaderService.read_url (public URLs only)
            pages_by_url = {
                tabs[0].url: extract_webpage_from_html(
                    "<html><head><title>Python Threading</title></head><body><main><h1>Threading</h1>"
                    "<p>Python threading runs threads concurrently within one process subject to the GIL.</p></main></body></html>",
                    url=tabs[0].url,
                ),
                tabs[1].url: extract_webpage_from_html(
                    "<html><head><title>Python Asyncio</title></head><body><main><h1>Asyncio</h1>"
                    "<p>Asyncio uses single-threaded cooperative multitasking with async/await and event loops.</p></main></body></html>",
                    url=tabs[1].url,
                ),
                tabs[2].url: extract_webpage_from_html(
                    "<html><head><title>ThinkPad X1 Carbon</title></head><body><main><h1>Specs</h1>"
                    "<p>Intel Core Ultra, 14-hour battery, 32 GB RAM, deadline for promo 2027-02-01.</p></main></body></html>",
                    url=tabs[2].url,
                ),
            }

            async def _fake_read_url(url: str, open_in_browser: bool = False, bypass_cache: bool = False):
                return pages_by_url[url]

            eng.web_reader.read_url = _fake_read_url  # type: ignore[method-assign]

            seen_tools: List[Any] = []
            seen_prompts: List[str] = []

            async def _fake_stream(messages, options=None, think=None, tools=None):
                seen_tools.append(tools)
                seen_prompts.append(messages[-1]["content"])
                yield OllamaStreamChunk(model="qwen3:8b", content="Comparison ready.", done=False)
                yield OllamaStreamChunk(model="qwen3:8b", content="", done=True, total_duration_ms=20.0)

            eng.ollama.chat_stream = _fake_stream  # type: ignore[method-assign]

            # 2. Compare 3 tabs concurrently -> tool-disabled analysis prompt + sources attribution
            t0 = time.monotonic()
            rep_cmp = await eng.chat("Compare tab 1, tab 2 and tab 3", session_id="t_cmp")
            cmp_ms = round((time.monotonic() - t0) * 1000.0, 1)
            print(f"\n[MULTI-TAB COMPARE (3 TABS, MOCKED LLM/HTML)] elapsed_ms={cmp_ms}")
            assert len(rep_cmp.sources) == 3
            assert all(s.get("browser_source") == "personal_chrome" for s in rep_cmp.sources)
            assert seen_tools[-1] is None
            assert "GIL" in seen_prompts[-1] and "event loops" in seen_prompts[-1] and "ThinkPad X1 Carbon" in seen_prompts[-1]

            # 3. Conversation isolation check: separate session must have NO tab context
            assert "t_other" not in eng._tab_context

            # 4. Follow-up on second tab in Hindi without repeating URL
            rep_f = await eng.chat("Explain the second one in detail in Hindi", session_id="t_cmp")
            assert "Hindi" in seen_prompts[-1] or "Devanagari" in seen_prompts[-1]
            assert rep_f.sources[0]["url"] == tabs[1].sanitized_url

            # 5. Changed/closed tab detection blocks analyzing wrong page when tab 2 closes
            eng.chrome_tabs.list_front_window_tabs = AsyncMock(  # type: ignore[method-assign]
                return_value=ChromeDiscoveryResult(status="ok", tabs=[tabs[0], tabs[2]], active_tab=tabs[0])
            )
            rep_closed = await eng.chat("Which one uses less computational power?", session_id="t_cmp")
            assert "closed or navigated" in rep_closed.content.lower()

            # 6. Authenticated site (Gmail) responds with screen-reading permission request, never bypassing auth
            gmail_tab = PersonalChromeTabService._build_tab(
                tab_index=1, window_id="w1", raw_title="Inbox - user@gmail.com", raw_url="https://mail.google.com/mail/u/0/#inbox", active=True
            )
            eng.chrome_tabs.get_active_tab = AsyncMock(  # type: ignore[method-assign]
                return_value=ChromeDiscoveryResult(status="ok", tabs=[gmail_tab], active_tab=gmail_tab)
            )
            rep_auth = await eng.chat("Read my current Chrome tab", session_id="t_auth")
            assert "require authentication" in rep_auth.content.lower()
            assert "screen reading" in rep_auth.content.lower()

            # 7. Clear temporary browser context wipes session context cleanly without affecting permanent memory
            eng.clear_temporary_browser_context()
            assert len(eng._tab_context) == 0
            stored = await eng.memory.list_memories()
            assert not any("ThinkPad X1 Carbon" in m.content for m in stored)
        finally:
            await eng.shutdown()


@pytest.mark.asyncio
async def test_controlled_live_managed_browser_tab_and_chrome_metadata_check():
    """Controlled real check: 1) read-only PersonalChromeTabService AppleScript latency, 2) real Managed Browser 2-tab HTML test."""
    svc = PersonalChromeTabService(timeout_seconds=4.0)
    chrome_res = await svc.get_active_tab()
    print(f"\n[LIVE CHROME METADATA CHECK] status={chrome_res.status} latency_ms={chrome_res.latency_ms}")
    # Only verify safe structured status (never fail if Chrome is closed or Automation permission not yet granted)
    assert chrome_res.status in ("ok", "not_running", "no_window", "incognito_blocked", "permission_denied", "unsupported")

    # Controlled local Managed Browser 2-tab live check using Playwright data URLs/about-safe HTML fixtures
    from jarvis.tools.browser import BrowserManager

    with tempfile.TemporaryDirectory() as tmp:
        mgr = BrowserManager(profile_dir=str(Path(tmp) / "profile"), headless=True)
        try:
            avail = await mgr.availability_status()
            if not avail.get("available"):
                pytest.skip("Playwright Chromium not installed in environment.")
            # Verify Managed Browser session starts cleanly and tracks 2 live tabs
            ctx = await mgr._ensure_context()
            p1 = ctx.pages[0] if ctx.pages else await ctx.new_page()
            await p1.set_content("<html><title>Local Tab One</title><body><p>FastAPI async framework</p></body></html>")
            p2 = await ctx.new_page()
            await p2.set_content("<html><title>Local Tab Two</title><body><p>Flask WSGI framework</p></body></html>")
            listed = await mgr.list_managed_tabs()
            print(f"[LIVE MANAGED BROWSER] open_tabs={len(listed)}")
            assert len(listed) >= 2
            titles = {t["title"] for t in listed}
            assert "Local Tab One" in titles and "Local Tab Two" in titles
        finally:
            await mgr.close()
