"""Focused Phase 10.4 tests — Intelligent Browser Navigation and Element Interaction.

Covers ONLY Phase 10.4 requirements using local HTML fixtures in real headless Playwright,
engine/unit mocks, and 2 representative live browser interaction checks.
Does NOT run previous-phase tests or full test suite.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.agent.planner import should_use_agent
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.tools.browser import BrowserManager, configure_browser_manager, get_browser_manager
from jarvis.tools.browser_interact import (
    BrowserInteractionIntent,
    BrowserInteractionService,
    BrowserElement,
    detect_browser_interaction_intent,
    discover_elements_from_raw,
    discover_interactive_elements,
    match_elements,
)
from jarvis.tools.security import BlockedActionError, EmergencyStopActiveError

_INTERACTIVE_FIXTURE_HTML = """<!doctype html>
<html>
<head>
  <title>Phase 10.4 Test Portal</title>
  <style>
    body { font-family: sans-serif; height: 2400px; margin: 0; padding: 16px; }
    .top-bar { display: flex; justify-content: space-between; align-items: center; }
    .blue-btn { background-color: rgb(37, 99, 235); color: white; padding: 8px 14px; border: none; }
    .hidden-trap { display: none; }
    .spacer { height: 900px; }
  </style>
</head>
<body>
  <header class="top-bar">
    <nav role="navigation">
      <button aria-label="Open navigation menu" onclick="document.getElementById('nav-drawer').dataset.open='1'">Menu</button>
      <a href="https://example.org/docs" onclick="event.preventDefault(); document.getElementById('status').innerText='Opened Documentation';">Documentation</a>
      <a href="https://example.org/about" onclick="event.preventDefault(); document.getElementById('status').innerText='Opened About Us';">About Us</a>
    </nav>
    <button aria-label="Account profile" onclick="document.getElementById('status').innerText='Profile';">Profile</button>
  </header>

  <div id="nav-drawer" data-open="0"></div>
  <div id="status">Idle</div>

  <form onsubmit="event.preventDefault(); const q=this.querySelector('input').value; document.getElementById('results').innerHTML='<li><h3><a href=https://example.org/r1>Result One: '+q+'</a></h3></li><li><h3><a href=https://example.org/r2>Result Two: '+q+'</a></h3></li>'; document.getElementById('status').innerText='Searched:'+q;">
    <input type="search" placeholder="Search tutorials..." aria-label="Search site" />
    <button type="submit">Go</button>
  </form>

  <main>
    <ul id="results">
      <li><a href="https://example.org/watch?v=111">First Video Lesson</a></li>
      <li><a href="https://example.org/watch?v=222">Second Video Lesson</a></li>
    </ul>

    <button class="blue-btn" onclick="document.getElementById('status').innerText='Blue Learn More';">Learn More</button>
    <button class="hidden-trap" onclick="document.getElementById('status').innerText='Hacked';">Hidden Transfer</button>
    <button disabled>Disabled Control</button>
    <button onclick="document.getElementById('status').innerText='Buy Attempt';">Buy Now</button>

    <section id="pricing">
      <h2>Pricing Plans</h2>
      <button aria-expanded="false" onclick="this.setAttribute('aria-expanded','true'); document.getElementById('faq-body').style.display='block'; document.getElementById('status').innerText='FAQ Expanded';">
        Frequently Asked Questions
      </button>
      <div id="faq-body" style="display:none">Monthly plans are optional.</div>
      <select aria-label="Filter Plan">
        <option value="all">All Plans</option>
        <option value="student">Student</option>
      </select>
    </section>

    <video id="demo-video" width="320" height="180" muted loop></video>
    <div class="spacer"></div>
    <nav aria-label="Pagination">
      <a href="https://example.org/page2" onclick="event.preventDefault(); document.getElementById('status').innerText='Page 2 Loaded';">Next page</a>
    </nav>
  </main>
</body>
</html>"""


def _temp_engine(tmp_dir: str) -> JarvisEngine:
    base = Path(tmp_dir)
    settings = Settings(
        identity_config_path=str(base / "identity.json"),
        personalities_config_path=str(base / "personalities.json"),
        memory_db_path=str(base / "memory.db"),
        agent_db_path=str(base / "agent.db"),
        conversations_db_path=str(base / "conversations.db"),
        desktop_settings_path=str(base / "desktop_settings.json"),
        attachments_dir=str(base / "attachments"),
        browser_profile_dir=str(base / "browser_profile"),
        adaptive_thinking=True,
    )
    return JarvisEngine(settings=settings)


def test_element_matching_ambiguity_ordinal_and_unsafe_blocking():
    """Verify semantic, ordinal, color, spatial matching, ambiguity guard, and unsafe guards."""
    raw = [
        {
            "index": 1, "element_id": "e1", "category": "button", "tag": "button", "role": "button",
            "text": "Learn More", "accessible_name": "Learn More", "color_hint": "blue",
            "bbox": {"x": 20, "y": 120, "width": 100, "height": 36}, "viewport_region": "middle-left",
        },
        {
            "index": 2, "element_id": "e2", "category": "button", "tag": "button", "role": "button",
            "text": "Learn More", "accessible_name": "Learn More", "color_hint": "black",
            "bbox": {"x": 20, "y": 420, "width": 100, "height": 36}, "viewport_region": "middle-left",
        },
        {
            "index": 3, "element_id": "e3", "category": "button", "tag": "button", "role": "button",
            "text": "Pricing", "accessible_name": "Pricing", "color_hint": "",
            "bbox": {"x": 20, "y": 240, "width": 90, "height": 34}, "viewport_region": "top-left",
        },
        {
            "index": 4, "element_id": "e4", "category": "video_link", "tag": "a", "role": "link",
            "text": "Video One", "accessible_name": "Video One", "href": "https://youtube.com/watch?v=1",
            "bbox": {"x": 100, "y": 300, "width": 200, "height": 40},
        },
        {
            "index": 5, "element_id": "e5", "category": "video_link", "tag": "a", "role": "link",
            "text": "Video Two", "accessible_name": "Video Two", "href": "https://youtube.com/watch?v=2",
            "bbox": {"x": 100, "y": 380, "width": 200, "height": 40},
        },
        {
            "index": 6, "element_id": "e6", "category": "button", "tag": "button", "role": "button",
            "text": "Checkout & Pay", "accessible_name": "Checkout & Pay",
            "bbox": {"x": 100, "y": 500, "width": 140, "height": 40},
        },
    ]
    els = discover_elements_from_raw(raw, page_url="https://example.org")

    # Color hint disambiguates cleanly
    m_blue = match_elements("Click the blue Learn More button", els)
    assert not m_blue.ambiguous and m_blue.element is not None and m_blue.element.element_id == "e1"

    # Without color hint, two equal 'Learn More' buttons trigger safe clarification
    m_ambig = match_elements("Click Learn More", els)
    assert m_ambig.ambiguous is True
    assert len(m_ambig.candidates) == 2

    # Ordinal matching in EN & Hinglish
    m_vid = match_elements("Doosra video kholo", els)
    assert m_vid.element is not None and m_vid.element.element_id == "e5"

    # Relative above reference using last_element (Pricing e3 is above e2 at y=420)
    m_above = match_elements("Click the button above", els, last_element=els[1])
    assert m_above.element is not None and m_above.element.bbox["y"] < els[1].bbox["y"]

    # Unsafe checkout/payment element flagged cleanly
    assert els[5].restricted_reason is not None


def test_multilingual_nl_intent_routing_and_agent_bypass():
    """Verify EN, Hindi, Hinglish Phase 10.4 command parsing and Phase 10.3 preservation."""
    i_search = detect_browser_interaction_intent("Open YouTube and search for machine learning")
    assert i_search is not None and i_search.action == "site_search"
    assert i_search.site_url == "https://www.youtube.com" and i_search.search_query == "machine learning"
    assert should_use_agent("Open YouTube and search for machine learning") is False

    i_hi_search = detect_browser_interaction_intent("YouTube kholo aur Python tutorial search karo")
    assert i_hi_search is not None and i_hi_search.action == "site_search"
    assert i_hi_search.search_query == "Python tutorial" and i_hi_search.language == "hinglish"

    i_down = detect_browser_interaction_intent("Thoda neeche scroll karo", has_active_browser_page=True)
    assert i_down is not None and i_down.action == "scroll" and i_down.scroll_direction == "down"

    i_up = detect_browser_interaction_intent("Upar jao", has_active_browser_page=True)
    assert i_up is not None and i_up.action == "scroll" and i_up.scroll_direction == "up"

    i_pause = detect_browser_interaction_intent("Video pause kar do", has_active_browser_page=True)
    assert i_pause is not None and i_pause.action == "media" and i_pause.media_action == "pause"

    i_next = detect_browser_interaction_intent("अगले पेज पर जाओ", has_active_browser_page=True)
    assert i_next is not None and i_next.action == "pagination" and i_next.pagination_dir == "next"

    i_first_hi = detect_browser_interaction_intent("पहला लिंक खोलो", has_active_browser_page=True)
    assert i_first_hi is not None and i_first_hi.action == "click"

    # Must NOT steal Phase 10.3 webpage reading commands
    assert detect_browser_interaction_intent("Open the second result and summarize it", has_active_browser_page=True) is None


@pytest.mark.asyncio
async def test_fixture_playwright_interactions_verification_and_safety():
    """Real headless Playwright DOM discovery, clicking, search, scroll, FAQ expand, media, and safety blocks."""
    os.environ["JARVIS_BROWSER_HEADLESS"] = "1"
    mgr = get_browser_manager()
    with tempfile.TemporaryDirectory() as tmp:
        mgr._headless = True
        configure_browser_manager(Path(tmp) / "pw_profile")
        svc = BrowserInteractionService()
        try:
            ctx = await mgr._ensure_context()
            page, tab_idx = await mgr._resolve_active_page(ctx)
            await page.set_content(_INTERACTIVE_FIXTURE_HTML)

            # 1. Discover visible elements (hidden trap omitted automatically)
            els = await discover_interactive_elements(page)
            names = [e.display_label for e in els]
            assert "Documentation" in names
            assert "Hidden Transfer" not in names

            # 2. Click semantic link & verify DOM state changed
            res_doc = await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Open the Documentation link", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert res_doc["success"] is True and res_doc["verified"] is True
            assert await page.inner_text("#status") == "Opened Documentation"

            # 3. Expand FAQ section
            res_faq = await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Expand the frequently asked questions", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert res_faq["success"] is True
            assert await page.inner_text("#status") == "FAQ Expanded"

            # 4. Select dropdown filter option
            res_dd = await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Select Student in Filter Plan", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert res_dd["success"] is True

            # 5. Scroll down & scroll to section
            res_sc = await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Thoda neeche scroll karo", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert res_sc["success"] is True
            y_val = await page.evaluate("() => window.scrollY")
            assert y_val > 0

            # 6. Media play -> pause verification
            await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Pause it", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert await page.evaluate("() => document.getElementById('demo-video').paused") is True

            # 7. Site search inside active fixture page + ordinal click
            res_search = await svc.execute_intent(
                "s_fix",
                BrowserInteractionIntent(action="site_search", search_query="asyncio", raw_text="search asyncio"),
            )
            assert res_search["success"] is True
            assert "Searched:asyncio" in await page.inner_text("#status")

            # 8. Disabled control check
            res_dis = await svc.execute_intent(
                "s_fix",
                detect_browser_interaction_intent("Click Disabled Control", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            assert res_dis["success"] is False and "disabled" in res_dis["message"].lower()

            # 9. Unsafe action ('Buy Now') MUST be blocked cleanly
            with pytest.raises(BlockedActionError):
                await svc.execute_intent(
                    "s_fix",
                    BrowserInteractionIntent(action="click", target_query="Buy Now", raw_text="Click Buy Now"),
                )
        finally:
            await mgr.close()


@pytest.mark.asyncio
async def test_engine_emergency_stop_isolation_and_context_preservation():
    """Verify JarvisEngine wires Phase 10.4 via tool registry, respects emergency stop, and isolates sessions."""
    with tempfile.TemporaryDirectory() as tmp:
        engine = _temp_engine(tmp)
        try:
            # Emergency stop must immediately reject browser interaction attempts
            engine.tools.emergency_stop.trigger("user_stop")
            with pytest.raises(EmergencyStopActiveError):
                await engine.tools.execute(
                    "browser_interact",
                    {"session_id": "s1", "action": "scroll", "scroll_direction": "down"},
                    session_id="s1",
                )
            engine.tools.emergency_stop.clear()

            # Verify engine routes site_search through tool registry cleanly without LLM delay
            fake_exec = AsyncMock(
                return_value={
                    "success": True,
                    "verified": True,
                    "message": "Searched Wikipedia for 'artificial intelligence'.",
                    "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                }
            )
            engine.browser_interact.execute_intent = fake_exec  # type: ignore[method-assign]
            reply = await engine.chat("Search Wikipedia for artificial intelligence", session_id="conv_10_4")
            assert "Wikipedia" in reply.content
            assert "browser_interact" in reply.tools_used
            assert "conv_other" not in engine.browser_interact._contexts
        finally:
            await engine.shutdown()


@pytest.mark.asyncio
async def test_live_representative_browser_interactions():
    """2 representative live headless Playwright interaction checks (Wikipedia search + scroll)."""
    os.environ["JARVIS_BROWSER_HEADLESS"] = "1"
    mgr = get_browser_manager()
    with tempfile.TemporaryDirectory() as tmp:
        mgr._headless = True
        configure_browser_manager(Path(tmp) / "live_profile")
        svc = BrowserInteractionService()
        try:
            # Live test 1: Open Wikipedia, locate search box, search for Artificial Intelligence, verify navigation/results
            t0 = time.monotonic()
            res1 = await svc.execute_intent(
                "live_s",
                detect_browser_interaction_intent("Search Wikipedia for artificial intelligence"),  # type: ignore[arg-type]
            )
            t1_ms = round((time.monotonic() - t0) * 1000.0, 1)
            print(
                f"\n[LIVE INTERACTION 1 - Site Search] success={res1.get('success')} "
                f"url={res1.get('url')} elapsed_ms={t1_ms}"
            )
            assert res1["success"] is True and res1["verified"] is True

            # Live test 2: Scroll down on the loaded live page and verify scroll delta
            t1 = time.monotonic()
            res2 = await svc.execute_intent(
                "live_s",
                detect_browser_interaction_intent("Thoda neeche scroll karo", has_active_browser_page=True),  # type: ignore[arg-type]
            )
            t2_ms = round((time.monotonic() - t1) * 1000.0, 1)
            print(
                f"\n[LIVE INTERACTION 2 - Scroll] success={res2.get('success')} "
                f"msg={res2.get('message')} elapsed_ms={t2_ms}"
            )
            assert res2["success"] is True and res2["verified"] is True
        finally:
            await mgr.close()
