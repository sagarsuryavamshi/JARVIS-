"""Isolated Playwright browser automation and macOS web-search tools."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import urllib.parse
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel, frame_untrusted_content

logger = logging.getLogger("jarvis.tools.browser")


class WebSearchArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    open_in_default_browser: bool = True


class BrowserActionArgs(BaseModel):
    action: Literal["navigate", "get_text", "click", "fill", "scroll", "submit_form", "list_tabs", "new_tab", "close_tab"]
    url: Optional[str] = Field(default=None, max_length=2000)
    selector: Optional[str] = Field(default=None, max_length=500)
    text: Optional[str] = Field(default=None, max_length=2000)
    scroll_y: int = Field(default=500, ge=-5000, le=5000)
    tab_index: Optional[int] = Field(default=None, ge=0, le=50)


class IsolatedBrowserManager:
    """Manages an isolated Playwright browser profile (never touches user's personal browser)."""

    def __init__(self, profile_dir: str = "data/browser_profile") -> None:
        self.profile_dir = Path(profile_dir)
        self._playwright = None
        self._context = None
        self._lock = asyncio.Lock()

    async def _ensure_context(self):
        async with self._lock:
            if self._context is not None:
                return self._context
            from playwright.async_api import async_playwright

            self.profile_dir.mkdir(parents=True, exist_ok=True)
            self._playwright = await async_playwright().start()
            try:
                self._context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    headless=False,
                )
            except Exception:
                # Fallback to installed Google Chrome channel with isolated profile if bundled Chromium isn't installed
                self._context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    channel="chrome",
                    headless=False,
                )
            return self._context

    async def close(self) -> None:
        async with self._lock:
            if self._context is not None:
                await self._context.close()
                self._context = None
            if self._playwright is not None:
                await self._playwright.stop()
                self._playwright = None


_BROWSER_MANAGER = IsolatedBrowserManager()


def _validate_http_url(url: str) -> str:
    cleaned = url.strip()
    if not cleaned.startswith(("http://", "https://")):
        raise BlockedActionError("Only http:// and https:// URLs are permitted.")
    return cleaned


async def _handle_web_search(args: WebSearchArgs, ctx: ToolContext) -> ToolResult:
    encoded = urllib.parse.quote_plus(args.query.strip())
    search_url = f"https://duckduckgo.com/?q={encoded}"
    if args.open_in_default_browser:
        res = await asyncio.to_thread(
            subprocess.run,
            ["open", search_url],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output=f"Opened web search for '{args.query}'.", data={"url": search_url})

    return await _handle_browser_action(
        BrowserActionArgs(action="navigate", url=search_url),
        ctx,
    )


async def _handle_browser_action(args: BrowserActionArgs, ctx: ToolContext) -> ToolResult:
    try:
        context = await _BROWSER_MANAGER._ensure_context()
    except Exception as exc:
        return ToolResult(
            success=False,
            verified=False,
            output=(
                f"Playwright browser unavailable ({exc}). "
                "Run `.venv/bin/playwright install chromium` or install Google Chrome."
            ),
            error=str(exc),
        )

    pages = context.pages
    if not pages:
        page = await context.new_page()
    else:
        idx = args.tab_index if (args.tab_index is not None and args.tab_index < len(pages)) else 0
        page = pages[idx]

    if args.action == "list_tabs":
        tabs = [{"index": i, "title": await p.title(), "url": p.url} for i, p in enumerate(context.pages)]
        return ToolResult(success=True, output=f"Open tabs ({len(tabs)}).", data={"tabs": tabs})

    if args.action == "new_tab":
        new_p = await context.new_page()
        if args.url:
            await new_p.goto(_validate_http_url(args.url), wait_until="domcontentloaded", timeout=15000)
        return ToolResult(success=True, output=f"Opened new tab at {new_p.url}.", data={"url": new_p.url})

    if args.action == "close_tab":
        await page.close()
        return ToolResult(success=True, output="Closed browser tab.")

    if args.action == "navigate":
        if not args.url:
            return ToolResult(success=False, verified=False, output="url is required for navigate.")
        safe_url = _validate_http_url(args.url)
        await page.goto(safe_url, wait_until="domcontentloaded", timeout=15000)
        title = await page.title()
        return ToolResult(
            success=True,
            verified=True,
            output=f"Navigated to {page.url} (title: {title}).",
            data={"url": page.url, "title": title},
        )

    if args.action == "get_text":
        raw_text = await page.inner_text("body")
        trimmed = " ".join(raw_text.split())[:4000]
        return ToolResult(
            success=True,
            output=frame_untrusted_content(trimmed, page.url),
            data={"url": page.url},
        )

    if args.action == "scroll":
        await page.mouse.wheel(0, args.scroll_y)
        return ToolResult(success=True, output=f"Scrolled page by {args.scroll_y}px.")

    if args.action == "click":
        if not args.selector:
            return ToolResult(success=False, verified=False, output="selector is required for click.")
        await page.click(args.selector, timeout=8000)
        return ToolResult(success=True, output=f"Clicked '{args.selector}'.")

    if args.action == "fill":
        if not args.selector or args.text is None:
            return ToolResult(success=False, verified=False, output="selector and text are required for fill.")
        await page.fill(args.selector, args.text, timeout=8000)
        return ToolResult(success=True, output=f"Entered text into '{args.selector}'.")

    if args.action == "submit_form":
        if not args.selector:
            return ToolResult(success=False, verified=False, output="selector is required for submit_form.")
        await page.click(args.selector, timeout=8000)
        return ToolResult(success=True, output=f"Submitted form via '{args.selector}'.")

    return ToolResult(success=False, verified=False, output="Unsupported browser action.")


def register_browser_tools(registry) -> None:
    """Register web search and isolated Playwright browser automation tools."""
    registry.register(
        ToolDefinition(
            name="web_search",
            description="Perform a DuckDuckGo web search for keywords or questions. Do NOT use this to open a specific named website like YouTube, Gmail, or GitHub; use open_item for direct websites.",
            parameters_model=WebSearchArgs,
            handler=_handle_web_search,
            risk_level=RiskLevel.SAFE,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="browser_action",
            description="Control an isolated Playwright browser (navigate, get_text, click, fill, scroll, submit_form, list_tabs, new_tab, close_tab).",
            parameters_model=BrowserActionArgs,
            handler=_handle_browser_action,
            risk_evaluator=lambda a: RiskLevel.CONFIRMATION_REQUIRED if a.action == "submit_form" else RiskLevel.SAFE,
            summary_builder=lambda a: f"Submit sensitive form/message via selector '{a.selector}'",
            timeout_seconds=25.0,
            category="browser",
        )
    )
