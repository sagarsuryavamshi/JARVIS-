"""Isolated asynchronous Playwright browser service and deterministic NLU routing (Phase 10.1)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from jarvis.platform.paths import resolve_app_paths
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel, frame_untrusted_content

logger = logging.getLogger("jarvis.tools.browser")

_KNOWN_SITE_URLS: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "google": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "wikipedia": "https://www.wikipedia.org",
    "wiki": "https://www.wikipedia.org",
    "reddit": "https://www.reddit.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "linkedin": "https://www.linkedin.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "instagram": "https://www.instagram.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
    "duckduckgo": "https://duckduckgo.com",
    "google maps": "https://maps.google.com",
    "maps": "https://maps.google.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "google docs": "https://docs.google.com",
    "google calendar": "https://calendar.google.com",
    "hacker news": "https://news.ycombinator.com",
}

_DESKTOP_BROWSER_APP_NAMES = frozenset(
    {
        "chrome",
        "google chrome",
        "safari",
        "firefox",
        "arc",
        "brave",
        "brave browser",
        "microsoft edge",
        "edge",
        "opera",
        "vivaldi",
        "tor browser",
    }
)

_BLOCKED_URL_SCHEMES = frozenset(
    {
        "javascript",
        "data",
        "vbscript",
        "file",
        "chrome",
        "chrome-extension",
        "edge",
        "about",
        "ftp",
        "ws",
        "wss",
        "mailto",
        "tel",
        "blob",
    }
)

_DOMAIN_RE = re.compile(
    r"^(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+[a-zA-Z]{2,24}(?::\d{1,5})?(?:/[^\s]*)?$"
)
_EXPLICIT_SCHEME_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*):")
_WAKE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|ok(?:ay)?|hi|hello)\s+)?(?:jarvis|friday)\b[\s,:\-]*",
    re.IGNORECASE,
)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|kindly\s+|go\s+ahead\s+and\s+|zara\s+|ek\s+)",
    re.IGNORECASE,
)


class WebSearchArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    mode: Literal["quick", "standard", "detailed"] = "standard"
    open_in_default_browser: bool = False


class WebPageReadArgs(BaseModel):
    url: Optional[str] = Field(default=None, max_length=2000)
    tab_index: Optional[int] = Field(default=None, ge=0, le=50)
    open_in_browser: bool = False


class PersonalYouTubeArgs(BaseModel):
    session_id: str = Field(default="default", max_length=120)
    action: Literal[
        "open_youtube",
        "search_only",
        "search_and_play",
        "play_result",
        "pause",
        "play",
        "next_video",
        "previous_video",
        "fullscreen",
        "mute_video",
        "seek_forward",
        "seek_backward",
        "scroll",
    ]
    query: str = Field(default="", max_length=300)
    result_index: Optional[int] = Field(default=None, ge=0, le=20)
    scroll_direction: Optional[Literal["up", "down", "top", "bottom"]] = None
    raw_text: str = Field(default="", max_length=300)


class BrowserInteractArgs(BaseModel):
    session_id: str = Field(default="default", max_length=120)
    action: Literal[
        "click",
        "hover",
        "scroll",
        "scroll_to_section",
        "expand",
        "collapse",
        "open_menu",
        "select_option",
        "pagination",
        "site_search",
        "media",
        "visual_interact",
    ]
    target_query: str = Field(default="", max_length=300)
    site_name: Optional[str] = Field(default=None, max_length=80)
    site_url: Optional[str] = Field(default=None, max_length=1000)
    search_query: Optional[str] = Field(default=None, max_length=300)
    scroll_direction: Optional[Literal["up", "down", "top", "bottom"]] = None
    media_action: Optional[Literal["play", "pause", "toggle", "mute", "unmute"]] = None
    pagination_dir: Optional[Literal["next", "previous"]] = None
    option_text: Optional[str] = Field(default=None, max_length=200)
    open_in_new_tab: bool = False
    raw_text: str = Field(default="", max_length=300)




class BrowserActionArgs(BaseModel):
    action: Literal[
        "open_browser",
        "navigate",
        "new_tab",
        "list_tabs",
        "switch_tab",
        "close_tab",
        "refresh",
        "back",
        "forward",
        "get_url",
        "get_title",
        "get_page_info",
        "get_status",
        "get_text",
        "click",
        "fill",
        "scroll",
        "submit_form",
    ]
    url: Optional[str] = Field(default=None, max_length=2000)
    selector: Optional[str] = Field(default=None, max_length=500)
    text: Optional[str] = Field(default=None, max_length=2000)
    scroll_y: int = Field(default=500, ge=-5000, le=5000)
    tab_index: Optional[int] = Field(default=None, ge=0, le=50)
    direction: Optional[Literal["next", "previous", "prev", "first", "last"]] = None
    query: Optional[str] = Field(default=None, max_length=200)


def validate_safe_url(raw_url: str) -> str:
    """Validate and normalize a navigation URL, allowing ONLY http:// and https://."""
    cleaned = raw_url.strip()
    if not cleaned:
        raise BlockedActionError("URL cannot be empty.")
    if any(ch.isspace() for ch in cleaned):
        raise BlockedActionError("Malformed URL containing whitespace.")

    scheme_match = _EXPLICIT_SCHEME_RE.match(cleaned)
    if scheme_match:
        scheme = scheme_match.group(1).lower()
        if scheme not in ("http", "https"):
            raise BlockedActionError(
                f"Blocked unsupported URL scheme '{scheme}:'. Only http:// and https:// URLs are permitted."
            )
    elif cleaned.lower().startswith("//"):
        cleaned = f"https:{cleaned}"
    elif _DOMAIN_RE.match(cleaned) or cleaned.lower().startswith("www."):
        cleaned = f"https://{cleaned}"
    else:
        key = cleaned.lower().rstrip("/")
        if key in _KNOWN_SITE_URLS:
            cleaned = _KNOWN_SITE_URLS[key]
        else:
            raise BlockedActionError("Only http:// and https:// URLs are permitted.")

    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        raise BlockedActionError("Invalid web URL; a valid http:// or https:// host is required.")
    if parsed.username or parsed.password:
        raise BlockedActionError("URLs containing embedded credentials are blocked.")
    return cleaned


class BrowserManager:
    """Persistent, crash-recoverable async Playwright manager backed by an isolated profile."""

    def __init__(
        self,
        profile_dir: Optional[str | Path] = None,
        headless: Optional[bool] = None,
        allow_private_urls_for_test: bool = False,
    ) -> None:
        resolved_profile = (
            Path(profile_dir)
            if profile_dir is not None
            else (resolve_app_paths().data_dir / "browser_profile")
        )
        self.profile_dir = resolved_profile
        self._headless = headless
        self.allow_private_urls_for_test = allow_private_urls_for_test
        self._playwright: Any = None
        self._context: Any = None
        self._active_tab_index: int = 0
        self._last_error: Optional[str] = None
        self._last_activity_mono: float = 0.0
        self._recovery_attempts: int = 0
        self._allow_next_internal_page: bool = False
        self._owned_pids: set[int] = set()
        self._lock = asyncio.Lock()

    def _touch_activity(self) -> None:
        self._last_activity_mono = time.monotonic()

    def is_owned_pid(self, pid: int) -> bool:
        return pid in self._owned_pids

    async def cleanup_if_idle(self, idle_seconds: int = 300) -> bool:
        """Close idle JARVIS-owned Playwright browser if inactive past threshold."""
        if idle_seconds <= 0 or not self._is_context_alive():
            return False
        if self._last_activity_mono and (time.monotonic() - self._last_activity_mono) >= idle_seconds:
            await self.close()
            return True
        return False

    async def health_check(self) -> Dict[str, Any]:
        """Inspect managed browser state safely without launching unnecessary windows."""
        avail = await self.availability_status()
        avail["recovery_attempts"] = self._recovery_attempts
        avail["idle_seconds"] = (
            round(max(0.0, time.monotonic() - self._last_activity_mono), 1)
            if self._last_activity_mono and avail.get("running")
            else None
        )
        return avail

    def configure_profile_dir(self, profile_dir: str | Path) -> None:
        next_dir = Path(profile_dir)
        if self._context is None:
            self.profile_dir = next_dir

    def _resolve_headless(self) -> bool:
        if self._headless is not None:
            return self._headless
        env_val = os.environ.get("JARVIS_BROWSER_HEADLESS", "").strip().lower()
        return env_val in ("1", "true", "yes", "on")

    def _is_context_alive(self) -> bool:
        if self._context is None:
            return False
        try:
            browser = getattr(self._context, "browser", None)
            if browser is not None and hasattr(browser, "is_connected") and not browser.is_connected():
                return False
            # Accessing .pages throws if context has already closed
            _ = self._context.pages
            return True
        except Exception:
            return False

    async def _reset_broken_state(self) -> None:
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None
        self._active_tab_index = 0
        self._owned_pids.clear()

    async def availability_status(self) -> Dict[str, Any]:
        """Detect Playwright runtime and managed browser session availability without starting a window."""
        pw_installed = False
        try:
            import playwright.async_api  # noqa: F401
            pw_installed = True
        except Exception as exc:
            self._last_error = str(exc)

        import platform as _plat

        sys_name = _plat.system()
        chrome_app = Path("/Applications/Google Chrome.app").exists() if sys_name == "Darwin" else False
        if sys_name == "Darwin":
            pw_cache = Path.home() / "Library" / "Caches" / "ms-playwright"
        elif sys_name == "Windows":
            local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
            pw_cache = Path(local_app) / "ms-playwright"
        else:
            pw_cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "ms-playwright"
        chromium_cached = pw_cache.is_dir() and any(
            p.name.startswith("chromium") for p in pw_cache.iterdir()
        )
        alive = self._is_context_alive()
        tab_count = len(self._context.pages) if alive else 0
        return {
            "playwright_installed": pw_installed,
            "chromium_cached": chromium_cached,
            "chrome_installed": chrome_app,
            "available": pw_installed and (chromium_cached or chrome_app),
            "running": alive,
            "tab_count": tab_count,
            "active_tab_index": self._active_tab_index if alive and tab_count else None,
            "profile_dir": str(self.profile_dir),
            "last_error": self._last_error,
        }

    async def _ensure_context(self):
        from jarvis.tools.browser_policy import get_browser_security_policy

        policy = get_browser_security_policy()
        ok_mgr, err_mgr = policy.check_capability("managed_browser")
        if not ok_mgr:
            raise BlockedActionError(err_mgr)

        async with self._lock:
            if self._is_context_alive():
                self._touch_activity()
                return self._context

            had_prior = self._context is not None
            await self._reset_broken_state()
            if had_prior:
                self._recovery_attempts += 1

            from playwright.async_api import async_playwright

            self.profile_dir.mkdir(parents=True, exist_ok=True)
            headless = self._resolve_headless()
            self._playwright = await async_playwright().start()
            launch_args = [
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-notifications",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-popup-blocking=false",
            ]
            context_kwargs = {
                "headless": headless,
                "args": launch_args,
                "accept_downloads": False,
                "permissions": [],
                "ignore_https_errors": False,
            }
            try:
                self._context = await self._playwright.chromium.launch_persistent_context(
                    user_data_dir=str(self.profile_dir),
                    **context_kwargs,
                )
            except Exception as bundled_exc:
                logger.info(
                    "Bundled Playwright Chromium unavailable (%s); trying system Chrome channel.",
                    bundled_exc,
                )
                try:
                    self._context = await self._playwright.chromium.launch_persistent_context(
                        user_data_dir=str(self.profile_dir),
                        channel="chrome",
                        **context_kwargs,
                    )
                except Exception as chrome_exc:
                    self._last_error = f"{bundled_exc}; Chrome fallback failed: {chrome_exc}"
                    await self._reset_broken_state()
                    raise RuntimeError(self._last_error) from chrome_exc

            # Clear any leftover site permissions and guard against unsafe destinations / popups
            try:
                await self._context.clear_permissions()
            except Exception:
                pass

            async def _context_route_guard(route: Any) -> None:
                r_url = route.request.url
                try:
                    if r_url.startswith(("http://", "https://")):
                        if route.request.is_navigation_request():
                            policy.validate_public_url(
                                r_url,
                                allow_private=self.allow_private_urls_for_test,
                            )
                        else:
                            from jarvis.tools.web_reader import validate_public_web_url

                            validate_public_web_url(r_url, allow_private=self.allow_private_urls_for_test)
                    elif not r_url.startswith(("data:", "blob:", "about:")):
                        await route.abort()
                        return
                    await route.continue_()
                except BlockedActionError:
                    await route.abort()
                except Exception:
                    await route.continue_()

            try:
                await self._context.route("**/*", _context_route_guard)
            except Exception:
                pass

            def _on_popup(page: Any) -> None:
                if not self._allow_next_internal_page:
                    try:
                        asyncio.get_running_loop().create_task(page.close())
                    except Exception:
                        pass

            try:
                self._context.on("page", _on_popup)
            except Exception:
                pass

            self._last_error = None
            self._touch_activity()
            pages = self._context.pages
            self._active_tab_index = max(0, len(pages) - 1) if pages else 0
            return self._context

    async def _run_with_crash_recovery(self, coro_fn):
        """Execute a safe read/navigation operation with max 1 crash-recovery relaunch."""
        try:
            res = await coro_fn()
            self._touch_activity()
            return res
        except BlockedActionError:
            raise
        except Exception as exc:
            low = str(exc).lower()
            recoverable = any(k in low for k in ("targetclosed", "target closed", "connection closed", "crashed", "has been closed"))
            if not recoverable:
                raise
            logger.warning("Managed browser interrupted (%s); attempting 1 bounded recovery.", exc)
            await self._reset_broken_state()
            self._recovery_attempts += 1
            res = await coro_fn()
            self._touch_activity()
            return res

    async def _resolve_active_page(self, context, requested_index: Optional[int] = None):
        pages = [p for p in context.pages if not p.is_closed()]
        if not pages:
            page = await context.new_page()
            self._active_tab_index = 0
            return page, 0
        if requested_index is not None:
            if requested_index < 0 or requested_index >= len(pages):
                raise IndexError(f"Tab index {requested_index} is out of range (0..{len(pages) - 1}).")
            self._active_tab_index = requested_index
            return pages[requested_index], requested_index
        if self._active_tab_index >= len(pages) or self._active_tab_index < 0:
            self._active_tab_index = len(pages) - 1
        return pages[self._active_tab_index], self._active_tab_index

    async def _read_page_metadata(self, page) -> Dict[str, Any]:
        url = page.url or "about:blank"
        title = ""
        loading_status = "unknown"
        try:
            title = (await page.title()) or ""
        except Exception:
            pass
        try:
            loading_status = str(await page.evaluate("document.readyState") or "unknown")
        except Exception:
            pass
        return {
            "url": url,
            "title": title,
            "loading_status": loading_status,
            "loaded": loading_status == "complete",
        }

    async def list_managed_tabs(self) -> List[Dict[str, Any]]:
        context = await self._ensure_context()
        pages = [p for p in context.pages if not p.is_closed()]
        tabs: List[Dict[str, Any]] = []
        for i, p in enumerate(pages):
            meta = await self._read_page_metadata(p)
            tabs.append(
                {
                    "index": i,
                    "tab_number": i + 1,
                    "active": i == self._active_tab_index,
                    **meta,
                }
            )
        return tabs

    async def open_browser(self) -> Dict[str, Any]:
        context = await self._ensure_context()
        page, idx = await self._resolve_active_page(context)
        try:
            await page.bring_to_front()
        except Exception:
            pass
        meta = await self._read_page_metadata(page)
        return {
            "tab_index": idx,
            "tab_count": len([p for p in context.pages if not p.is_closed()]),
            **meta,
        }

    async def navigate(self, raw_url: str, *, tab_index: Optional[int] = None) -> Dict[str, Any]:
        from jarvis.tools.browser_policy import get_browser_security_policy

        safe_url = get_browser_security_policy().validate_public_url(
            raw_url, allow_private=self.allow_private_urls_for_test
        )

        async def _op():
            context = await self._ensure_context()
            page, idx = await self._resolve_active_page(context, requested_index=tab_index)
            resp = await page.goto(safe_url, wait_until="domcontentloaded", timeout=18000)
            # Re-validate destination post-redirect
            final_u = page.url or safe_url
            if final_u != "about:blank":
                get_browser_security_policy().validate_public_url(
                    final_u, allow_private=self.allow_private_urls_for_test
                )
            try:
                await page.bring_to_front()
            except Exception:
                pass
            meta = await self._read_page_metadata(page)
            status_code = getattr(resp, "status", None) if resp is not None else None
            return {
                "tab_index": idx,
                "http_status": status_code,
                **meta,
            }

        return await self._run_with_crash_recovery(_op)

    async def new_tab(self, raw_url: Optional[str] = None) -> Dict[str, Any]:
        from jarvis.tools.browser_policy import get_browser_security_policy

        safe_url = (
            get_browser_security_policy().validate_public_url(
                raw_url, allow_private=self.allow_private_urls_for_test
            )
            if raw_url
            else None
        )

        async def _op():
            context = await self._ensure_context()
            self._allow_next_internal_page = True
            try:
                page = await context.new_page()
            finally:
                self._allow_next_internal_page = False
            pages = [p for p in context.pages if not p.is_closed()]
            self._active_tab_index = max(0, len(pages) - 1)
            status_code = None
            if safe_url:
                resp = await page.goto(safe_url, wait_until="domcontentloaded", timeout=18000)
                status_code = getattr(resp, "status", None) if resp is not None else None
                final_u = page.url or safe_url
                if final_u != "about:blank":
                    get_browser_security_policy().validate_public_url(
                        final_u, allow_private=self.allow_private_urls_for_test
                    )
            try:
                await page.bring_to_front()
            except Exception:
                pass
            meta = await self._read_page_metadata(page)
            return {
                "tab_index": self._active_tab_index,
                "tab_count": len(pages),
                "http_status": status_code,
                **meta,
            }

        return await self._run_with_crash_recovery(_op)

    async def switch_tab(
        self,
        *,
        tab_index: Optional[int] = None,
        direction: Optional[str] = None,
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        context = await self._ensure_context()
        pages = [p for p in context.pages if not p.is_closed()]
        if not pages:
            raise RuntimeError("No open tabs in the managed browser.")

        target_idx = self._active_tab_index
        if tab_index is not None:
            if tab_index < 0 or tab_index >= len(pages):
                raise IndexError(f"Tab {tab_index + 1} does not exist (1..{len(pages)} open).")
            target_idx = tab_index
        elif direction:
            d = direction.lower()
            if d in ("previous", "prev"):
                target_idx = (self._active_tab_index - 1) % len(pages)
            elif d == "next":
                target_idx = (self._active_tab_index + 1) % len(pages)
            elif d == "first":
                target_idx = 0
            elif d == "last":
                target_idx = len(pages) - 1
        elif query:
            q = query.strip().lower()
            matched = None
            for i, p in enumerate(pages):
                url_low = (p.url or "").lower()
                title_low = ((await p.title()) or "").lower()
                if q in url_low or q in title_low:
                    matched = i
                    break
            if matched is None:
                raise LookupError(f"No open managed tab matches '{query}'.")
            target_idx = matched

        self._active_tab_index = target_idx
        page = pages[target_idx]
        try:
            await page.bring_to_front()
        except Exception:
            pass
        meta = await self._read_page_metadata(page)
        return {
            "tab_index": target_idx,
            "tab_number": target_idx + 1,
            "tab_count": len(pages),
            **meta,
        }

    async def close_tab(self, tab_index: Optional[int] = None) -> Dict[str, Any]:
        context = await self._ensure_context()
        pages = [p for p in context.pages if not p.is_closed()]
        if not pages:
            raise RuntimeError("No managed browser tabs are currently open.")

        target_idx = self._active_tab_index if tab_index is None else tab_index
        if target_idx < 0 or target_idx >= len(pages):
            raise IndexError(f"Tab {target_idx + 1} does not exist (1..{len(pages)} open).")

        victim = pages[target_idx]
        closed_url = victim.url or "about:blank"
        await victim.close()

        remaining = [p for p in context.pages if not p.is_closed()]
        if remaining:
            self._active_tab_index = min(target_idx, len(remaining) - 1)
            try:
                await remaining[self._active_tab_index].bring_to_front()
            except Exception:
                pass
        else:
            self._active_tab_index = 0
            # Persistent Chromium contexts exit when their last page closes; reset context ref cleanly
            if not self._is_context_alive():
                await self._reset_broken_state()

        return {
            "closed_index": target_idx,
            "closed_url": closed_url,
            "remaining_tabs": len(remaining),
            "active_tab_index": self._active_tab_index if remaining else None,
        }

    async def refresh(self, tab_index: Optional[int] = None) -> Dict[str, Any]:
        context = await self._ensure_context()
        page, idx = await self._resolve_active_page(context, requested_index=tab_index)
        resp = await page.reload(wait_until="domcontentloaded", timeout=18000)
        meta = await self._read_page_metadata(page)
        return {
            "tab_index": idx,
            "http_status": getattr(resp, "status", None) if resp is not None else None,
            **meta,
        }

    async def go_back(self, tab_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        context = await self._ensure_context()
        page, idx = await self._resolve_active_page(context, requested_index=tab_index)
        prev_url = page.url
        resp = await page.go_back(wait_until="domcontentloaded", timeout=15000)
        if resp is None and page.url == prev_url:
            return None
        meta = await self._read_page_metadata(page)
        return {"tab_index": idx, **meta}

    async def go_forward(self, tab_index: Optional[int] = None) -> Optional[Dict[str, Any]]:
        context = await self._ensure_context()
        page, idx = await self._resolve_active_page(context, requested_index=tab_index)
        prev_url = page.url
        resp = await page.go_forward(wait_until="domcontentloaded", timeout=15000)
        if resp is None and page.url == prev_url:
            return None
        meta = await self._read_page_metadata(page)
        return {"tab_index": idx, **meta}

    async def get_current_page_info(self, tab_index: Optional[int] = None) -> Dict[str, Any]:
        context = await self._ensure_context()
        page, idx = await self._resolve_active_page(context, requested_index=tab_index)
        meta = await self._read_page_metadata(page)
        return {
            "tab_index": idx,
            "tab_number": idx + 1,
            "tab_count": len([p for p in context.pages if not p.is_closed()]),
            **meta,
        }

    async def close(self) -> None:
        async with self._lock:
            await self._reset_broken_state()


# Backward compatibility alias
IsolatedBrowserManager = BrowserManager

_BROWSER_MANAGER = BrowserManager()


def get_browser_manager() -> BrowserManager:
    """Return the shared persistent browser manager singleton."""
    return _BROWSER_MANAGER


def configure_browser_manager(profile_dir: str | Path) -> None:
    """Configure isolated profile path (e.g. standalone Application Support dir)."""
    _BROWSER_MANAGER.configure_profile_dir(profile_dir)


async def shutdown_browser_manager() -> None:
    """Gracefully close managed Playwright resources during engine shutdown."""
    await _BROWSER_MANAGER.close()


def _strip_leading_wake_and_politeness(text: str) -> str:
    cur = " ".join(text.strip().split())
    for _ in range(3):
        updated = _WAKE_PREFIX_RE.sub("", cur).strip()
        updated = _POLITE_PREFIX_RE.sub("", updated).strip()
        if updated == cur:
            break
        cur = updated
    return cur.rstrip(".!?").strip()


def _resolve_site_or_url_candidate(candidate: str) -> Optional[str]:
    """Resolve explicit URLs, domains, or known site names while preserving blocked schemes for security validation."""
    raw = " ".join(candidate.strip().split()).strip("'\"")
    if not raw:
        return None
    low = raw.lower()
    if low in _DESKTOP_BROWSER_APP_NAMES:
        return None
    if low in _KNOWN_SITE_URLS:
        return _KNOWN_SITE_URLS[low]
    scheme_match = _EXPLICIT_SCHEME_RE.match(raw)
    if scheme_match:
        return raw
    if raw.lower().startswith("www.") or _DOMAIN_RE.match(raw):
        return raw
    return None


def extract_browser_request(text: str) -> Optional[Dict[str, Any]]:
    """Deterministically parse single-intent English, Hindi, and Hinglish browser commands."""
    cleaned = _strip_leading_wake_and_politeness(text)
    if not cleaned or len(cleaned) > 180:
        return None
    low = cleaned.lower()

    # Do not hijack general knowledge or multi-step prompts
    if re.search(r"^(?:how\s+(?:to|do\s+i)|why\s+|explain\b|define\b)", low):
        return None
    if re.search(r"\b(?:and\s+then|then\s+|,\s*(?:and\s+)?)\b", low) and "tab" not in low:
        return None

    # 1. Status / availability / current URL / current title / page loading queries
    if re.search(
        r"(?:which\s+(?:website|site|page)|what\s+(?:website|site|page)\s+am\s+i\s+(?:currently\s+)?(?:viewing|on|looking\s+at)|"
        r"what(?:'s|\s+is)\s+(?:the\s+)?(?:current\s+)?(?:url|page\s+title|website|site)|"
        r"current\s+(?:url|website|webpage|page\s+title)|"
        r"(?:is|has)\s+(?:the\s+)?page\s+(?:loaded|finished\s+loading|loading)|"
        r"(?:kaunsi|kaun\s+si|kya)\s+(?:website|site|page|url)\s+(?:khuli|khula|chal)\s+h(?:ai|e)|"
        r"abhi\s+kaunsi\s+(?:site|website)\s+h(?:ai|e)|"
        r"कौनसी\s+(?:वेबसाइट|साइट)\s+खुली\s+है)",
        low,
    ):
        if "title" in low and "url" not in low and "website" not in low:
            return {"action": "get_title"}
        if "url" in low and "title" not in low and "website" not in low:
            return {"action": "get_url"}
        return {"action": "get_page_info"}

    # 2. List managed tabs
    if re.search(
        r"(?:(?:list|show|what\s+are)\s+(?:the\s+)?(?:open\s+)?(?:browser\s+)?tabs|"
        r"which\s+tabs\s+are\s+open|how\s+many\s+tabs\s+are\s+open|"
        r"(?:kitne|kaun\s+se|saare)\s+tabs\s+(?:khule|open)\s+h(?:ain|e)|"
        r"open\s+tabs\s+dikhao)",
        low,
    ):
        return {"action": "list_tabs"}

    # 3. Refresh / Reload page
    if re.search(
        r"(?:^(?:refresh|reload)(?:\s+(?:the|this|current))?\s*(?:page|tab|website|browser)?$|"
        r"(?:current|this|ye|yeh)\s+(?:page|tab|website)\s+(?:ko\s+)?(?:refresh|reload)\s*(?:karo|kardo|kar\s+do)?$|"
        r"(?:page|tab)\s+(?:refresh|reload)\s*(?:karo|kardo)$|रिफ्रेश\s*करो)",
        low,
    ):
        return {"action": "refresh"}

    # 4. History Back / Forward
    if re.search(
        r"(?:^(?:go|navigate|move)\s+back(?:\s+(?:a\s+page|to\s+previous\s+page))?$|"
        r"^(?:previous\s+page|back\s+page)$|"
        r"(?:pichle|peechhe|piche)\s+page\s+(?:pe|par)?\s*(?:jao|wapas\s+jao|kholo)$|"
        r"^(?:wapas|peeche|piche)\s+jao$|पीछे\s*जाओ)",
        low,
    ):
        return {"action": "back"}

    if re.search(
        r"(?:^(?:go|navigate|move)\s+forward(?:\s+(?:a\s+page|to\s+next\s+page))?$|"
        r"^(?:next\s+page|forward\s+page)$|"
        r"(?:agle|aage)\s+page\s+(?:pe|par)?\s*(?:jao|badho)$|आगे\s*जाओ)",
        low,
    ):
        return {"action": "forward"}

    # 5. Close managed tab
    m_close_idx = re.search(
        r"(?:close\s+(?:browser\s+)?tab\s+(?:number\s+)?(\d+)|"
        r"tab\s+(?:number\s+)?(\d+)\s+(?:ko\s+)?(?:band|close)\s*(?:karo|kardo)?)",
        low,
    )
    if m_close_idx:
        num = int(m_close_idx.group(1) or m_close_idx.group(2))
        if num >= 1:
            return {"action": "close_tab", "tab_index": num - 1}

    if re.search(
        r"(?:^close\s+(?:the\s+|this\s+|current\s+)?(?:browser\s+)?tab$|"
        r"^(?:current|this|ye|yeh)\s+tab\s+(?:ko\s+)?(?:band|close)\s*(?:karo|kardo)$|"
        r"^tab\s+(?:band|close)\s*(?:karo|kardo)$|टैब\s*बंद\s*करो)",
        low,
    ):
        return {"action": "close_tab"}

    # 6. Switch managed tabs
    if re.search(
        r"(?:(?:switch|go|move)\s+(?:back\s+)?to\s+(?:the\s+)?(?:prev(?:ious)?|last)\s+tab|"
        r"^(?:previous|prev)\s+tab$|"
        r"(?:pichl[ae]|last)\s+tab\s*(?:pe|par|mein|me)?\s*(?:jao|switch\s+karo|kholo)?$|"
        r"पिछला\s*टैब)",
        low,
    ):
        if "last tab" in low and "previous" not in low and "pichl" not in low:
            return {"action": "switch_tab", "direction": "last"}
        return {"action": "switch_tab", "direction": "previous"}

    if re.search(
        r"(?:(?:switch|go|move)\s+to\s+(?:the\s+)?next\s+tab|"
        r"^next\s+tab$|"
        r"agl[ae]\s+tab\s*(?:pe|par|mein|me)?\s*(?:jao|switch\s+karo|kholo)?$|अगला\s*टैब)",
        low,
    ):
        return {"action": "switch_tab", "direction": "next"}

    if re.search(r"(?:switch|go)\s+to\s+(?:the\s+)?first\s+tab", low):
        return {"action": "switch_tab", "direction": "first"}

    m_switch_num = re.search(
        r"(?:(?:switch|go|jump)\s+to\s+(?:tab\s+)?(?:number\s+)?(\d+)|tab\s+(?:number\s+)?(\d+)\s+(?:pe|par)\s+jao)",
        low,
    )
    if m_switch_num and "tab" in low:
        num = int(m_switch_num.group(1) or m_switch_num.group(2))
        if num >= 1:
            return {"action": "switch_tab", "tab_index": num - 1}

    m_switch_query = re.search(
        r"(?:switch|go)\s+to\s+(?:the\s+)?(?P<q>[a-zA-Z0-9._-]{2,40})\s+tab$",
        low,
    )
    if m_switch_query:
        return {"action": "switch_tab", "query": m_switch_query.group("q")}

    # 7. Open website in new tab / plain new tab
    m_new_tab_url = re.search(
        r"^(?:open|launch|load|kholo|chalu\s+karo)\s+(?P<site>.+?)\s+"
        r"(?:in|inside|on)\s+(?:a\s+)?(?:new|naye?)\s+tab$",
        low,
    )
    if m_new_tab_url:
        resolved = _resolve_site_or_url_candidate(m_new_tab_url.group("site"))
        if resolved:
            return {"action": "new_tab", "url": resolved}

    m_hinglish_new_tab_url = re.search(
        r"^(?:naye?|new)\s+tab\s+(?:mein|me)\s+(?P<site>.+?)\s+(?:kholo|open\s+karo|chalu\s+karo)$",
        low,
    )
    if m_hinglish_new_tab_url:
        resolved = _resolve_site_or_url_candidate(m_hinglish_new_tab_url.group("site"))
        if resolved:
            return {"action": "new_tab", "url": resolved}

    if re.search(
        r"(?:^(?:open|create|start)\s+(?:a\s+)?new\s+(?:browser\s+)?tab$|"
        r"^new\s+tab$|"
        r"^(?:ek\s+)?(?:naya|naye)\s+tab\s+(?:open\s+karo|kholo|banao)$|"
        r"^(?:नया|एक\s+नया)\s+टैब\s+(?:खोलो|ओपन\s+करो)$)",
        low,
    ):
        return {"action": "new_tab"}

    # 8. Open managed browser directly
    if re.search(
        r"(?:^(?:open|launch|start)\s+(?:the\s+|my\s+)?browser$|"
        r"^(?:browser|ब्राउज़र)\s+(?:kholo|chalu\s+karo|open\s+karo|खोलो)$)",
        low,
    ):
        return {"action": "open_browser"}

    # 9. Navigate to website / explicit URL (English & Hindi/Hinglish)
    m_en_nav = re.search(
        r"^(?:open|visit|go\s+to|navigate\s+to|browse(?:\s+to)?|load)\s+(?:the\s+)?(?:website\s+|site\s+)?(?P<site>.+)$",
        cleaned,
        re.IGNORECASE,
    )
    if m_en_nav:
        candidate = re.sub(r"\s+(?:website|site)$", "", m_en_nav.group("site"), flags=re.IGNORECASE).strip()
        resolved = _resolve_site_or_url_candidate(candidate)
        if resolved:
            return {"action": "navigate", "url": resolved}

    m_hi_nav = re.search(
        r"^(?P<site>.+?)\s+(?:website|site)?\s*(?:kholo|khuliye|chalu\s+karo|open\s+karo|lagao|खोलो)$",
        cleaned,
        re.IGNORECASE,
    )
    if m_hi_nav:
        resolved = _resolve_site_or_url_candidate(m_hi_nav.group("site"))
        if resolved:
            return {"action": "navigate", "url": resolved}

    return None


def describe_browser_status(args: Dict[str, Any]) -> str:
    """Human-readable status label broadcast to Desktop UI & Floating Orb during browser actions."""
    act = str(args.get("action") or "")
    url = str(args.get("url") or "")
    host = urllib.parse.urlsplit(url).netloc or url
    if act == "open_browser":
        return "Opening browser..."
    if act == "navigate":
        return f"Navigating to {host or 'webpage'}..."
    if act == "new_tab":
        return f"Opening new tab{f' ({host})' if host else ''}..."
    if act == "switch_tab":
        return "Switching tabs..."
    if act == "list_tabs":
        return "Inspecting open browser tabs..."
    if act == "close_tab":
        return "Closing browser tab..."
    if act == "refresh":
        return "Refreshing webpage..."
    if act in ("back", "forward"):
        return f"Navigating {act}..."
    if act in ("get_url", "get_title", "get_page_info", "get_status"):
        return "Checking active webpage..."
    return "Running browser operation..."


async def _handle_web_search(args: WebSearchArgs, ctx: ToolContext) -> ToolResult:
    if args.open_in_default_browser:
        encoded = urllib.parse.quote_plus(args.query.strip())
        search_url = f"https://duckduckgo.com/?q={encoded}"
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

    from jarvis.tools.web_search import WebSearchService

    svc = WebSearchService()
    resp = await svc.search(args.query.strip(), mode=args.mode, original_question=args.query.strip())
    if not resp.results:
        return ToolResult(
            success=False,
            verified=False,
            output=resp.error or f"No search results retrieved for '{args.query}'.",
            error=resp.error,
        )
    lines = [
        f"[{r.index}] {r.title} ({r.domain}) — {r.url}\n{r.snippet}"
        for r in resp.results
    ]
    return ToolResult(
        success=True,
        verified=True,
        output=frame_untrusted_content("\n\n".join(lines), f"web_search:{resp.provider_used or 'web'}"),
        data={
            "query": resp.query,
            "mode": resp.mode,
            "provider": resp.provider_used,
            "sources": resp.to_sources_payload(),
        },
    )


async def _handle_browser_action(args: BrowserActionArgs, ctx: ToolContext) -> ToolResult:
    if args.action == "get_status":
        status = await _BROWSER_MANAGER.availability_status()
        state_word = "running" if status["running"] else ("ready" if status["available"] else "unavailable")
        return ToolResult(
            success=True,
            verified=True,
            output=f"Managed browser is {state_word} ({status['tab_count']} open tab(s)).",
            data=status,
        )

    # Validate URL strictly before spawning any browser process
    from jarvis.tools.browser_policy import get_browser_security_policy

    policy = get_browser_security_policy()
    ok_mgr, err_mgr = policy.check_capability("managed_browser")
    if not ok_mgr:
        return ToolResult(success=False, verified=False, output=err_mgr, error="policy_disabled")

    if args.action == "navigate":
        if not args.url:
            return ToolResult(success=False, verified=False, output="url is required for navigate.")
        policy.validate_public_url(args.url, allow_private=_BROWSER_MANAGER.allow_private_urls_for_test)
    elif args.action == "new_tab" and args.url:
        policy.validate_public_url(args.url, allow_private=_BROWSER_MANAGER.allow_private_urls_for_test)

    try:
        if args.action == "open_browser":
            info = await _BROWSER_MANAGER.open_browser()
            title = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Managed browser is open ({info['tab_count']} tab(s), active: {title}).",
                data=info,
            )

        if args.action == "list_tabs":
            tabs = await _BROWSER_MANAGER.list_managed_tabs()
            if not tabs:
                return ToolResult(success=True, verified=True, output="No managed browser tabs open.", data={"tabs": []})
            summary = ", ".join(
                f"#{t['tab_number']}: {t['title'] or t['url']}{' (active)' if t['active'] else ''}"
                for t in tabs
            )
            return ToolResult(
                success=True,
                verified=True,
                output=f"Open tabs ({len(tabs)}): {summary}.",
                data={"tabs": tabs},
            )

        if args.action == "new_tab":
            info = await _BROWSER_MANAGER.new_tab(args.url)
            if args.url:
                http_err = info.get("http_status") and int(info["http_status"]) >= 400
                label = info.get("title") or info.get("url")
                if http_err:
                    return ToolResult(
                        success=False,
                        verified=False,
                        output=f"Opened tab #{info['tab_index'] + 1}, but server returned HTTP {info['http_status']} for {info['url']}.",
                        data=info,
                        error=f"HTTP {info['http_status']}",
                    )
                return ToolResult(
                    success=True,
                    verified=True,
                    output=f"Opened {label} in a new tab (#{info['tab_index'] + 1}).",
                    data=info,
                )
            return ToolResult(
                success=True,
                verified=True,
                output=f"Opened a new browser tab (#{info['tab_index'] + 1}).",
                data=info,
            )

        if args.action == "switch_tab":
            info = await _BROWSER_MANAGER.switch_tab(
                tab_index=args.tab_index,
                direction=args.direction,
                query=args.query,
            )
            label = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Switched to tab #{info['tab_number']}: {label} ({info['url']}).",
                data=info,
            )

        if args.action == "close_tab":
            info = await _BROWSER_MANAGER.close_tab(args.tab_index)
            return ToolResult(
                success=True,
                verified=True,
                output=f"Closed tab #{info['closed_index'] + 1} ({info['remaining_tabs']} tab(s) remaining).",
                data=info,
            )

        if args.action == "navigate":
            info = await _BROWSER_MANAGER.navigate(args.url or "", tab_index=args.tab_index)
            if info.get("http_status") and int(info["http_status"]) >= 400:
                return ToolResult(
                    success=False,
                    verified=False,
                    output=f"Navigation to {info['url']} returned HTTP {info['http_status']}.",
                    data=info,
                    error=f"HTTP {info['http_status']}",
                )
            label = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Opened {label} ({info['url']}).",
                data=info,
            )

        if args.action == "refresh":
            info = await _BROWSER_MANAGER.refresh(tab_index=args.tab_index)
            label = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Refreshed {label} ({info['url']}, status: {info['loading_status']}).",
                data=info,
            )

        if args.action == "back":
            info = await _BROWSER_MANAGER.go_back(tab_index=args.tab_index)
            if info is None:
                return ToolResult(
                    success=False,
                    verified=False,
                    output="There is no previous page in the current tab's history.",
                )
            label = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Navigated back to {label} ({info['url']}).",
                data=info,
            )

        if args.action == "forward":
            info = await _BROWSER_MANAGER.go_forward(tab_index=args.tab_index)
            if info is None:
                return ToolResult(
                    success=False,
                    verified=False,
                    output="There is no forward page in the current tab's history.",
                )
            label = info.get("title") or info.get("url")
            return ToolResult(
                success=True,
                verified=True,
                output=f"Navigated forward to {label} ({info['url']}).",
                data=info,
            )

        if args.action in ("get_url", "get_title", "get_page_info"):
            info = await _BROWSER_MANAGER.get_current_page_info(tab_index=args.tab_index)
            if args.action == "get_url":
                msg = f"Current URL: {info['url']}."
            elif args.action == "get_title":
                msg = f"Current page title: {info['title'] or '(untitled)'} ({info['url']})."
            else:
                msg = (
                    f"You are viewing {info['title'] or '(untitled)'} at {info['url']} "
                    f"(tab #{info['tab_number']} of {info['tab_count']}, status: {info['loading_status']})."
                )
            return ToolResult(success=True, verified=True, output=msg, data=info)

        # Remaining DOM actions reuse the active resolved page
        context = await _BROWSER_MANAGER._ensure_context()
        page, _idx = await _BROWSER_MANAGER._resolve_active_page(context, requested_index=args.tab_index)

        if args.action == "get_text":
            raw_text = await page.inner_text("body")
            trimmed = " ".join(raw_text.split())[:4000]
            return ToolResult(
                success=True,
                verified=True,
                output=frame_untrusted_content(trimmed, page.url),
                data={"url": page.url},
            )

        if args.action == "scroll":
            await page.mouse.wheel(0, args.scroll_y)
            return ToolResult(success=True, verified=True, output=f"Scrolled page by {args.scroll_y}px.")

        if args.action == "click":
            if not args.selector:
                return ToolResult(success=False, verified=False, output="selector is required for click.")
            await page.click(args.selector, timeout=8000)
            return ToolResult(success=True, verified=True, output=f"Clicked '{args.selector}'.")

        if args.action == "fill":
            if not args.selector or args.text is None:
                return ToolResult(success=False, verified=False, output="selector and text are required for fill.")
            await page.fill(args.selector, args.text, timeout=8000)
            return ToolResult(success=True, verified=True, output=f"Entered text into '{args.selector}'.")

        if args.action == "submit_form":
            if not args.selector:
                return ToolResult(success=False, verified=False, output="selector is required for submit_form.")
            await page.click(args.selector, timeout=8000)
            return ToolResult(success=True, verified=True, output=f"Submitted form via '{args.selector}'.")

        return ToolResult(success=False, verified=False, output=f"Unsupported browser action: {args.action}")
    except BlockedActionError:
        raise
    except (IndexError, LookupError) as exc:
        return ToolResult(success=False, verified=False, output=str(exc), error=str(exc))
    except Exception as exc:
        logger.warning("Browser operation '%s' failed: %s", args.action, exc)
        return ToolResult(
            success=False,
            verified=False,
            output=f"Browser action '{args.action}' failed: {exc}",
            error=str(exc),
        )


async def _handle_web_page_read(args: WebPageReadArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.web_reader import WebPageReaderService

    svc = WebPageReaderService()
    try:
        if args.url:
            page = await svc.read_url(args.url, open_in_browser=args.open_in_browser)
        else:
            page = await svc.read_current_tab(tab_index=args.tab_index)
    except BlockedActionError:
        raise
    except Exception as exc:
        return ToolResult(success=False, verified=False, output=f"Failed to read webpage: {exc}", error=str(exc))

    if page.status == "failed":
        return ToolResult(
            success=False,
            verified=False,
            output=page.status_reason or f"No readable content extracted from {page.url}.",
            data={"source": page.to_source_card()},
            error=page.status_reason,
        )

    return ToolResult(
        success=True,
        verified=(page.status == "complete"),
        output=frame_untrusted_content(page.main_text[:6000], f"webpage:{page.domain}"),
        data={
            "url": page.url,
            "title": page.title,
            "status": page.status,
            "status_reason": page.status_reason,
            "source": page.to_source_card(),
        },
    )


async def _handle_browser_interact(args: BrowserInteractArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.browser_interact import BrowserInteractionIntent, get_browser_interaction_service

    svc = get_browser_interaction_service()
    intent = BrowserInteractionIntent(
        action=args.action,
        target_query=args.target_query,
        site_name=args.site_name,
        site_url=args.site_url,
        search_query=args.search_query,
        scroll_direction=args.scroll_direction,
        media_action=args.media_action,
        pagination_dir=args.pagination_dir,
        option_text=args.option_text,
        open_in_new_tab=args.open_in_new_tab,
        raw_text=args.raw_text or args.target_query or args.search_query or args.action,
    )
    try:
        res = await svc.execute_intent(args.session_id or ctx.session_id, intent)
    except BlockedActionError:
        raise
    except Exception as exc:
        return ToolResult(success=False, verified=False, output=f"Browser interaction failed: {exc}", error=str(exc))

    return ToolResult(
        success=bool(res.get("success")),
        verified=bool(res.get("verified")),
        output=str(res.get("message") or "Completed browser interaction."),
        data=res,
        error=None if res.get("success") else str(res.get("message") or "Interaction failed"),
    )


async def _handle_personal_youtube(args: PersonalYouTubeArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.youtube_chrome import PersonalYouTubeIntent, get_personal_youtube_service

    svc = get_personal_youtube_service()
    intent = PersonalYouTubeIntent(
        action=args.action,
        query=args.query,
        result_index=args.result_index,
        scroll_direction=args.scroll_direction,
        raw_text=args.raw_text or args.query or args.action,
    )
    try:
        res = await svc.execute_intent(args.session_id or ctx.session_id, intent)
    except BlockedActionError:
        raise
    except Exception as exc:
        return ToolResult(success=False, verified=False, output=f"YouTube Chrome control failed: {exc}", error=str(exc))

    return ToolResult(
        success=bool(res.get("success")),
        verified=bool(res.get("success")),
        output=str(res.get("message") or "Completed YouTube Chrome action."),
        data=res,
        error=None if res.get("success") else str(res.get("message") or "YouTube action failed"),
    )


class DownloadFileToolArgs(BaseModel):
    url: str = Field(..., min_length=1, max_length=2000)
    max_size_mb: int = Field(default=50, ge=5, le=200)


class FindDownloadsArgs(BaseModel):
    name_query: Optional[str] = Field(default=None, max_length=120)
    extension: Optional[str] = Field(default=None, max_length=16)
    date_filter: Optional[Literal["today", "yesterday"]] = None
    count: int = Field(default=3, ge=1, le=10)


async def _handle_download_file_tool(args: DownloadFileToolArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.downloads import SafeFileDownloader

    dl = SafeFileDownloader(max_size_mb=args.max_size_mb)
    try:
        info = await dl.download_url(args.url)
        return ToolResult(
            success=True,
            verified=True,
            output=f"Downloaded '{info.name}' ({info.size_bytes} bytes) to {info.path}.",
            data={"file": info.to_source_card()},
        )
    except BlockedActionError:
        raise
    except Exception as exc:
        return ToolResult(success=False, verified=False, output=f"Download failed: {exc}", error=str(exc))


async def _handle_find_downloads_tool(args: FindDownloadsArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.downloads import DownloadLocatorService

    loc = DownloadLocatorService()
    exts = [args.extension if args.extension.startswith(".") else f".{args.extension}"] if args.extension else None
    res = await loc.discover(extensions=exts, name_query=args.name_query, date_filter=args.date_filter, count=args.count)
    if res.ambiguous:
        return ToolResult(success=False, verified=False, output=res.message, data={"candidates": [c.to_source_card() for c in res.candidates]})
    if not res.files:
        return ToolResult(success=False, verified=False, output=res.message)
    names = ", ".join(f"{f.name} ({f.size_bytes} bytes)" for f in res.files)
    return ToolResult(
        success=True,
        verified=True,
        output=f"Found {len(res.files)} download(s): {names}.",
        data={"files": [f.to_source_card() for f in res.files]},
    )


class ChromeTabsToolArgs(BaseModel):
    action: Literal["get_active_tab", "list_tabs"] = "list_tabs"


async def _handle_chrome_tabs_tool(args: ChromeTabsToolArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.chrome_tabs import PersonalChromeTabService

    svc = PersonalChromeTabService()
    res = await (svc.get_active_tab() if args.action == "get_active_tab" else svc.list_front_window_tabs())
    if res.status != "ok":
        return ToolResult(success=False, verified=False, output=res.message, error=res.status)
    lines = [
        f"#{t.tab_index} {'[active] ' if t.active else ''}{t.title} ({t.domain}) — {t.sanitized_url}"
        for t in res.tabs
    ]
    return ToolResult(
        success=True,
        verified=True,
        output=frame_untrusted_content("\n".join(lines), "personal_chrome:tabs"),
        data={"tabs": [t.to_source_card(reading_status="partial", status_reason="Tab metadata only") for t in res.tabs]},
    )


class DeepResearchToolArgs(BaseModel):
    topic: str = Field(..., min_length=2, max_length=320)
    mode: Literal["quick", "standard", "detailed"] = "standard"


async def _handle_deep_research_tool(args: DeepResearchToolArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.tools.research import ResearchWorkflowService

    svc = ResearchWorkflowService()
    res = await svc.execute_research(topic=args.topic.strip(), mode=args.mode)
    if res.state == "Failed" or not res.evidence:
        return ToolResult(
            success=False,
            verified=False,
            output=res.error or "No public sources could be gathered for this topic.",
            error=res.error,
        )
    summary_lines = [
        f"[{ev.index}] {ev.title} ({ev.domain}) — {ev.url}\n" + "\n".join(ev.key_passages[:2])
        for ev in res.evidence
    ]
    return ToolResult(
        success=True,
        verified=True,
        output=frame_untrusted_content("\n\n".join(summary_lines), f"research:{res.workflow_type}"),
        data={
            "state": res.state,
            "queries": res.queries_used,
            "sources": [ev.to_source_card() for ev in res.evidence],
            "elapsed_ms": res.elapsed_ms,
        },
    )


def register_browser_tools(registry) -> None:
    """Register web search and isolated Playwright browser automation tools."""
    registry.register(
        ToolDefinition(
            name="deep_research",
            description=(
                "Perform bounded multi-step web research across public sources (planning, searching, "
                "source selection, reading, and structured evidence extraction)."
            ),
            parameters_model=DeepResearchToolArgs,
            handler=_handle_deep_research_tool,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=150.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="chrome_tabs",
            description=(
                "Read-only Personal Google Chrome frontmost normal window tab discovery "
                "(no incognito inspection, no JS injection, no cookie/profile access)."
            ),
            parameters_model=ChromeTabsToolArgs,
            handler=_handle_chrome_tabs_tool,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=12.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="web_search",
            description=(
                "Perform a web search for keywords or questions. "
                "Do NOT use this to open a specific named website like YouTube, Gmail, or GitHub; "
                "use browser_action for interactive browser navigation."
            ),
            parameters_model=WebSearchArgs,
            handler=_handle_web_search,
            risk_level=RiskLevel.SAFE,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="web_page_read",
            description=(
                "Read and extract structured main content from a public http/https URL or the active "
                "managed browser tab (supports HTML articles, documentation, tables, and code blocks)."
            ),
            parameters_model=WebPageReadArgs,
            handler=_handle_web_page_read,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=25.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="download_file",
            description=(
                "Safely download a public http/https document or image (PDF, DOCX, PPTX, XLSX, CSV, TXT, PNG/JPG) "
                "into Downloads with size limits and executable blocking."
            ),
            parameters_model=DownloadFileToolArgs,
            handler=_handle_download_file_tool,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=50.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="find_downloads",
            description="Locate recently downloaded or named files inside ~/Downloads cleanly on demand.",
            parameters_model=FindDownloadsArgs,
            handler=_handle_find_downloads_tool,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=15.0,
            category="files",
        )
    )
    registry.register(
        ToolDefinition(
            name="youtube_chrome",
            description=(
                "Open YouTube, search/play YouTube videos, pick video results, and control playback or "
                "scrolling directly in the user's personal Google Chrome."
            ),
            parameters_model=PersonalYouTubeArgs,
            handler=_handle_personal_youtube,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=25.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="browser_interact",
            description=(
                "Discover and safely interact with visible elements in the active managed browser tab "
                "(click links/buttons/results/videos, hover, scroll, expand FAQ, site search, media play/pause). "
                "Rejects payments, credentials, messages, uploads, and downloads automatically."
            ),
            parameters_model=BrowserInteractArgs,
            handler=_handle_browser_interact,
            risk_level=RiskLevel.SAFE,
            timeout_seconds=30.0,
            category="browser",
        )
    )
    registry.register(
        ToolDefinition(
            name="browser_action",
            description=(
                "Control the isolated managed Playwright browser safely: open_browser, navigate, new_tab, "
                "list_tabs, switch_tab (by tab_index, direction next/previous/first/last, or query), "
                "close_tab, refresh, back, forward, get_url, get_title, get_page_info, get_status, "
                "get_text, click, fill, scroll, submit_form."
            ),
            parameters_model=BrowserActionArgs,
            handler=_handle_browser_action,
            risk_evaluator=lambda a: RiskLevel.CONFIRMATION_REQUIRED if a.action == "submit_form" else RiskLevel.SAFE,
            summary_builder=lambda a: f"Submit sensitive form/message via selector '{a.selector}'",
            timeout_seconds=25.0,
            category="browser",
        )
    )
