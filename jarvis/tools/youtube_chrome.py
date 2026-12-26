"""Personal Google Chrome YouTube search, playback, and window control (zero Test browser)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from jarvis.tools.browser import validate_safe_url
from jarvis.tools.browser_policy import SharedHttpClientPool

logger = logging.getLogger("jarvis.tools.youtube_chrome")

_YT_SEARCH_URL = "https://www.youtube.com/results"
_YT_HTTP_POOL = SharedHttpClientPool(
    timeout_seconds=10.0,
    follow_redirects=True,
    max_connections=6,
    max_keepalive_connections=3,
)


async def close_youtube_http_pool() -> None:
    await _YT_HTTP_POOL.close()
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

_ORDINAL_WORDS: Dict[str, int] = {
    "first": 0, "1st": 0, "1": 0, "one": 0, "pehla": 0, "pehli": 0, "pehle": 0, "पहला": 0,
    "second": 1, "2nd": 1, "2": 1, "two": 1, "dusra": 1, "doosra": 1, "dusri": 1, "दूसरा": 1,
    "third": 2, "3rd": 2, "3": 2, "three": 2, "teesra": 2, "तीसरा": 2,
    "fourth": 3, "4th": 3, "4": 3, "four": 3,
    "fifth": 4, "5th": 4, "5": 4, "five": 4,
}


@dataclass
class YouTubeVideoItem:
    index: int
    video_id: str
    title: str
    url: str
    channel: str = ""
    duration: str = ""

    def to_source_card(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "kind": "webpage",
            "title": self.title,
            "url": self.url,
            "domain": "youtube.com",
            "site_name": "YouTube",
            "author": self.channel or None,
            "reading_status": "complete",
            "snippet": f"{self.channel} · {self.duration}".strip(" ·"),
        }


@dataclass
class PersonalYouTubeContext:
    session_id: str
    active: bool = False
    active_url: str = "https://www.youtube.com"
    videos: List[YouTubeVideoItem] = field(default_factory=list)
    current_video_index: Optional[int] = None
    last_query: Optional[str] = None
    updated_at_mono: float = field(default_factory=time.monotonic)


@dataclass
class PersonalYouTubeIntent:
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
    query: str = ""
    result_index: Optional[int] = None
    scroll_direction: Optional[Literal["up", "down", "top", "bottom"]] = None
    raw_text: str = ""


def _strip_wake(text: str) -> str:
    cur = " ".join((text or "").strip().split())
    for _ in range(3):
        nxt = re.sub(
            r"^(?:(?:hey|ok(?:ay)?|hi|hello)\s+)?(?:jarvis|friday)\b[\s,:\-]*|"
            r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?|please\s+|kindly\s+|zara\s+)",
            "",
            cur,
            flags=re.IGNORECASE,
        ).strip()
        if nxt == cur:
            break
        cur = nxt
    return cur.rstrip(".!?").strip()


async def search_youtube_videos(query: str, *, limit: int = 8) -> List[YouTubeVideoItem]:
    """Fetch YouTube video search results silently over HTTPS without launching a test browser."""
    clean_q = " ".join((query or "").strip().split())
    if not clean_q:
        return []
    async with _YT_HTTP_POOL.session() as client:
        resp = await client.get(
            _YT_SEARCH_URL,
            params={"search_query": clean_q},
            headers={"User-Agent": _USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        )
    resp.raise_for_status()
    m = re.search(r"var ytInitialData\s*=\s*(\{.*?\});</script>", resp.text)
    if not m:
        return []
    data = json.loads(m.group(1))
    sections = (
        data.get("contents", {})
        .get("twoColumnSearchResultsRenderer", {})
        .get("primaryContents", {})
        .get("sectionListRenderer", {})
        .get("contents", [])
    )
    out: List[YouTubeVideoItem] = []
    seen: set[str] = set()
    for sec in sections:
        items = sec.get("itemSectionRenderer", {}).get("contents", [])
        for it in items:
            vr = it.get("videoRenderer")
            if not vr or not vr.get("videoId"):
                continue
            vid = str(vr["videoId"]).strip()
            if not vid or vid in seen:
                continue
            seen.add(vid)
            title = "".join(r.get("text", "") for r in vr.get("title", {}).get("runs", [])).strip()
            if not title:
                continue
            channel = "".join(
                r.get("text", "") for r in vr.get("ownerText", {}).get("runs", [])
            ).strip()
            duration = str(vr.get("lengthText", {}).get("simpleText") or "").strip()
            url = validate_safe_url(f"https://www.youtube.com/watch?v={vid}")
            out.append(
                YouTubeVideoItem(
                    index=len(out) + 1,
                    video_id=vid,
                    title=title,
                    url=url,
                    channel=channel,
                    duration=duration,
                )
            )
            if len(out) >= limit:
                return out
    return out


async def open_url_in_personal_chrome(url: str) -> None:
    """Open a validated http/https URL directly inside the user's installed Google Chrome."""
    safe_url = validate_safe_url(url)
    res = await asyncio.to_thread(
        subprocess.run,
        ["open", "-a", "Google Chrome", safe_url],
        capture_output=True,
        text=True,
        timeout=10.0,
        check=False,
    )
    if res.returncode != 0:
        # Fall back to system default browser if Chrome path differs
        res2 = await asyncio.to_thread(
            subprocess.run,
            ["open", safe_url],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if res2.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res2.stderr.strip() or "Failed to open Google Chrome.")


async def _run_osascript(script: str, timeout: float = 8.0) -> subprocess.CompletedProcess:
    return await asyncio.to_thread(
        subprocess.run,
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


async def is_chrome_frontmost_or_youtube() -> Tuple[bool, str]:
    """Read-only check asking macOS Chrome if it is running and whether its active tab URL is YouTube."""
    res = await _run_osascript(
        'if application "Google Chrome" is running then\n'
        '  tell application "Google Chrome"\n'
        '    if (count of windows) > 0 then return URL of active tab of front window\n'
        '  end tell\n'
        'end if\n'
        'return ""'
    )
    url = (res.stdout or "").strip() if res.returncode == 0 else ""
    return ("youtube.com" in url.lower() or "youtu.be" in url.lower()), url


async def _activate_chrome() -> None:
    await _run_osascript('tell application "Google Chrome" to activate')
    await asyncio.sleep(0.15)


async def _send_chrome_key(key: str, *, shift: bool = False) -> Tuple[bool, str]:
    await _activate_chrome()
    using_clause = " using {shift down}" if shift else ""
    res = await _run_osascript(
        f'tell application "System Events" to keystroke "{key}"{using_clause}'
    )
    if res.returncode != 0:
        return False, (res.stderr or "macOS Accessibility permission is needed to send playback shortcuts to Chrome.").strip()
    return True, "ok"


async def _scroll_chrome(direction: Literal["up", "down", "top", "bottom"]) -> Tuple[bool, str]:
    await _activate_chrome()
    if direction in ("top", "bottom"):
        key_code = "115" if direction == "top" else "119"  # Home / End on macOS, or Cmd+Up/Down
        arrow_code = "126" if direction == "top" else "125"
        res = await _run_osascript(
            f'tell application "System Events" to key code {arrow_code} using {{command down}}'
        )
        if res.returncode != 0:
            res = await _run_osascript(f'tell application "System Events" to key code {key_code}')
        if res.returncode != 0:
            return False, (res.stderr or "Accessibility permission is needed to scroll Google Chrome.").strip()
        return True, f"Scrolled to the {direction} in Chrome."

    def _wheel() -> None:
        import Quartz

        # Positive dy scrolls up, negative scrolls down smoothly
        delta = 420 if direction == "up" else -420
        for _ in range(4):
            ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitPixel, 1, delta // 4)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
            time.sleep(0.025)

    try:
        await asyncio.to_thread(_wheel)
        return True, f"Scrolled {direction} in Chrome."
    except Exception as exc:
        return False, f"Could not scroll Chrome: {exc}"


def detect_personal_youtube_intent(
    text: str,
    *,
    enabled: bool = True,
    has_yt_context: bool = False,
    chrome_on_youtube: bool = False,
    has_attachments: bool = False,
) -> Optional[PersonalYouTubeIntent]:
    """Detect natural EN/HI/Hinglish YouTube open, search, play, playback, and scroll commands."""
    if not enabled or has_attachments:
        return None
    stripped = _strip_wake(text)
    if not stripped or len(stripped) > 220:
        return None
    low = stripped.lower()

    yt_active = has_yt_context or chrome_on_youtube

    # 1. Open YouTube & play a specific video/topic:
    #    "Open YouTube and play machine learning tutorial"
    #    "Play Python tutorial on YouTube" / "YouTube pe Python tutorial play karo"
    m_play = re.search(
        r"^(?:(?:open|launch|visit)\s+youtube\s+and\s+play(?:\s+the)?(?:\s+video(?:\s+(?:on|about|for))?)?\s+(?P<q1>.+)|"
        r"(?:play|watch)\s+(?P<q2>.+?)\s+(?:on|in|from)\s+youtube|"
        r"youtube\s+(?:par|pe)\s+(?P<q3>.+?)\s+(?:play|chalao|chala\s+do|dikhao|lagao|video\s+play)\s*(?:karo|kardo)?|"
        r"youtube\s+(?:kholo|open\s+karo)\s+(?:aur|and)\s+(?P<q4>.+?)\s+(?:play|chalao|chala\s+do|lagao)\s*(?:karo|kardo)?)$",
        stripped,
        re.IGNORECASE,
    )
    if m_play:
        q = (m_play.group("q1") or m_play.group("q2") or m_play.group("q3") or m_play.group("q4") or "").strip()
        # Exclude ordinal commands like "play the second video on youtube" handled below
        if q and not re.match(r"^(?:the\s+)?(?:first|1st|second|2nd|third|3rd|next|previous)\b", q.lower()):
            return PersonalYouTubeIntent(action="search_and_play", query=q, raw_text=stripped)

    # 2. Open YouTube & search (without forcing immediate autoplay):
    #    "Open YouTube and search for machine learning" / "YouTube kholo aur Python tutorial search karo"
    m_search = re.search(
        r"^(?:(?:open|visit|go\s+to)\s+youtube\s+and\s+search(?:\s+for)?\s+(?P<q1>.+)|"
        r"search\s+(?:on\s+)?youtube\s+(?:for|about)\s+(?P<q2>.+)|"
        r"youtube\s+(?:kholo|open\s+karo)\s+(?:aur|and)\s+(?P<q3>.+?)\s+search\s*(?:karo|kardo)?|"
        r"youtube\s+(?:par|pe)\s+(?P<q4>.+?)\s+search\s*(?:karo|kardo)?)$",
        stripped,
        re.IGNORECASE,
    )
    if m_search:
        q = (m_search.group("q1") or m_search.group("q2") or m_search.group("q3") or m_search.group("q4") or "").strip()
        if q:
            return PersonalYouTubeIntent(action="search_only", query=q, raw_text=stripped)

    # 3. Bare "Open YouTube" / "YouTube kholo" / "Open YouTube in Chrome"
    if re.search(
        r"^(?:(?:open|launch|visit|go\s+to|start)\s+youtube(?:\s+(?:in|on)\s+(?:a\s+)?(?:new\s+tab|chrome|google\s+chrome))?|"
        r"youtube\s+(?:kholo|chalu\s+karo|open\s+karo)|यूट्यूब\s*खोलो)$",
        low,
    ):
        return PersonalYouTubeIntent(action="open_youtube", raw_text=stripped)

    # 4. Ordinal video selection from recent YouTube search ("Open the second video", "Doosra video kholo", "Play first one")
    if has_yt_context:
        m_ord = re.search(
            r"\b(?P<ord>first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|pehla|pehli|dusra|doosra|teesra)\b",
            low,
        )
        if m_ord and any(w in low for w in ("video", "result", "one", "link")):
            if any(v in low for v in ("open", "play", "watch", "select", "choose", "kholo", "chalao", "lagao")):
                idx = _ORDINAL_WORDS.get(m_ord.group("ord").lower())
                if idx is not None:
                    return PersonalYouTubeIntent(action="play_result", result_index=idx, raw_text=stripped)

    # 5. Playback & scrolling controls when YouTube in Personal Chrome is active
    if yt_active or "youtube" in low:
        if re.search(r"\b(?:next\s+video|play\s+(?:the\s+)?next(?:\s+video|\s+one)?|agla\s+video)\b|अगला\s+वीडियो", low):
            return PersonalYouTubeIntent(action="next_video", raw_text=stripped)
        if re.search(r"\b(?:previous\s+video|pichla\s+video)\b", low):
            return PersonalYouTubeIntent(action="previous_video", raw_text=stripped)
        if re.search(r"\b(?:pause|stop)\s+(?:the\s+)?(?:video|playback|youtube|it)\b|\bvideo\s+pause\b|^pause$", low):
            return PersonalYouTubeIntent(action="pause", raw_text=stripped)
        if re.search(r"\b(?:play|resume|unpause)\s+(?:the\s+)?(?:video|playback|youtube|it)\b|\bvideo\s+(?:play|chalao)\b|^resume$", low):
            return PersonalYouTubeIntent(action="play", raw_text=stripped)
        if re.search(r"\b(?:fullscreen|full\s+screen|exit\s+fullscreen)\b", low):
            return PersonalYouTubeIntent(action="fullscreen", raw_text=stripped)
        if re.search(r"\b(?:mute|unmute)\s+(?:the\s+)?(?:video|player|youtube)\b", low):
            return PersonalYouTubeIntent(action="mute_video", raw_text=stripped)
        if re.search(r"\b(?:forward|skip\s+forward|fast\s+forward|skip\s+ahead)\b", low):
            return PersonalYouTubeIntent(action="seek_forward", raw_text=stripped)
        if re.search(r"\b(?:rewind|skip\s+back|backward)\b", low):
            return PersonalYouTubeIntent(action="seek_backward", raw_text=stripped)

        if has_yt_context or chrome_on_youtube:
            if re.search(r"\b(?:scroll\s+(?:to\s+)?(?:the\s+)?top|top\s+par\s+jao|sabse\s+upar)\b", low):
                return PersonalYouTubeIntent(action="scroll", scroll_direction="top", raw_text=stripped)
            if re.search(r"\b(?:scroll\s+(?:to\s+)?(?:the\s+)?bottom|bottom\s+par\s+jao|sabse\s+neeche)\b", low):
                return PersonalYouTubeIntent(action="scroll", scroll_direction="bottom", raw_text=stripped)
            if re.search(r"(?:scroll\s+down|(?:thoda\s+|thora\s+)?(?:neeche|niche)\s+(?:scroll\s+)?(?:karo|jao))", low):
                return PersonalYouTubeIntent(action="scroll", scroll_direction="down", raw_text=stripped)
            if re.search(r"(?:scroll\s+up|(?:thoda\s+|thora\s+)?(?:upar|oopar)\s+(?:scroll\s+)?(?:karo|jao))", low):
                return PersonalYouTubeIntent(action="scroll", scroll_direction="up", raw_text=stripped)

    return None


class PersonalChromeYouTubeService:
    """Handles signed-in Personal Google Chrome YouTube playback, selection, and scrolling."""

    def __init__(self) -> None:
        self._contexts: OrderedDict[str, PersonalYouTubeContext] = OrderedDict()

    def get_context(self, session_id: str) -> Optional[PersonalYouTubeContext]:
        return self._contexts.get(session_id)

    def clear_all(self) -> None:
        self._contexts.clear()

    def _save_context(self, ctx: PersonalYouTubeContext) -> None:
        ctx.updated_at_mono = time.monotonic()
        self._contexts[ctx.session_id] = ctx
        self._contexts.move_to_end(ctx.session_id)
        while len(self._contexts) > 24:
            self._contexts.popitem(last=False)

    async def execute_intent(
        self,
        session_id: str,
        intent: PersonalYouTubeIntent,
        *,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        def _emit(msg: str) -> None:
            if on_status is not None:
                on_status(msg)

        ctx = self._contexts.get(session_id) or PersonalYouTubeContext(session_id=session_id)

        if intent.action == "open_youtube":
            _emit("Opening YouTube in Google Chrome...")
            await open_url_in_personal_chrome("https://www.youtube.com")
            ctx.active = True
            ctx.active_url = "https://www.youtube.com"
            self._save_context(ctx)
            return {
                "success": True,
                "message": "Opened YouTube in your Google Chrome.",
                "url": ctx.active_url,
                "sources": [],
            }

        if intent.action in ("search_only", "search_and_play"):
            q = intent.query.strip()
            _emit(f"Searching YouTube for '{q}'...")
            videos = await search_youtube_videos(q, limit=8)
            ctx.active = True
            ctx.last_query = q
            ctx.videos = videos

            if intent.action == "search_and_play" and videos:
                top = videos[0]
                _emit(f"Playing '{top.title}' in Google Chrome...")
                await open_url_in_personal_chrome(top.url)
                ctx.active_url = top.url
                ctx.current_video_index = 0
                self._save_context(ctx)
                by_txt = f" by {top.channel}" if top.channel else ""
                return {
                    "success": True,
                    "message": f"Playing '{top.title}'{by_txt} in Google Chrome.",
                    "url": top.url,
                    "sources": [v.to_source_card() for v in videos[:4]],
                }

            search_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q)}"
            await open_url_in_personal_chrome(search_url)
            ctx.active_url = search_url
            ctx.current_video_index = None
            self._save_context(ctx)
            top_names = "; ".join(f"{v.index}. {v.title}" for v in videos[:3])
            hint = f" Top results: {top_names}." if top_names else ""
            return {
                "success": True,
                "message": f"Opened YouTube search for '{q}' in Google Chrome.{hint}",
                "url": search_url,
                "sources": [v.to_source_card() for v in videos[:4]],
            }

        if intent.action == "play_result":
            idx = intent.result_index if intent.result_index is not None else 0
            if not ctx.videos:
                return {
                    "success": False,
                    "message": "No recent YouTube search results found in this conversation. Ask me to search or play a topic first.",
                }
            if idx < 0 or idx >= len(ctx.videos):
                return {
                    "success": False,
                    "message": f"Only {len(ctx.videos)} YouTube result(s) available.",
                }
            chosen = ctx.videos[idx]
            _emit(f"Playing video #{chosen.index} in Google Chrome...")
            await open_url_in_personal_chrome(chosen.url)
            ctx.active = True
            ctx.active_url = chosen.url
            ctx.current_video_index = idx
            self._save_context(ctx)
            return {
                "success": True,
                "message": f"Playing '{chosen.title}' in Google Chrome.",
                "url": chosen.url,
                "sources": [chosen.to_source_card()],
            }

        if intent.action == "next_video":
            # If stepping through our fetched search results list, open the next item cleanly; otherwise Shift+N on YouTube
            if ctx.videos and ctx.current_video_index is not None and (ctx.current_video_index + 1) < len(ctx.videos):
                nxt_idx = ctx.current_video_index + 1
                chosen = ctx.videos[nxt_idx]
                _emit("Playing next video in Google Chrome...")
                await open_url_in_personal_chrome(chosen.url)
                ctx.active_url = chosen.url
                ctx.current_video_index = nxt_idx
                self._save_context(ctx)
                return {
                    "success": True,
                    "message": f"Playing next video: '{chosen.title}' in Google Chrome.",
                    "url": chosen.url,
                    "sources": [chosen.to_source_card()],
                }
            ok, msg = await _send_chrome_key("n", shift=True)
            return {
                "success": ok,
                "message": "Skipped to the next video in Chrome." if ok else msg,
                "url": ctx.active_url,
            }

        if intent.action == "previous_video":
            if ctx.videos and ctx.current_video_index is not None and ctx.current_video_index > 0:
                prev_idx = ctx.current_video_index - 1
                chosen = ctx.videos[prev_idx]
                await open_url_in_personal_chrome(chosen.url)
                ctx.active_url = chosen.url
                ctx.current_video_index = prev_idx
                self._save_context(ctx)
                return {
                    "success": True,
                    "message": f"Playing previous video: '{chosen.title}' in Google Chrome.",
                    "url": chosen.url,
                    "sources": [chosen.to_source_card()],
                }
            ok, msg = await _send_chrome_key("p", shift=True)
            return {
                "success": ok,
                "message": "Moved to the previous video in Chrome." if ok else msg,
                "url": ctx.active_url,
            }

        if intent.action in ("pause", "play"):
            # YouTube shortcut 'k' reliably plays/pauses when Chrome is on YouTube
            ok, msg = await _send_chrome_key("k")
            return {
                "success": ok,
                "message": (
                    f"{'Paused' if intent.action == 'pause' else 'Resumed'} the YouTube video in Chrome."
                    if ok
                    else msg
                ),
                "url": ctx.active_url,
            }

        if intent.action == "fullscreen":
            ok, msg = await _send_chrome_key("f")
            return {"success": ok, "message": "Toggled fullscreen on YouTube." if ok else msg}

        if intent.action == "mute_video":
            ok, msg = await _send_chrome_key("m")
            return {"success": ok, "message": "Toggled mute on the YouTube player." if ok else msg}

        if intent.action == "seek_forward":
            ok, msg = await _send_chrome_key("l")
            return {"success": ok, "message": "Skipped forward 10 seconds." if ok else msg}

        if intent.action == "seek_backward":
            ok, msg = await _send_chrome_key("j")
            return {"success": ok, "message": "Rewound 10 seconds." if ok else msg}

        if intent.action == "scroll":
            ok, msg = await _scroll_chrome(intent.scroll_direction or "down")
            return {"success": ok, "message": msg, "url": ctx.active_url}

        return {"success": False, "message": "Unsupported YouTube Chrome action."}


_YT_CHROME_SERVICE = PersonalChromeYouTubeService()


def get_personal_youtube_service() -> PersonalChromeYouTubeService:
    return _YT_CHROME_SERVICE
