"""Intelligent browser element discovery, NL matching, safe interactions, and verification (Phase 10.4)."""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import tempfile
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from jarvis.tools.browser import get_browser_manager, validate_safe_url
from jarvis.tools.security import BlockedActionError
from jarvis.tools.web_reader import validate_public_web_url

if TYPE_CHECKING:
    from jarvis.vision.engine import VisionEngine

logger = logging.getLogger("jarvis.tools.browser_interact")

ElementCategory = Literal[
    "button",
    "link",
    "search_input",
    "nav_menu",
    "dropdown",
    "checkbox",
    "radio",
    "tab",
    "expandable",
    "pagination",
    "product_card",
    "search_result",
    "video_link",
    "media_control",
    "input",
]

# Actions strictly outside Phase 10.4 scope — never executed automatically
_UNSAFE_ACTION_RE = re.compile(
    r"(?:\b(?:buy(?:\s+now)?|purchase|checkout|place\s+order|complete\s+(?:order|payment)|"
    r"pay(?:\s+now)?|make\s+payment|credit\s+card|debit\s+card|cvv|card\s+number|"
    r"billing|enter\s+(?:my\s+)?password|password|passcode|otp|pin\b|credential|"
    r"sign\s+in|log\s+in|login|register\s+account|create\s+account|"
    r"delete\s+(?:my\s+)?account|deactivate|close\s+account|remove\s+account|"
    r"send\s+(?:this\s+|an?\s+)?(?:email|message|dm|chat|reply)|post\s+comment|submit\s+application|"
    r"accept\s+(?:terms|legal|agreement)|i\s+agree|grant\s+permission|allow\s+(?:notifications|camera|microphone|location)|"
    r"upload\s+(?:a\s+)?file|subscribe\s+now|start\s+paid\s+trial)\b|"
    r"\.(?:exe|dmg|pkg|msi|bat|cmd|sh|apk|deb)\b)",
    re.IGNORECASE,
)

_ORDINAL_MAP: Dict[str, int] = {
    "first": 0, "1st": 0, "one": 0, "1": 0, "pehla": 0, "pehli": 0, "pehle": 0, "पहला": 0, "प्रथम": 0,
    "second": 1, "2nd": 1, "two": 1, "2": 1, "dusra": 1, "doosra": 1, "dusri": 1, "doosri": 1, "दूसरा": 1,
    "third": 2, "3rd": 2, "three": 2, "3": 2, "teesra": 2, "teesri": 2, "तीसरा": 2,
    "fourth": 3, "4th": 3, "four": 3, "4": 3, "chautha": 3, "चौथा": 3,
    "fifth": 4, "5th": 4, "five": 4, "5": 4, "panchwa": 4,
}

_SITE_ADAPTER_SEARCH_URLS: Dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "yt": "https://www.youtube.com",
    "github": "https://github.com",
    "amazon": "https://www.amazon.com",
    "wikipedia": "https://www.wikipedia.org",
    "wiki": "https://www.wikipedia.org",
    "google": "https://www.google.com",
    "duckduckgo": "https://duckduckgo.com",
    "stackoverflow": "https://stackoverflow.com",
    "reddit": "https://www.reddit.com",
}

_COLOR_HINTS = ("blue", "red", "green", "orange", "yellow", "black", "white", "purple", "grey", "gray")

_HINDI_NOUN_MAP: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:doosra|dusra|doosri|dusri)\b|दूसरा", re.I), "second"),
    (re.compile(r"\b(?:pehla|pehli|pehle)\b|पहला", re.I), "first"),
    (re.compile(r"\b(?:teesra|teesri)\b|तीसरा", re.I), "third"),
    (re.compile(r"लिंक", re.I), "link"),
    (re.compile(r"बटन", re.I), "button"),
    (re.compile(r"वीडियो", re.I), "video"),
    (re.compile(r"अगले\s+पेज|अगला\s+पेज", re.I), "next page"),
    (re.compile(r"पिछले\s+पेज|पिछला\s+पेज", re.I), "previous page"),
)


@dataclass
class BrowserElement:
    """Semantic, accessible descriptor for an interactive webpage element."""

    index: int
    element_id: str
    category: ElementCategory
    tag: str
    role: str
    input_type: str = ""
    text: str = ""
    accessible_name: str = ""
    label: str = ""
    placeholder: str = ""
    title_attr: str = ""
    nearby_heading: str = ""
    href: Optional[str] = None
    visible: bool = True
    enabled: bool = True
    expanded: Optional[bool] = None
    checked: Optional[bool] = None
    bbox: Dict[str, float] = field(default_factory=dict)
    viewport_region: str = "center"
    color_hint: str = ""
    selector: str = ""
    restricted_reason: Optional[str] = None

    @property
    def display_label(self) -> str:
        raw = self.accessible_name or self.text or self.label or self.placeholder or self.title_attr or self.role or self.tag
        return " ".join(raw.split())[:100]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ElementMatchResult:
    """Result of matching a natural-language description against page elements."""

    element: Optional[BrowserElement] = None
    candidates: List[BrowserElement] = field(default_factory=list)
    ambiguous: bool = False
    score: float = 0.0
    reason: str = ""


@dataclass
class BrowserInteractionIntent:
    """Structured Phase 10.4 command extracted from EN/HI/Hinglish text."""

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
    target_query: str = ""
    site_name: Optional[str] = None
    site_url: Optional[str] = None
    search_query: Optional[str] = None
    scroll_direction: Optional[Literal["up", "down", "top", "bottom"]] = None
    media_action: Optional[Literal["play", "pause", "toggle", "mute", "unmute"]] = None
    pagination_dir: Optional[Literal["next", "previous"]] = None
    option_text: Optional[str] = None
    open_in_new_tab: bool = False
    language: str = "en"
    raw_text: str = ""


@dataclass
class BrowserInteractionContext:
    """Conversation-isolated memory of active page structure & recent interactions."""

    session_id: str
    url: str = ""
    title: str = ""
    tab_index: Optional[int] = None
    elements: List[BrowserElement] = field(default_factory=list)
    search_results: List[BrowserElement] = field(default_factory=list)
    last_element: Optional[BrowserElement] = None
    last_search_query: Optional[str] = None
    previous_url: Optional[str] = None
    updated_at_mono: float = field(default_factory=time.monotonic)


_DOM_DISCOVERY_SCRIPT = r"""() => {
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 800;

  function isVisible(el) {
    if (!el || el.nodeType !== 1) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') <= 0.02) {
      return false;
    }
    if (el.closest('[hidden], [aria-hidden="true"]')) return false;
    const rect = el.getBoundingClientRect();
    if (!rect || rect.width < 4 || rect.height < 4) return false;
    return true;
  }

  function colorFromRgb(rgbStr) {
    const m = (rgbStr || '').match(/rgba?\((\d+),\s*(\d+),\s*(\d+)(?:,\s*([\d.]+))?/);
    if (!m) return '';
    const r = parseInt(m[1], 10), g = parseInt(m[2], 10), b = parseInt(m[3], 10);
    const a = m[4] !== undefined ? parseFloat(m[4]) : 1;
    if (a < 0.1) return '';
    if (b > r + 40 && b > g + 20) return 'blue';
    if (r > g + 45 && r > b + 45) return 'red';
    if (g > r + 30 && g > b + 25) return 'green';
    if (r > 200 && g > 110 && g < 190 && b < 90) return 'orange';
    if (r > 200 && g > 200 && b < 110) return 'yellow';
    if (r > 225 && g > 225 && b > 225) return 'white';
    if (r < 45 && g < 45 && b < 45) return 'black';
    return '';
  }

  function findNearbyHeading(el) {
    const sec = el.closest('section, article, main, nav, header, footer, [role="region"], [role="dialog"], ytd-video-renderer, [data-component-type="s-search-result"]');
    if (sec) {
      const h = sec.querySelector('h1, h2, h3, h4');
      if (h && h !== el && !h.contains(el)) return (h.innerText || '').trim().slice(0, 80);
    }
    let cur = el.parentElement;
    for (let i = 0; i < 4 && cur; i++) {
      const prev = cur.previousElementSibling;
      if (prev && /^H[1-6]$/.test(prev.tagName)) return (prev.innerText || '').trim().slice(0, 80);
      cur = cur.parentElement;
    }
    return '';
  }

  function getLabel(el) {
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl) return (lbl.innerText || '').trim();
    }
    const parentLbl = el.closest('label');
    if (parentLbl) return (parentLbl.innerText || '').trim();
    const ariaLab = el.getAttribute('aria-labelledby');
    if (ariaLab) {
      const ref = document.getElementById(ariaLab.split(/\s+/)[0]);
      if (ref) return (ref.innerText || '').trim();
    }
    return '';
  }

  function regionOf(rect) {
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const horiz = cx < vw * 0.33 ? 'left' : (cx > vw * 0.67 ? 'right' : 'center');
    const vert = cy < vh * 0.25 ? 'top' : (cy > vh * 0.75 ? 'bottom' : 'middle');
    return `${vert}-${horiz}`;
  }

  function classify(el, tag, role, inputType, text, placeholder, ariaLabel, href) {
    const combo = `${text} ${ariaLabel} ${placeholder} ${el.className || ''}`.toLowerCase();
    if (tag === 'input' || tag === 'textarea') {
      if (inputType === 'checkbox') return 'checkbox';
      if (inputType === 'radio') return 'radio';
      if (inputType === 'search' || role === 'searchbox' || el.closest('search, [role="search"]') || /\bsearch\b|\bkhoj/.test(combo)) {
        return 'search_input';
      }
      return 'input';
    }
    if (role === 'searchbox') return 'search_input';
    if (tag === 'select' || role === 'combobox' || role === 'listbox') return 'dropdown';
    if (role === 'checkbox') return 'checkbox';
    if (role === 'radio') return 'radio';
    if (role === 'tab') return 'tab';
    if (tag === 'summary' || el.hasAttribute('aria-expanded')) return 'expandable';
    if (/\b(?:play|pause|mute|unmute|fullscreen|volume)\b/.test(combo) && (el.closest('video, .html5-video-player, [class*="player"]') || tag === 'button')) {
      return 'media_control';
    }
    if (/\b(?:next|previous|prev|page\s*\d)\b/.test(combo) && el.closest('nav, [aria-label*="pagin" i], .pagination')) {
      return 'pagination';
    }
    if (el.closest('ytd-video-renderer, [class*="video"]') || (href && (/\/watch\?v=/.test(href) || /\/video/.test(href)))) {
      return 'video_link';
    }
    if (el.closest('[data-result], .result, .g, [data-component-type="s-search-result"], ol.results, main h2 a, main h3 a')) {
      return 'search_result';
    }
    if (el.closest('nav, header, [role="navigation"]') && (tag === 'a' || tag === 'button')) {
      if (/menu|hamburger|navigation/.test(combo)) return 'nav_menu';
    }
    if (tag === 'a' || role === 'link') return 'link';
    return 'button';
  }

  const candidateSel = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'textarea',
    'select',
    'summary',
    '[role="button"]',
    '[role="link"]',
    '[role="tab"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="combobox"]',
    '[role="searchbox"]',
    '[role="menuitem"]',
    '[aria-expanded]',
  ].join(', ');

  const seen = new Set();
  const out = [];
  const nodes = document.querySelectorAll(candidateSel);
  let counter = 0;

  for (const el of nodes) {
    if (seen.has(el)) continue;
    seen.add(el);
    if (!isVisible(el)) continue;
    const tag = (el.tagName || '').toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const inputType = (el.getAttribute('type') || '').toLowerCase();
    const ariaLabel = (el.getAttribute('aria-label') || '').trim();
    const placeholder = (el.getAttribute('placeholder') || '').trim();
    const titleAttr = (el.getAttribute('title') || '').trim();
    const label = getLabel(el);
    const rawText = tag === 'select'
      ? Array.from(el.options || []).slice(0, 6).map(o => o.text).join(', ')
      : (el.innerText || el.value || '').trim();
    const text = rawText.replace(/\s+/g, ' ').slice(0, 140);
    const accessibleName = (ariaLabel || label || text || titleAttr || placeholder).replace(/\s+/g, ' ').slice(0, 140);
    if (!accessibleName && tag !== 'input' && tag !== 'select') continue;

    const rect = el.getBoundingClientRect();
    const href = el.getAttribute('href') || null;
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    const expandedAttr = el.getAttribute('aria-expanded');
    const expanded = expandedAttr === 'true' ? true : (expandedAttr === 'false' ? false : (tag === 'summary' && el.parentElement ? Boolean(el.parentElement.open) : null));
    const checked = (inputType === 'checkbox' || inputType === 'radio' || role === 'checkbox' || role === 'radio')
      ? Boolean(el.checked || el.getAttribute('aria-checked') === 'true')
      : null;

    counter += 1;
    const jid = `j-el-${counter}`;
    el.setAttribute('data-jarvis-id', jid);
    const style = window.getComputedStyle(el);
    const colorHint = colorFromRgb(style.backgroundColor) || colorFromRgb(style.color);

    out.push({
      index: counter,
      element_id: jid,
      category: classify(el, tag, role, inputType, text, placeholder, ariaLabel, href),
      tag,
      role: role || (tag === 'a' ? 'link' : (tag === 'button' ? 'button' : tag)),
      input_type: inputType,
      text,
      accessible_name: accessibleName,
      label,
      placeholder,
      title_attr: titleAttr,
      nearby_heading: findNearbyHeading(el),
      href,
      visible: true,
      enabled: !disabled,
      expanded,
      checked,
      bbox: {
        x: Math.round(rect.left),
        y: Math.round(rect.top),
        width: Math.round(rect.width),
        height: Math.round(rect.height),
      },
      viewport_region: regionOf(rect),
      color_hint: colorHint,
      selector: `[data-jarvis-id="${jid}"]`,
    });
    if (out.length >= 160) break;
  }
  return out;
}"""


def _check_element_safety(el: BrowserElement, user_query: str = "") -> Optional[str]:
    """Return a clear block reason if element or action falls outside safe Phase 10.4 boundaries."""
    if not el.visible:
        return f"Element '{el.display_label}' is hidden and blocked for safety."
    if el.input_type in ("password", "file"):
        return f"Interacting with '{el.input_type}' inputs is restricted in Phase 10.4."

    text_blob = " ".join(
        p for p in (el.accessible_name, el.text, el.label, el.placeholder, el.title_attr, el.href or "") if p
    )
    if _UNSAFE_ACTION_RE.search(text_blob):
        return f"Action on '{el.display_label}' looks sensitive (payments, credentials, messages, account changes, or downloads) and is disabled in Phase 10.4."
    if user_query and _UNSAFE_ACTION_RE.search(user_query):
        return "Requested action involves payments, credentials, messaging, legal consent, uploads, or executable downloads outside Phase 10.4."
    return None


def _normalize_match_str(text: str) -> str:
    work = text or ""
    for pat, repl in _HINDI_NOUN_MAP:
        work = pat.sub(f" {repl} ", work)
    work = re.sub(r"[^a-zA-Z0-9\s]", " ", work.lower())
    return " ".join(work.split())


def discover_elements_from_raw(raw_items: Sequence[Dict[str, Any]], *, page_url: str = "") -> List[BrowserElement]:
    """Normalize raw DOM descriptor dicts into typed BrowserElement instances with URL safety checks."""
    out: List[BrowserElement] = []
    for idx, item in enumerate(raw_items or [], start=1):
        raw_href = item.get("href")
        safe_href: Optional[str] = None
        if isinstance(raw_href, str) and raw_href.strip():
            joined = urllib.parse.urljoin(page_url, raw_href.strip()) if page_url else raw_href.strip()
            try:
                safe_href = validate_safe_url(joined)
            except BlockedActionError:
                safe_href = None
        el = BrowserElement(
            index=int(item.get("index") or idx),
            element_id=str(item.get("element_id") or f"j-el-{idx}"),
            category=item.get("category") or "button",
            tag=str(item.get("tag") or "button"),
            role=str(item.get("role") or "button"),
            input_type=str(item.get("input_type") or ""),
            text=str(item.get("text") or ""),
            accessible_name=str(item.get("accessible_name") or ""),
            label=str(item.get("label") or ""),
            placeholder=str(item.get("placeholder") or ""),
            title_attr=str(item.get("title_attr") or ""),
            nearby_heading=str(item.get("nearby_heading") or ""),
            href=safe_href,
            visible=bool(item.get("visible", True)),
            enabled=bool(item.get("enabled", True)),
            expanded=item.get("expanded"),
            checked=item.get("checked"),
            bbox=dict(item.get("bbox") or {}),
            viewport_region=str(item.get("viewport_region") or "center"),
            color_hint=str(item.get("color_hint") or ""),
            selector=str(item.get("selector") or f"[data-jarvis-id='j-el-{idx}']"),
        )
        el.restricted_reason = _check_element_safety(el)
        out.append(el)
    return out


async def discover_interactive_elements(page: Any) -> List[BrowserElement]:
    """Extract visible interactive DOM/ARIA elements from an active Playwright page."""
    last_exc: Optional[Exception] = None
    for _attempt in range(3):
        try:
            raw = await page.evaluate(_DOM_DISCOVERY_SCRIPT)
            return discover_elements_from_raw(raw, page_url=getattr(page, "url", "") or "")
        except Exception as exc:
            last_exc = exc
            if "execution context was destroyed" in str(exc).lower() or "navigating" in str(exc).lower():
                try:
                    await page.wait_for_load_state("domcontentloaded", timeout=4000)
                except Exception:
                    pass
                await asyncio.sleep(0.3)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return []


def _extract_ordinal(query_norm: str) -> Optional[int]:
    for word, idx in _ORDINAL_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", query_norm):
            return idx
    return None


def match_elements(
    query: str,
    elements: Sequence[BrowserElement],
    *,
    last_element: Optional[BrowserElement] = None,
    prefer_category: Optional[str] = None,
) -> ElementMatchResult:
    """Match a natural-language element description semantically with ordinal, context, and ambiguity guards."""
    visible_els = [e for e in elements if e.visible]
    if not visible_els:
        return ElementMatchResult(reason="No visible interactive elements were found on the current page.")

    norm_q = _normalize_match_str(query)
    if not norm_q:
        return ElementMatchResult(reason="Empty element query.")

    # Ordinal selection over category lists ("click the first search result", "select the second video", "open the first one")
    ordinal_idx = _extract_ordinal(norm_q)
    wants_result_cat = any(w in norm_q.split() for w in ("result", "results"))
    wants_video_cat = any(w in norm_q.split() for w in ("video", "videos"))
    wants_link_cat = any(w in norm_q.split() for w in ("link", "links", "one"))

    if ordinal_idx is not None:
        pool: List[BrowserElement] = []
        if wants_video_cat:
            pool = [e for e in visible_els if e.category == "video_link"]
            if not pool:
                pool = [e for e in visible_els if e.tag == "a" and e.href and ("watch" in e.href or len(e.display_label) >= 12)]
        elif wants_result_cat or prefer_category == "search_result":
            pool = [e for e in visible_els if e.category in ("search_result", "video_link")]
            if not pool:
                pool = [e for e in visible_els if e.tag == "a" and e.href and e.bbox.get("y", 0) > 100]
        elif wants_link_cat:
            pool = [e for e in visible_els if e.tag == "a" and e.href]

        if pool:
            if ordinal_idx < len(pool):
                chosen = pool[ordinal_idx]
                return ElementMatchResult(
                    element=chosen,
                    candidates=[chosen],
                    ambiguous=False,
                    score=15.0,
                    reason=f"Matched ordinal #{ordinal_idx + 1} in {chosen.category}",
                )
            return ElementMatchResult(
                reason=f"Only {len(pool)} matching item(s) found, so item #{ordinal_idx + 1} is not available."
            )

    # Spatial / color modifiers
    requested_colors = [c for c in _COLOR_HINTS if re.search(rf"\b{c}\b", norm_q)]
    wants_top_right = "top right" in norm_q
    wants_top_left = "top left" in norm_q
    wants_above = "above" in norm_q and last_element is not None
    wants_below = "below" in norm_q and last_element is not None
    wants_hamburger = any(k in norm_q for k in ("three lines", "hamburger", "navigation menu", "nav menu"))

    # Strip boilerplate command/role words so semantic name matching shines
    stop = {
        "click", "press", "tap", "open", "select", "choose", "expand", "collapse", "hover",
        "the", "a", "an", "on", "to", "in", "this", "that", "button", "link", "section",
        "tab", "page", "menu", "icon", "option", "please", "karo", "par", "pe", "kholo",
        "is", "ka", "ki", "ke", "me", "mein", "website", "webpage", "frequently", "asked",
        "questions", "above", "below",
    }
    raw_tokens = norm_q.split()
    core_tokens = [t for t in raw_tokens if t not in stop and t not in _COLOR_HINTS]
    if "frequently asked questions" in norm_q:
        core_tokens.extend(["faq", "frequently", "asked", "questions"])
    core_phrase = " ".join(core_tokens).strip() or norm_q

    role_boost_cats: set[str] = set()
    if prefer_category:
        role_boost_cats.add(prefer_category)
    if "button" in raw_tokens:
        role_boost_cats.add("button")
    if "link" in raw_tokens:
        role_boost_cats.update(("link", "search_result"))
    if "tab" in raw_tokens:
        role_boost_cats.add("tab")
    if "menu" in raw_tokens:
        role_boost_cats.update(("nav_menu", "button"))
    if "checkbox" in raw_tokens:
        role_boost_cats.add("checkbox")
    if "dropdown" in raw_tokens:
        role_boost_cats.add("dropdown")

    scored: List[Tuple[float, BrowserElement]] = []
    for el in visible_els:
        hay_label = _normalize_match_str(el.accessible_name or el.text or el.label)
        hay_heading = _normalize_match_str(el.nearby_heading)
        hay_title = _normalize_match_str(el.title_attr or el.placeholder)
        combined = " ".join(x for x in (hay_label, hay_title, hay_heading) if x)
        if not combined and not wants_hamburger and not wants_top_right:
            continue

        score = 0.0
        if hay_label == core_phrase:
            score += 14.0
        elif core_phrase and core_phrase in hay_label:
            score += 9.5
        elif hay_label and hay_label in core_phrase and len(hay_label) >= 3:
            score += 7.0

        # Token overlap & fuzzy ratio
        hay_toks = set(combined.split())
        if core_tokens:
            hits = sum(1 for tok in core_tokens if tok in hay_toks or any(tok in ht for ht in hay_toks))
            if hits > 0:
                score += (hits / len(core_tokens)) * 6.5
            fuzz = difflib.SequenceMatcher(None, core_phrase, hay_label).ratio() if hay_label else 0.0
            if fuzz >= 0.72:
                score += fuzz * 4.5

        if role_boost_cats and el.category in role_boost_cats:
            score += 2.0
        if requested_colors and el.color_hint in requested_colors:
            score += 3.5
        elif requested_colors and el.color_hint and el.color_hint not in requested_colors:
            score -= 2.0

        if wants_top_right and el.viewport_region == "top-right":
            score += 4.5
        if wants_top_left and el.viewport_region == "top-left":
            score += 4.5
        if wants_hamburger and (el.category == "nav_menu" or any(w in hay_label for w in ("menu", "navigation"))):
            score += 5.5
        if wants_above and last_element is not None:
            dy = last_element.bbox.get("y", 0) - el.bbox.get("y", 0)
            if dy > 0 and el.element_id != last_element.element_id:
                score += 4.5 + (4.0 / (1.0 + (dy / 100.0)))
        if wants_below and last_element is not None:
            dy = el.bbox.get("y", 0) - last_element.bbox.get("y", 0)
            if dy > 0 and el.element_id != last_element.element_id:
                score += 4.5 + (4.0 / (1.0 + (dy / 100.0)))

        # Prefer active/enabled elements strongly
        if not el.enabled:
            score -= 1.5

        if score >= 3.2:
            scored.append((score, el))

    if not scored:
        return ElementMatchResult(reason=f"Could not find a visible element matching '{query}'.")

    scored.sort(key=lambda x: (-x[0], x[1].index))
    top_score, top_el = scored[0]

    # Ambiguity guard: ask short clarification instead of blindly guessing when top 2 tie closely
    if len(scored) >= 2 and not (wants_above or wants_below):
        second_score, second_el = scored[1]
        if (top_score - second_score) <= 0.8 and (
            top_el.display_label.lower() == second_el.display_label.lower()
            or abs(top_score - second_score) <= 0.45
        ):
            cands = [el for sc, el in scored[:3] if (top_score - sc) <= 1.2]
            return ElementMatchResult(
                candidates=cands,
                ambiguous=True,
                score=top_score,
                reason="Multiple matching elements found on the page.",
            )

    return ElementMatchResult(
        element=top_el,
        candidates=[sc[1] for sc in scored[:3]],
        ambiguous=False,
        score=top_score,
        reason="Matched element cleanly.",
    )


def _strip_wake_words(text: str) -> str:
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


def _infer_interaction_lang(text: str) -> str:
    if re.search(r"[\u0900-\u097F]", text):
        return "hi"
    low = text.lower()
    if any(w in low for w in ("karo", "kardo", "kar do", "kholo", "jao", "thoda", "neeche", "upar", "doosra", "dusra", "pehla", "is ")):
        return "hinglish"
    return "en"


def detect_browser_interaction_intent(
    text: str,
    *,
    has_attachments: bool = False,
    has_active_browser_page: bool = False,
    has_search_results_context: bool = False,
) -> Optional[BrowserInteractionIntent]:
    """Deterministically parse EN/HI/Hinglish Phase 10.4 navigation & element interaction commands."""
    if has_attachments:
        return None
    stripped = _strip_wake_words(text)
    if not stripped or len(stripped) > 220:
        return None
    low = stripped.lower()
    lang = _infer_interaction_lang(stripped)

    # 1. Website-specific search ("Open YouTube and search for ML", "Search GitHub for Python", "YouTube kholo aur Python tutorial search karo")
    m_open_and_search = re.search(
        r"^(?:(?:open|visit|go\s+to)\s+(?P<site1>[a-zA-Z0-9._-]{2,30})\s+and\s+search(?:\s+for)?\s+(?P<q1>.+)|"
        r"(?P<site2>[a-zA-Z0-9._-]{2,30})\s+(?:kholo|open\s+karo)\s+(?:aur|and)\s+(?P<q2>.+?)\s+search\s*(?:karo|kardo)?)$",
        stripped,
        re.IGNORECASE,
    )
    if m_open_and_search:
        site_raw = (m_open_and_search.group("site1") or m_open_and_search.group("site2") or "").strip().lower()
        q_raw = (m_open_and_search.group("q1") or m_open_and_search.group("q2") or "").strip()
        site_url = _SITE_ADAPTER_SEARCH_URLS.get(site_raw) or (
            f"https://{site_raw}" if "." in site_raw else None
        )
        if site_url and q_raw:
            return BrowserInteractionIntent(
                action="site_search",
                site_name=site_raw.title(),
                site_url=site_url,
                search_query=q_raw,
                language=lang,
                raw_text=stripped,
            )

    m_site_search = re.search(
        r"^search\s+(?:on\s+)?(?P<site>[a-zA-Z0-9._-]{2,30})\s+(?:for|about)\s+(?P<q>.+)$",
        stripped,
        re.IGNORECASE,
    )
    if m_site_search:
        site_raw = m_site_search.group("site").strip().lower()
        q_raw = m_site_search.group("q").strip()
        site_url = _SITE_ADAPTER_SEARCH_URLS.get(site_raw) or (
            f"https://{site_raw}" if "." in site_raw else None
        )
        if site_url and q_raw:
            return BrowserInteractionIntent(
                action="site_search",
                site_name=site_raw.title(),
                site_url=site_url,
                search_query=q_raw,
                language=lang,
                raw_text=stripped,
            )

    # Search inside the active opened website ("Search for DSA tutorials")
    if has_active_browser_page:
        m_cur_search = re.search(r"^search(?:\s+here|\s+this\s+site)?\s+(?:for|about)?\s*(?P<q>.+)$", stripped, re.IGNORECASE)
        if m_cur_search and "web" not in low and "internet" not in low and "google" not in low:
            q_val = m_cur_search.group("q").strip()
            if q_val and len(q_val.split()) <= 10:
                return BrowserInteractionIntent(
                    action="site_search",
                    search_query=q_val,
                    language=lang,
                    raw_text=stripped,
                )

    # Remaining commands operate on the active managed browser page
    if not has_active_browser_page:
        return None

    # 2. Scrolling & section scroll ("Thoda neeche scroll karo", "Upar jao", "Scroll to the top/bottom", "Scroll to pricing section")
    if re.search(r"\b(?:scroll\s+(?:to\s+)?(?:the\s+)?top|top\s+par\s+jao|sabse\s+upar)\b", low):
        return BrowserInteractionIntent(action="scroll", scroll_direction="top", language=lang, raw_text=stripped)
    if re.search(r"\b(?:scroll\s+(?:to\s+)?(?:the\s+)?bottom|bottom\s+par\s+jao|sabse\s+neeche)\b", low):
        return BrowserInteractionIntent(action="scroll", scroll_direction="bottom", language=lang, raw_text=stripped)
    if re.search(
        r"(?:scroll\s+down|(?:thoda\s+|thora\s+)?(?:neeche|niche)\s+(?:scroll\s+)?(?:karo|jao)|^down$)",
        low,
    ):
        return BrowserInteractionIntent(action="scroll", scroll_direction="down", language=lang, raw_text=stripped)
    if re.search(
        r"(?:scroll\s+up|(?:thoda\s+|thora\s+)?(?:upar|oopar)\s+(?:scroll\s+)?(?:karo|jao)|^up$)",
        low,
    ):
        return BrowserInteractionIntent(action="scroll", scroll_direction="up", language=lang, raw_text=stripped)

    m_sec = re.search(r"^scroll\s+to\s+(?:the\s+)?(?P<sec>.+?)(?:\s+section)?$", stripped, re.IGNORECASE)
    if m_sec:
        return BrowserInteractionIntent(
            action="scroll_to_section",
            target_query=m_sec.group("sec").strip(),
            language=lang,
            raw_text=stripped,
        )

    # 3. Media controls ("Pause it", "Play the video", "Video pause kar do", "Resume video")
    if re.search(r"\b(?:pause|stop)\s+(?:the\s+)?(?:video|audio|media|playback|it)\b|\bvideo\s+pause\s*(?:kar\s*do|karo|kardo)?\b", low):
        return BrowserInteractionIntent(action="media", media_action="pause", language=lang, raw_text=stripped)
    if re.search(r"\b(?:play|resume|unpause|start)\s+(?:the\s+)?(?:video|audio|media|playback|it)\b|\bvideo\s+(?:play|chalu)\s*(?:kar\s*do|karo|kardo)?\b", low):
        return BrowserInteractionIntent(action="media", media_action="play", language=lang, raw_text=stripped)

    # 4. Pagination ("Go to the next page", "Next page", "अगले पेज पर जाओ")
    if re.search(r"(?:\bnext\s+page\b|\bagl[ae]\s+page\b|अगले\s+पेज|अगला\s+पेज)", low):
        return BrowserInteractionIntent(action="pagination", pagination_dir="next", target_query="next", language=lang, raw_text=stripped)
    if re.search(r"(?:\bprevious\s+page\b|\bpichl[ae]\s+page\b|पिछले\s+पेज|पिछला\s+पेज)", low) and "back" not in low:
        return BrowserInteractionIntent(action="pagination", pagination_dir="previous", target_query="previous", language=lang, raw_text=stripped)

    # 5. Visual navigation fallback cues ("Click the icon beside the search bar", "top-right corner", "three lines")
    if re.search(
        r"(?:\bbeside\s+the\b|\bnext\s+to\s+the\b|\btop[- ]right\b|\btop[- ]left\b|\bbottom[- ]right\b|"
        r"\bthree\s+lines\b|\bhamburger\b|\brepresented\s+by\b|\bicon\s+(?:near|at|on|in)\b)",
        low,
    ):
        return BrowserInteractionIntent(action="visual_interact", target_query=stripped, language=lang, raw_text=stripped)

    # 6. Expand / collapse / menu / select filter / hover / click
    if re.search(r"^(?:hover(?:\s+over)?)\s+(?P<t>.+)$", stripped, re.IGNORECASE):
        t = re.sub(r"^(?:hover(?:\s+over)?)\s+", "", stripped, flags=re.IGNORECASE).strip()
        return BrowserInteractionIntent(action="hover", target_query=t, language=lang, raw_text=stripped)

    if re.search(r"^(?:expand|show\s+more)\s+(?P<t>.+)$", stripped, re.IGNORECASE):
        t = re.sub(r"^(?:expand|show\s+more)\s+", "", stripped, flags=re.IGNORECASE).strip()
        return BrowserInteractionIntent(action="expand", target_query=t, language=lang, raw_text=stripped)

    if re.search(r"^(?:collapse)\s+(?P<t>.+)$", stripped, re.IGNORECASE):
        t = re.sub(r"^collapse\s+", "", stripped, flags=re.IGNORECASE).strip()
        return BrowserInteractionIntent(action="collapse", target_query=t, language=lang, raw_text=stripped)

    if re.search(r"(?:open|show)\s+(?:the\s+)?(?:navigation|nav|hamburger)\s+menu", low):
        return BrowserInteractionIntent(action="open_menu", target_query="navigation menu", language=lang, raw_text=stripped)

    m_sel_opt = re.search(r"^(?:select|choose|filter\s+by)\s+(?P<opt>.+?)\s+(?:in|from)\s+(?P<dd>.+)$", stripped, re.IGNORECASE)
    if m_sel_opt:
        return BrowserInteractionIntent(
            action="select_option",
            option_text=m_sel_opt.group("opt").strip(),
            target_query=m_sel_opt.group("dd").strip(),
            language=lang,
            raw_text=stripped,
        )

    # Avoid stealing Phase 10.2 search-result opens if active search list wasn't on a webpage, UNLESS page has interactive results/videos
    m_click = re.search(
        r"^(?:click(?:\s+on)?|press|tap(?:\s+on)?|select|choose|open|kholo)\s+(?P<t>.+)$|"
        r"^(?P<t_hi>.+?)\s+(?:par\s+click\s*(?:karo|kardo)?|kholo|खोलो)$",
        stripped,
        re.IGNORECASE,
    )
    if m_click:
        target = (m_click.group("t") or m_click.group("t_hi") or "").strip()
        target_low = target.lower()
        # Let Phase 10.1 desktop/browser navigation handle standalone tabs, explicit URLs, or known top-level apps
        if target_low in ("browser", "a new tab", "new tab", "tab", "chrome", "google chrome", "safari"):
            return None
        if re.search(r"\b(?:and\s+(?:summarize|summarise|read|explain)|summarize|summarise|read)\b", target_low):
            return None
        if target_low.endswith(" tab") or re.match(r"^(?:the\s+)?(?:first|second|third)\s+search\s+result$", target_low) and has_search_results_context:
            return None
        if re.match(r"^(?:https?://|www\.)", target_low):
            return None
        # Also remove trailing "instead" for context switch ("Open the first one instead")
        target = re.sub(r"\s+instead$", "", target, flags=re.IGNORECASE).strip()
        in_new_tab = "in a new tab" in target_low or "in new tab" in target_low
        target = re.sub(r"\s+in\s+(?:a\s+)?new\s+tab$", "", target, flags=re.IGNORECASE).strip()
        return BrowserInteractionIntent(
            action="click",
            target_query=target,
            open_in_new_tab=in_new_tab,
            language=lang,
            raw_text=stripped,
        )

    return None


class BrowserInteractionService:
    """Executes verified, safe Playwright interactions with stale recovery and vision fallback."""

    def __init__(self, *, vision: Optional["VisionEngine"] = None) -> None:
        self.vision = vision
        self._contexts: OrderedDict[str, BrowserInteractionContext] = OrderedDict()
        self._status_callbacks: Dict[str, Callable[[str], None]] = {}

    def set_status_callback(self, session_id: str, cb: Optional[Callable[[str], None]]) -> None:
        if cb is None:
            self._status_callbacks.pop(session_id, None)
        else:
            self._status_callbacks[session_id] = cb

    def get_context(self, session_id: str) -> Optional[BrowserInteractionContext]:
        return self._contexts.get(session_id)

    def clear_all(self) -> None:
        self._contexts.clear()

    def _save_context(self, ctx: BrowserInteractionContext) -> None:
        self._contexts[ctx.session_id] = ctx
        self._contexts.move_to_end(ctx.session_id)
        while len(self._contexts) > 24:
            self._contexts.popitem(last=False)

    async def _active_page(self) -> Tuple[Any, int]:
        mgr = get_browser_manager()
        status = await mgr.availability_status()
        if not status.get("running") or not status.get("tab_count"):
            raise RuntimeError("No managed browser page is open yet.")
        context = await mgr._ensure_context()
        return await mgr._resolve_active_page(context)

    async def refresh_context(self, session_id: str, page: Any, tab_index: int) -> BrowserInteractionContext:
        from jarvis.tools.browser_policy import get_browser_security_policy

        url = getattr(page, "url", "") or ""
        if url and url != "about:blank":
            get_browser_security_policy().validate_public_url(url)
        title = ""
        try:
            title = (await page.title()) or ""
        except Exception:
            pass
        els = await discover_interactive_elements(page)
        prev = self._contexts.get(session_id)
        prev_url = prev.url if (prev and prev.url != url) else (prev.previous_url if prev else None)
        sr_list = [e for e in els if e.category in ("search_result", "video_link")]
        ctx = BrowserInteractionContext(
            session_id=session_id,
            url=url,
            title=title,
            tab_index=tab_index,
            elements=els,
            search_results=sr_list,
            last_element=None if (prev and prev.url != url) else (prev.last_element if prev else None),
            last_search_query=prev.last_search_query if prev else None,
            previous_url=prev_url,
        )
        self._save_context(ctx)
        return ctx

    @staticmethod
    async def _capture_page_snapshot(page: Any) -> Dict[str, Any]:
        try:
            scroll_y = await page.evaluate("() => Math.round(window.scrollY || 0)")
            text_len = await page.evaluate("() => (document.body ? document.body.innerText.length : 0)")
        except Exception:
            scroll_y = 0
            text_len = 0
        title = ""
        try:
            title = (await page.title()) or ""
        except Exception:
            pass
        return {
            "url": getattr(page, "url", "") or "",
            "title": title,
            "scroll_y": int(scroll_y or 0),
            "text_len": int(text_len or 0),
        }

    async def _locate_and_click_with_recovery(
        self,
        page: Any,
        el: BrowserElement,
        *,
        open_in_new_tab: bool = False,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """Safely locate, verify visibility/enabledness, click once (with 1 stale retry), and verify outcome."""
        if _UNSAFE_ACTION_RE.search(f"{el.accessible_name} {el.text} {el.href or ''}"):
            raise BlockedActionError(f"Blocked unsafe interaction target '{el.display_label}'.")

        before = await self._capture_page_snapshot(page)
        locator = page.locator(el.selector).first
        # Recover if DOM shifted since discovery
        try:
            count = await locator.count()
        except Exception:
            count = 0
        if count == 0:
            fresh_els = await discover_interactive_elements(page)
            rematched = match_elements(el.display_label, fresh_els)
            if rematched.element is None:
                return False, f"Element '{el.display_label}' is no longer present on the page.", {}
            el = rematched.element
            locator = page.locator(el.selector).first

        if not await locator.is_visible():
            return False, f"Element '{el.display_label}' is not visible.", {}
        if not await locator.is_enabled():
            return False, f"'{el.display_label}' is currently disabled.", {}

        await locator.scroll_into_view_if_needed(timeout=4000)

        # If target has a safe href and open_in_new_tab requested, open cleanly via BrowserManager
        if open_in_new_tab and el.href:
            validate_public_web_url(el.href)
            mgr = get_browser_manager()
            info = await mgr.new_tab(el.href)
            return True, f"Opened {el.display_label} in a new tab.", info

        try:
            if el.href:
                validate_public_web_url(el.href)
        except BlockedActionError:
            raise

        await locator.click(timeout=8000)
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=4000)
        except Exception:
            pass
        await asyncio.sleep(0.35)

        after = await self._capture_page_snapshot(page)
        if after["url"] and after["url"] != "about:blank":
            validate_public_web_url(after["url"])

        changed = (
            after["url"] != before["url"]
            or after["title"] != before["title"]
            or abs(after["scroll_y"] - before["scroll_y"]) > 20
            or abs(after["text_len"] - before["text_len"]) > 12
        )
        return True, "", {"before": before, "after": after, "verified_change": changed, "element": el}

    async def execute_intent(
        self,
        session_id: str,
        intent: BrowserInteractionIntent,
        *,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Run a Phase 10.4 intent end-to-end with verification, recovery, and security checks."""
        t0 = time.monotonic()

        def _emit(msg: str) -> None:
            if on_status is not None:
                on_status(msg)
            cb = self._status_callbacks.get(session_id)
            if cb is not None:
                try:
                    cb(msg)
                except Exception:
                    pass

        # Security pre-check on explicit user text
        if _UNSAFE_ACTION_RE.search(intent.raw_text):
            raise BlockedActionError(
                "This action involves purchases, payments, credentials, messaging, legal consent, uploads, or executable downloads, which are blocked in Phase 10.4."
            )

        # 1. Website-specific safe search workflow
        if intent.action == "site_search":
            return await self._run_site_search(session_id, intent, on_status=_emit, started_at=t0)

        page, tab_idx = await self._active_page()
        _emit("Understanding webpage...")
        ctx = await self.refresh_context(session_id, page, tab_idx)

        # 2. Scroll / section navigation
        if intent.action == "scroll":
            before_y = await page.evaluate("() => Math.round(window.scrollY || 0)")
            if intent.scroll_direction == "top":
                await page.evaluate("() => window.scrollTo({top: 0, behavior: 'instant'})")
            elif intent.scroll_direction == "bottom":
                await page.evaluate("() => window.scrollTo({top: document.body.scrollHeight, behavior: 'instant'})")
            elif intent.scroll_direction == "up":
                await page.evaluate("() => window.scrollBy(0, -Math.max(420, Math.round(window.innerHeight * 0.65)))")
            else:
                await page.evaluate("() => window.scrollBy(0, Math.max(420, Math.round(window.innerHeight * 0.65)))")
            await asyncio.sleep(0.15)
            after_y = await page.evaluate("() => Math.round(window.scrollY || 0)")
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": (
                    f"Scrolled to the {intent.scroll_direction}."
                    if intent.scroll_direction in ("top", "bottom")
                    else ("Already at the edge of the page." if after_y == before_y else f"Scrolled {intent.scroll_direction}.")
                ),
                "url": ctx.url,
                "title": ctx.title,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        if intent.action == "scroll_to_section":
            _emit("Locating element...")
            found = await page.evaluate(
                """(q) => {
                    const qLow = (q || '').toLowerCase();
                    const els = document.querySelectorAll('h1, h2, h3, h4, section, [id]');
                    for (const el of els) {
                        const txt = (el.innerText || el.getAttribute('aria-label') || el.id || '').toLowerCase();
                        if (txt && txt.includes(qLow)) {
                            el.scrollIntoView({behavior: 'instant', block: 'start'});
                            return (el.innerText || el.id || q).trim().slice(0, 80);
                        }
                    }
                    return null;
                }""",
                intent.target_query,
            )
            if not found:
                return {
                    "success": False,
                    "verified": False,
                    "message": f"I couldn't find a section matching '{intent.target_query}' on this page.",
                    "url": ctx.url,
                }
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": f"Scrolled to the '{found}' section.",
                "url": ctx.url,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        # 3. Ordinary media controls (HTML5 <video>/<audio> first, fallback to player button)
        if intent.action == "media":
            _emit("Verifying action...")
            desired = intent.media_action or "toggle"
            media_state = await page.evaluate(
                """(mode) => {
                    const vids = Array.from(document.querySelectorAll('video, audio'));
                    if (vids.length === 0) return {found: false};
                    const m = vids[0];
                    const wasPaused = Boolean(m.paused);
                    if (mode === 'pause') m.pause();
                    else if (mode === 'play') { try { m.play(); } catch (e) {} }
                    else { if (wasPaused) { try { m.play(); } catch (e) {} } else m.pause(); }
                    return {found: true, wasPaused, nowPaused: Boolean(m.paused)};
                }""",
                desired,
            )
            if media_state.get("found"):
                paused_now = bool(media_state.get("nowPaused"))
                msg = "The video is paused." if paused_now else "Playback resumed."
                _emit("Action completed")
                return {
                    "success": True,
                    "verified": True,
                    "message": msg,
                    "url": ctx.url,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
            # Fallback to visible media control button
            match = match_elements(desired, [e for e in ctx.elements if e.category == "media_control"] or ctx.elements)
            if match.element is None:
                return {"success": False, "verified": False, "message": "No active media player found on this page."}
            ok, err, details = await self._locate_and_click_with_recovery(page, match.element)
            if not ok:
                return {"success": False, "verified": False, "message": err}
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": f"Triggered media control '{match.element.display_label}'.",
                "url": ctx.url,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        # 4. Visual navigation fallback ("icon beside search bar", "top-right corner", "three lines")
        if intent.action == "visual_interact":
            _emit("Locating element...")
            match = match_elements(intent.target_query, ctx.elements, last_element=ctx.last_element)
            if (match.element is None or match.score < 5.0) and self.vision is not None:
                vis_label = await self._vision_identify_target(page, intent.target_query)
                if vis_label:
                    match = match_elements(vis_label, ctx.elements, last_element=ctx.last_element)
            if match.ambiguous:
                opts = ", ".join(f"'{c.display_label}'" for c in match.candidates[:3])
                return {
                    "success": False,
                    "verified": False,
                    "needs_clarification": True,
                    "message": f"I found {len(match.candidates)} matching controls: {opts}. Which one would you like me to select?",
                }
            if match.element is None:
                return {
                    "success": False,
                    "verified": False,
                    "message": f"I couldn't identify '{intent.target_query}' confidently on this page. Could you clarify its label or position?",
                }
            check = _check_element_safety(match.element, intent.raw_text)
            if check:
                raise BlockedActionError(check)
            _emit("Verifying action...")
            ok, err, _det = await self._locate_and_click_with_recovery(page, match.element)
            if not ok:
                return {"success": False, "verified": False, "message": err}
            await self.refresh_context(session_id, page, tab_idx)
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": f"Clicked '{match.element.display_label}'.",
                "url": getattr(page, "url", ctx.url),
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        # 5. Hover / Expand / Collapse / Menu / Select / Pagination / Click
        _emit("Locating element...")
        prefer_cat: Optional[str] = None
        if intent.action == "pagination":
            prefer_cat = "pagination"
        elif intent.action == "open_menu":
            prefer_cat = "nav_menu"
        elif intent.action == "select_option":
            prefer_cat = "dropdown"
        elif intent.action in ("expand", "collapse"):
            prefer_cat = "expandable"

        match = match_elements(
            intent.target_query,
            ctx.elements,
            last_element=ctx.last_element,
            prefer_category=prefer_cat,
        )
        if match.ambiguous:
            opts = " or ".join(f"'{c.display_label}'" for c in match.candidates[:2])
            return {
                "success": False,
                "verified": False,
                "needs_clarification": True,
                "message": f"I found multiple matching elements: {opts}. Which one would you like me to select?",
            }
        if match.element is None:
            return {"success": False, "verified": False, "message": match.reason}

        target_el = match.element
        safety_err = _check_element_safety(target_el, intent.raw_text)
        if safety_err:
            raise BlockedActionError(safety_err)
        if not target_el.enabled:
            return {"success": False, "verified": False, "message": f"'{target_el.display_label}' is currently disabled."}

        if intent.action == "hover":
            _emit("Verifying action...")
            loc = page.locator(target_el.selector).first
            await loc.scroll_into_view_if_needed(timeout=4000)
            await loc.hover(timeout=5000)
            ctx.last_element = target_el
            self._save_context(ctx)
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": f"Hovered over '{target_el.display_label}'.",
                "url": ctx.url,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        if intent.action == "select_option":
            _emit("Verifying action...")
            loc = page.locator(target_el.selector).first
            if target_el.tag == "select":
                await loc.select_option(label=intent.option_text or "", timeout=6000)
                _emit("Action completed")
                return {
                    "success": True,
                    "verified": True,
                    "message": f"Selected '{intent.option_text}' in '{target_el.display_label}'.",
                    "url": ctx.url,
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
                }
            # Open ARIA dropdown/combobox then pick option
            await loc.click(timeout=5000)
            await asyncio.sleep(0.2)
            opt_loc = page.get_by_role("option", name=re.compile(re.escape(intent.option_text or ""), re.I)).first
            await opt_loc.click(timeout=5000)
            _emit("Action completed")
            return {
                "success": True,
                "verified": True,
                "message": f"Selected '{intent.option_text}'.",
                "url": ctx.url,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
            }

        if intent.action == "pagination":
            _emit("Navigating to next page..." if intent.pagination_dir == "next" else "Navigating to previous page...")
        elif target_el.tag == "a":
            _emit("Opening link...")
        else:
            _emit("Verifying action...")

        ok, err, details = await self._locate_and_click_with_recovery(
            page,
            target_el,
            open_in_new_tab=intent.open_in_new_tab,
        )
        if not ok:
            return {"success": False, "verified": False, "message": err}

        updated_ctx = await self.refresh_context(session_id, page, tab_idx)
        updated_ctx.last_element = target_el
        self._save_context(updated_ctx)

        after_info = details.get("after") or {}
        before_info = details.get("before") or {}
        navigated = bool(after_info.get("url") and after_info.get("url") != before_info.get("url"))
        label = target_el.display_label
        if intent.action == "expand":
            msg = f"Expanded '{label}'."
        elif intent.action == "collapse":
            msg = f"Collapsed '{label}'."
        elif intent.action == "open_menu":
            msg = "Opened the navigation menu."
        elif navigated:
            dest_title = after_info.get("title") or label
            msg = f"Opened '{dest_title}' ({after_info.get('url')})."
        else:
            msg = f"Clicked '{label}'."

        _emit("Action completed")
        return {
            "success": True,
            "verified": True,
            "navigated": navigated,
            "message": msg,
            "url": after_info.get("url") or updated_ctx.url,
            "title": after_info.get("title") or updated_ctx.title,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    async def _run_site_search(
        self,
        session_id: str,
        intent: BrowserInteractionIntent,
        *,
        on_status: Callable[[str], None],
        started_at: float,
    ) -> Dict[str, Any]:
        """Open (if requested) a website, locate its safe search box, submit query, and verify results."""
        q = (intent.search_query or "").strip()
        if not q:
            return {"success": False, "verified": False, "message": "Please specify what to search for."}

        mgr = get_browser_manager()
        if intent.site_url:
            from jarvis.tools.browser_policy import get_browser_security_policy

            get_browser_security_policy().validate_public_url(intent.site_url)
            on_status("Understanding webpage...")
            info = await mgr.navigate(intent.site_url)
            if info.get("http_status") and int(info["http_status"]) >= 400:
                return {
                    "success": False,
                    "verified": False,
                    "message": f"Couldn't load {intent.site_name or intent.site_url} (HTTP {info['http_status']}).",
                }
            # Brief settle for dynamic search bars (YouTube/GitHub/Amazon)
            await asyncio.sleep(0.45)

        page, tab_idx = await self._active_page()
        before_url = getattr(page, "url", "") or ""
        on_status("Locating element...")
        ctx = await self.refresh_context(session_id, page, tab_idx)

        search_inputs = [e for e in ctx.elements if e.category == "search_input" and e.enabled]
        if not search_inputs:
            # Generic fallback to ordinary search-role / input[name=q|search_query]
            fallback_els = [
                e for e in ctx.elements
                if e.tag in ("input", "textarea")
                and e.input_type not in ("password", "file", "hidden", "email")
                and e.enabled
            ]
            if fallback_els:
                m_box = match_elements("search", fallback_els)
                if m_box.element is not None:
                    search_inputs = [m_box.element]

        if not search_inputs:
            return {
                "success": False,
                "verified": False,
                "message": f"Could not find a safe search field on {ctx.title or ctx.url}.",
            }

        target_box = search_inputs[0]
        on_status("Searching website...")
        loc = page.locator(target_box.selector).first
        await loc.scroll_into_view_if_needed(timeout=4000)
        await loc.click(timeout=5000)
        await loc.fill(q, timeout=5000)
        await page.keyboard.press("Enter")

        try:
            await page.wait_for_url(lambda u: u != before_url, timeout=4500)
        except Exception:
            pass
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=6000)
        except Exception:
            pass
        await asyncio.sleep(0.55)

        on_status("Verifying action...")
        updated = await self.refresh_context(session_id, page, tab_idx)
        updated.last_search_query = q
        self._save_context(updated)

        after_url = updated.url
        result_titles = [e.display_label for e in updated.search_results[:4]]
        url_changed = bool(after_url and after_url != before_url)
        verified = url_changed or len(result_titles) > 0

        if not verified:
            return {
                "success": False,
                "verified": False,
                "message": f"Entered '{q}' into {target_box.display_label}, but search results could not be verified yet.",
                "url": after_url,
            }

        on_status("Action completed")
        preview = f" Top items: {'; '.join(result_titles[:3])}." if result_titles else ""
        return {
            "success": True,
            "verified": True,
            "navigated": url_changed,
            "message": f"Searched {intent.site_name or updated.title or 'the website'} for '{q}'.{preview}",
            "url": after_url,
            "title": updated.title,
            "results_count": len(updated.search_results),
            "elapsed_ms": round((time.monotonic() - started_at) * 1000.0, 1),
        }

    async def _vision_identify_target(self, page: Any, prompt: str) -> Optional[str]:
        """Use existing Phase 7 VisionEngine on ONLY the active managed browser screenshot."""
        if self.vision is None:
            return None
        from jarvis.vision.models import VisualSource

        fd, tmp = tempfile.mkstemp(suffix=".png", dir=str(self.vision.screen.scratch_dir))
        import os

        os.close(fd)
        p = Path(tmp)
        try:
            await page.screenshot(path=str(p), full_page=False, timeout=5000)
            obs = await self.vision.analyze_image(
                p,
                prompt=(
                    f"Identify the exact visible button, link, or menu label on this webpage screenshot "
                    f"that matches: '{prompt}'. Return ONLY its short text or icon description, or 'UNCERTAIN'."
                ),
                source=VisualSource.SCREEN,
                window_title=getattr(page, "url", "")[:120],
            )
            txt = (obs.summary or "").strip()
            if not txt or "uncertain" in txt.lower() or len(txt) > 90:
                return None
            return txt
        except Exception as exc:
            logger.debug("Browser visual fallback skipped: %s", exc)
            return None
        finally:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


_INTERACTION_SERVICE = BrowserInteractionService()


def get_browser_interaction_service() -> BrowserInteractionService:
    """Return the shared conversation-aware browser interaction service."""
    return _INTERACTION_SERVICE


def configure_browser_interaction_vision(vision: "VisionEngine") -> None:
    """Attach the active VisionEngine for Phase 10.4 visual fallback on managed pages."""
    _INTERACTION_SERVICE.vision = vision
