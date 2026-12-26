"""Centralized Browser Security Policy, Privacy-Safe Diagnostics, and Activity Cancellation (Phase 10.9)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import urllib.parse
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple

from jarvis.platform.paths import resolve_app_paths
from jarvis.tools.security import BlockedActionError

logger = logging.getLogger("jarvis.tools.browser_policy")

DiagnosticCategory = Literal[
    "browser_nav",
    "browser_interact",
    "web_search",
    "web_read",
    "download",
    "chrome_tabs",
    "research",
    "security_block",
]

SAFE_DOWNLOAD_EXTENSION_ALLOWLIST: Tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown",
    ".pptx",
    ".csv",
    ".json",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
)

# Built-in mandatory sensitive domain protection by category (exact domain or subdomain match only)
SENSITIVE_DOMAIN_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "password_manager": (
        "1password.com",
        "bitwarden.com",
        "lastpass.com",
        "dashlane.com",
        "keepersecurity.com",
        "nordpass.com",
    ),
    "banking_payment": (
        "paypal.com",
        "stripe.com",
        "razorpay.com",
        "paytm.com",
        "phonepe.com",
        "chase.com",
        "bankofamerica.com",
        "wellsfargo.com",
        "citibank.com",
        "hdfcbank.com",
        "icicibank.com",
        "onlinesbi.sbi",
        "sbi.co.in",
        "axisbank.com",
        "kotak.com",
    ),
    "auth_portal": (
        "accounts.google.com",
        "login.microsoftonline.com",
        "appleid.apple.com",
        "auth0.com",
        "okta.com",
    ),
    "healthcare": (
        "practo.com",
        "1mg.com",
        "apollo247.com",
        "pharmeasy.in",
    ),
    "government": (
        "incometax.gov.in",
        "uidai.gov.in",
        "digilocker.gov.in",
        "parivahan.gov.in",
        "irs.gov",
        "ssa.gov",
        "login.gov",
    ),
    "private_account_dashboard": (
        "mail.google.com",
        "docs.google.com",
        "drive.google.com",
        "sheets.google.com",
        "slides.google.com",
        "calendar.google.com",
        "classroom.google.com",
        "outlook.live.com",
        "outlook.office.com",
        "mail.yahoo.com",
        "proton.me",
        "icloud.com",
        "console.aws.amazon.com",
        "portal.azure.com",
        "console.cloud.google.com",
        "notion.so",
        "app.slack.com",
        "discord.com",
        "linear.app",
        "figma.com",
    ),
}

_SENSITIVE_SUBDOMAIN_PREFIXES = (
    "portal.",
    "erp.",
    "lms.",
    "intranet.",
    "mychart.",
    "patient.",
    "bank.",
    "banking.",
    "checkout.",
    "login.",
    "signin.",
    "auth.",
)

_SENSITIVE_PATH_RE = re.compile(
    r"(?:/|^)(?:login|log-in|signin|sign-in|sign_in|auth|oauth|oauth2|sso|"
    r"reset-password|forgot-password|password-reset|changepassword|checkout|payment|"
    r"billing|wallet|banking|otp|2fa|mfa|verify-account)(?:/|$|\?)",
    re.IGNORECASE,
)

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "auth",
        "auth_token",
        "session",
        "session_id",
        "sid",
        "code",
        "api_key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "key",
        "signature",
        "sig",
        "jwt",
    }
)


def normalize_hostname(raw_host: str) -> str:
    """Normalize a hostname using IDNA ASCII folding, stripping port, www., and trailing dot."""
    host = (raw_host or "").strip().lower().rstrip(".")
    if not host:
        return ""
    if ":" in host and not host.startswith("["):
        host = host.split(":", 1)[0]
    try:
        host = host.encode("idna").decode("ascii").lower()
    except Exception:
        pass
    if host.startswith("www."):
        host = host[4:]
    return host


def domain_matches(host: str, rule_domain: str) -> bool:
    """Exact domain or parent-subdomain match without fragile arbitrary substring matching."""
    h = normalize_hostname(host)
    r = normalize_hostname(rule_domain.lstrip("*."))
    if not h or not r:
        return False
    return h == r or h.endswith(f".{r}")


def redact_sensitive_url(raw_url: str) -> str:
    """Redact userinfo and sensitive token query parameters before UI display or error reporting."""
    raw = (raw_url or "").strip()
    if not raw:
        return ""
    try:
        sp = urllib.parse.urlsplit(raw)
        netloc = sp.hostname or sp.netloc
        if sp.port:
            netloc = f"{netloc}:{sp.port}"
        if not sp.query:
            return urllib.parse.urlunsplit((sp.scheme, netloc, sp.path, "", ""))
        kept: List[Tuple[str, str]] = []
        redacted = False
        for k, v in urllib.parse.parse_qsl(sp.query, keep_blank_values=True):
            kl = k.lower()
            if kl in _SENSITIVE_QUERY_KEYS or any(t in kl for t in ("token", "secret", "password", "auth", "session")):
                kept.append((k, "[REDACTED]"))
                redacted = True
            else:
                kept.append((k, v))
        q = urllib.parse.urlencode(kept) if not redacted else "&".join(f"{k}={v}" for k, v in kept)
        return urllib.parse.urlunsplit((sp.scheme, netloc, sp.path, q, ""))
    except Exception:
        return raw.split("?", 1)[0]


def friendly_browser_error(exc: BaseException | str) -> str:
    """Translate low-level Playwright/HTTP/network exceptions into calm user-facing messages."""
    raw = str(exc)
    low = raw.lower()
    if any(k in low for k in ("401", "403", "require authentication", "sign in", "unauthorized")):
        return "This website requires you to sign in."
    if any(k in low for k in ("targetclosed", "target closed", "connection closed", "browser has been closed", "crashed")):
        return "The browser connection was interrupted."
    if any(k in low for k in ("timed out", "timeout", "connecterror", "name or service not known", "nodename nor servname")):
        return "I couldn't access that page right now (network unavailable or timed out)."
    if "executable" in low or "playwright" in low and "unavailable" in low:
        return "I couldn't launch the managed browser, though I can still open public links in Chrome."
    return raw


@dataclass
class UrlPolicyDecision:
    allowed: bool
    normalized_url: str
    domain: str
    blocked_reason: Optional[str] = None
    requires_auth_fallback: bool = False
    category: Optional[str] = None


class BrowserSecurityPolicy:
    """Single backend enforcement boundary for URLs, domains, permissions, downloads, and screen access."""

    def __init__(self, settings_getter: Optional[Callable[[], Any]] = None) -> None:
        self._settings_getter = settings_getter

    def _browser_cfg(self) -> Any:
        if self._settings_getter is not None:
            try:
                cfg = self._settings_getter()
                return getattr(cfg, "browser", cfg)
            except Exception:
                pass
        return None

    def get_blocked_domains(self, extra: Sequence[str] = ()) -> List[str]:
        cfg = self._browser_cfg()
        configured = list(getattr(cfg, "blocked_domains", []) or []) if cfg is not None else []
        out: List[str] = []
        for item in [*configured, *extra]:
            norm = normalize_hostname(str(item).lstrip("*."))
            if norm and norm not in out:
                out.append(norm)
        return out

    def evaluate_url(
        self,
        raw_url: str,
        *,
        blocked_domains: Sequence[str] = (),
        private_browsing: bool = False,
        allow_private: bool = False,
    ) -> UrlPolicyDecision:
        """Classify and enforce mandatory network security + configurable sensitive domain rules."""
        if private_browsing:
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain="",
                blocked_reason="Private/incognito browsing sessions are strictly excluded.",
                category="incognito",
            )

        url = (raw_url or "").strip()
        if not url or url.lower() in ("about:blank", "chrome://newtab/", "chrome://newtab"):
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain="",
                blocked_reason="Empty or internal browser tab.",
                category="empty",
            )

        from jarvis.tools.web_reader import validate_public_web_url

        try:
            safe = validate_public_web_url(url, allow_private=allow_private)
        except BlockedActionError as exc:
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain=normalize_hostname(urllib.parse.urlsplit(url).hostname or ""),
                blocked_reason=str(exc),
                category="network_security",
            )

        sp = urllib.parse.urlsplit(safe)
        host = normalize_hostname(sp.hostname or "")
        path_and_query = f"{sp.path}?{sp.query}" if sp.query else sp.path

        # 1. User-configured restricted domains (exact or subdomain match)
        for blk in self.get_blocked_domains(blocked_domains):
            if domain_matches(host, blk):
                return UrlPolicyDecision(
                    allowed=False,
                    normalized_url="",
                    domain=host,
                    blocked_reason=f"Domain '{host}' is blocked by your Restricted Websites policy.",
                    category="user_blocked_domain",
                )

        # 2. Hard-blocked sensitive categories (banking, payment gateways, password managers, govt ID/tax, healthcare)
        for cat in ("password_manager", "banking_payment", "healthcare", "government"):
            for pat in SENSITIVE_DOMAIN_CATEGORIES[cat]:
                if domain_matches(host, pat):
                    return UrlPolicyDecision(
                        allowed=False,
                        normalized_url="",
                        domain=host,
                        blocked_reason=f"Sensitive {cat.replace('_', ' ')} domain ('{host}') is protected.",
                        category=cat,
                    )

        # Subdomain prefixes indicating sensitive portals/checkout/auth
        if any(host.startswith(p) for p in ("bank.", "banking.", "checkout.")):
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain=host,
                blocked_reason=f"Sensitive banking/payment subdomain ('{host}') is protected.",
                category="banking_payment",
            )
        if any(host.startswith(p) for p in ("mychart.", "patient.")):
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain=host,
                blocked_reason=f"Sensitive healthcare portal ('{host}') is protected.",
                category="healthcare",
            )

        # Auth/login/reset/payment URL paths & sensitive query tokens
        if _SENSITIVE_PATH_RE.search(path_and_query) or any(domain_matches(host, d) for d in SENSITIVE_DOMAIN_CATEGORIES["auth_portal"]):
            return UrlPolicyDecision(
                allowed=False,
                normalized_url="",
                domain=host,
                blocked_reason="Authentication, password-reset, or payment pages are protected.",
                category="auth_portal",
            )

        if sp.query:
            for k, v in urllib.parse.parse_qsl(sp.query, keep_blank_values=True):
                kl = k.lower()
                if kl in _SENSITIVE_QUERY_KEYS or any(
                    tok in kl for tok in ("access_token", "id_token", "refresh_token", "apikey", "api_key", "secret", "passwd")
                ):
                    if v:
                        return UrlPolicyDecision(
                            allowed=False,
                            normalized_url="",
                            domain=host,
                            blocked_reason=f"URL containing sensitive credential parameter '{k}' is blocked.",
                            category="sensitive_query",
                        )

        # 3. Authenticated/private workspace portals (not blocked from Chrome tab metadata, but cannot be fetched publicly)
        likely_auth = any(
            domain_matches(host, d) for d in SENSITIVE_DOMAIN_CATEGORIES["private_account_dashboard"]
        ) or any(host.startswith(p) for p in ("portal.", "erp.", "lms.", "intranet.", "login.", "signin.", "auth."))

        return UrlPolicyDecision(
            allowed=True,
            normalized_url=safe,
            domain=host,
            requires_auth_fallback=likely_auth,
            category="private_account_dashboard" if likely_auth else None,
        )

    def validate_public_url(
        self,
        raw_url: str,
        *,
        blocked_domains: Sequence[str] = (),
        allow_private: bool = False,
        block_authenticated_portals: bool = False,
    ) -> str:
        """Strictly validate URL & enforce sensitive domain rules at the backend boundary."""
        dec = self.evaluate_url(raw_url, blocked_domains=blocked_domains, allow_private=allow_private)
        if not dec.allowed:
            raise BlockedActionError(dec.blocked_reason or "Destination URL is blocked by browser security policy.")
        if block_authenticated_portals and dec.requires_auth_fallback:
            raise BlockedActionError(f"Authenticated portal '{dec.domain}' cannot be fetched unauthenticated.")
        return dec.normalized_url

    def check_capability(
        self,
        capability: Literal[
            "managed_browser",
            "web_search",
            "downloads",
            "personal_chrome_tabs",
            "personal_chrome_reading",
            "multi_tab_comparison",
            "browser_screen_analysis",
        ],
    ) -> Tuple[bool, str]:
        """Backend enforcement of unified Browser & Privacy toggles."""
        cfg = self._browser_cfg()
        if cfg is None:
            default_map = {
                "managed_browser": True,
                "web_search": True,
                "downloads": True,
                "personal_chrome_tabs": False,
                "personal_chrome_reading": False,
                "multi_tab_comparison": True,
                "browser_screen_analysis": False,
            }
            ok = default_map[capability]
            return ok, "" if ok else f"'{capability}' is disabled by default."

        field_map = {
            "managed_browser": ("managed_browser_enabled", "Managed Playwright browser is disabled in Settings → Browser & Privacy."),
            "web_search": ("web_search_enabled", "Web search is currently disabled in Settings → Browser & Privacy."),
            "downloads": ("downloads_enabled", "Authorized downloads are currently disabled in Settings → Browser & Privacy."),
            "personal_chrome_tabs": ("allow_personal_chrome_tabs", "Personal Chrome tab discovery is disabled in Settings → Browser & Privacy."),
            "personal_chrome_reading": ("allow_personal_chrome_reading", "Personal Chrome webpage reading is disabled in Settings → Browser & Privacy."),
            "multi_tab_comparison": ("allow_multi_tab_comparison", "Multi-tab comparison is disabled in Settings → Browser & Privacy."),
            "browser_screen_analysis": ("allow_browser_screen_analysis", "Authorized browser screen analysis is disabled in Settings → Browser & Privacy."),
        }
        attr, err = field_map[capability]
        enabled = bool(getattr(cfg, attr, False))
        return enabled, "" if enabled else err

    def sanitize_allowed_download_formats(self, formats: Sequence[str]) -> Set[str]:
        """Restrict download extensions strictly to the immutable safe allowlist (never weakening security)."""
        allow_set = set(SAFE_DOWNLOAD_EXTENSION_ALLOWLIST)
        if not formats:
            return allow_set
        cleaned = set()
        for f in formats:
            ext = f.strip().lower()
            if not ext.startswith("."):
                ext = f".{ext}"
            if ext in allow_set:
                cleaned.add(ext)
        return cleaned or allow_set


@dataclass
class BrowserDiagnosticRecord:
    """Strictly non-sensitive operation telemetry (zero URLs, titles, queries, or file content)."""

    category: DiagnosticCategory
    timestamp: str
    duration_ms: float
    success: bool
    recovery_attempts: int = 0
    error_category: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def classify_error_category(exc: Optional[BaseException | str]) -> Optional[str]:
    if not exc:
        return None
    low = str(exc).lower()
    if isinstance(exc, BlockedActionError) or any(k in low for k in ("blocked", "policy", "restricted", "incognito")):
        return "blocked_policy"
    if "permission" in low or "-1743" in low or "automation" in low:
        return "permission_denied"
    if any(k in low for k in ("401", "403", "auth", "login", "sign in")):
        return "auth_required"
    if any(k in low for k in ("timeout", "timed out")):
        return "timeout"
    if any(k in low for k in ("cancel", "abort")):
        return "cancelled"
    if any(k in low for k in ("crash", "targetclosed", "target closed", "disconnected")):
        return "browser_crash"
    if any(k in low for k in ("connect", "dns", "network", "offline")):
        return "network_error"
    return "execution_error"


class BrowserDiagnosticsStore:
    """Optional privacy-preserving local diagnostic log with retention limits & zero sensitive fields."""

    _ALLOWED_KEYS = frozenset(
        {"category", "timestamp", "duration_ms", "success", "recovery_attempts", "error_category"}
    )

    def __init__(
        self,
        path: Optional[Path | str] = None,
        *,
        max_entries: int = 200,
    ) -> None:
        resolved = Path(path) if path is not None else (resolve_app_paths().data_dir / "browser_diagnostics.json")
        self.path = resolved
        self.max_entries = max_entries
        self._records: List[BrowserDiagnosticRecord] = self._load_sync()

    def _load_sync(self) -> List[BrowserDiagnosticRecord]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                return []
            out: List[BrowserDiagnosticRecord] = []
            for item in raw[-self.max_entries :]:
                if not isinstance(item, dict):
                    continue
                clean = {k: item[k] for k in self._ALLOWED_KEYS if k in item}
                out.append(BrowserDiagnosticRecord(**clean))  # type: ignore[arg-type]
            return out
        except Exception:
            return []

    def _save_sync(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps([r.to_dict() for r in self._records], indent=2), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, self.path)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass

    def prune(self, retention_days: int = 14) -> None:
        if retention_days <= 0:
            return
        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        kept: List[BrowserDiagnosticRecord] = []
        for r in self._records:
            try:
                ts = datetime.fromisoformat(r.timestamp.replace("Z", "+00:00"))
                if ts >= cutoff:
                    kept.append(r)
            except Exception:
                kept.append(r)
        self._records = kept[-self.max_entries :]

    def record(
        self,
        *,
        category: DiagnosticCategory,
        duration_ms: float,
        success: bool,
        recovery_attempts: int = 0,
        error: Optional[BaseException | str] = None,
        enabled: bool = True,
        retention_days: int = 14,
    ) -> Optional[BrowserDiagnosticRecord]:
        if not enabled:
            return None
        rec = BrowserDiagnosticRecord(
            category=category,
            timestamp=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            duration_ms=round(max(0.0, float(duration_ms)), 1),
            success=bool(success),
            recovery_attempts=max(0, int(recovery_attempts)),
            error_category=None if success else classify_error_category(error),
        )
        self._records.append(rec)
        self.prune(retention_days=retention_days)
        try:
            self._save_sync()
        except Exception:
            pass
        return rec

    def list_recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in reversed(self._records[-max(1, limit) :])]

    def clear(self) -> int:
        cnt = len(self._records)
        self._records.clear()
        try:
            if self.path.is_file():
                self.path.unlink()
        except OSError:
            pass
        return cnt


class SharedHttpClientPool:
    """Lazy keep-alive pooled ``httpx.AsyncClient`` helper with mock compatibility and clean shutdown."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        follow_redirects: bool = False,
        max_connections: int = 12,
        max_keepalive_connections: int = 6,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.follow_redirects = follow_redirects
        self.max_connections = max_connections
        self.max_keepalive_connections = max_keepalive_connections
        self._client: Any = None
        self._client_cls: Any = None
        self._lock = asyncio.Lock()

    async def acquire(self) -> Tuple[Any, bool]:
        """Return ``(client, ephemeral)`` where pooled real clients stay warm across requests."""
        import httpx

        async with self._lock:
            current_cls = httpx.AsyncClient
            if self._client is not None:
                if self._client_cls is current_cls and not getattr(self._client, "is_closed", False):
                    return self._client, False
                old = self._client
                self._client = None
                self._client_cls = None
                if hasattr(old, "aclose"):
                    try:
                        await old.aclose()
                    except Exception:
                        pass

            kwargs: Dict[str, Any] = {
                "timeout": self.timeout_seconds,
                "follow_redirects": self.follow_redirects,
                "trust_env": False,
            }
            if hasattr(httpx, "Limits"):
                kwargs["limits"] = httpx.Limits(
                    max_connections=self.max_connections,
                    max_keepalive_connections=self.max_keepalive_connections,
                )
            client = current_cls(**kwargs)
            poolable = hasattr(client, "aclose") and hasattr(client, "is_closed")
            if poolable:
                self._client = client
                self._client_cls = current_cls
                return client, False
            return client, True

    @asynccontextmanager
    async def session(self) -> AsyncIterator[Any]:
        """Yield a reusable HTTP client (or context-managed mock client in unit tests)."""
        client, ephemeral = await self.acquire()
        if ephemeral:
            async with client as ep_client:
                yield ep_client
        else:
            yield client

    async def close(self) -> None:
        """Close the pooled HTTP client cleanly on shutdown."""
        async with self._lock:
            client = self._client
            self._client = None
            self._client_cls = None
            if client is not None and hasattr(client, "aclose"):
                try:
                    await client.aclose()
                except Exception:
                    pass


class BrowserActivityRegistry:
    """Tracks JARVIS-owned in-flight async browser/download/research operations for instant cancellation."""

    def __init__(self) -> None:
        self._cancel_events: Dict[str, List[asyncio.Event]] = {}
        self._active_tasks: Dict[str, Set[asyncio.Task[Any]]] = {}

    def create_cancel_event(self, session_id: str) -> asyncio.Event:
        ev = asyncio.Event()
        self._cancel_events.setdefault(session_id, []).append(ev)
        return ev

    def release_cancel_event(self, session_id: str, ev: asyncio.Event) -> None:
        lst = self._cancel_events.get(session_id)
        if lst and ev in lst:
            lst.remove(ev)
        if lst is not None and not lst:
            self._cancel_events.pop(session_id, None)

    def register_task(self, session_id: str, task: asyncio.Task[Any]) -> None:
        self._active_tasks.setdefault(session_id, set()).add(task)
        task.add_done_callback(lambda t: self._active_tasks.get(session_id, set()).discard(t))

    def cancel_session(self, session_id: Optional[str] = None) -> int:
        """Cancel all in-flight operations for a session (or globally on emergency stop)."""
        cancelled = 0
        target_sessions = [session_id] if session_id else list(
            set(self._cancel_events.keys()) | set(self._active_tasks.keys())
        )
        for sid in target_sessions:
            for ev in list(self._cancel_events.get(sid, ())):
                if not ev.is_set():
                    ev.set()
                    cancelled += 1
            for t in list(self._active_tasks.get(sid, ())):
                if not t.done():
                    t.cancel()
                    cancelled += 1
        return cancelled


_DEFAULT_POLICY = BrowserSecurityPolicy()


def get_browser_security_policy() -> BrowserSecurityPolicy:
    return _DEFAULT_POLICY


def configure_browser_security_policy(settings_getter: Optional[Callable[[], Any]]) -> None:
    _DEFAULT_POLICY._settings_getter = settings_getter


def detect_browser_cancellation_command(text: str) -> Optional[str]:
    """Detect natural EN/HI/Hinglish browser/research/download stop commands."""
    cleaned = " ".join((text or "").strip().split())
    cleaned = re.sub(
        r"^(?:(?:hey|ok(?:ay)?|hi|hello)\s+)?(?:jarvis|friday)\b[\s,:\-]*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    low = cleaned.lower().rstrip(".!?").strip()
    if not low or len(low) > 80:
        return None
    if re.fullmatch(
        r"(?:stop|ruk\s+jao|ruko|"
        r"(?:cancel|stop|abort)\s+(?:the\s+|this\s+|all\s+)?(?:research|searching|search|download|downloading|browser|browser\s+activity|web\s+search|task)|"
        r"(?:research|search|download|browser)\s+(?:cancel|band|stop)\s*(?:karo|kardo|kar\s+do)?|"
        r"(?:रुको|रुक\s+जाओ|रिसर्च\s+बंद\s+करो|डाउनलोड\s+रद्द\s+करो))",
        low,
    ):
        return low
    return None
