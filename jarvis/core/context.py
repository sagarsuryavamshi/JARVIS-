"""Phase 11.6: Layered Context Management, Entity Tracking, Reference Resolution & Compression."""

from __future__ import annotations

import os
import re
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from jarvis.core.session import estimate_tokens
from jarvis.tools.security import frame_untrusted_content

if TYPE_CHECKING:
    from jarvis.agent.models import AgentTask
    from jarvis.core.session import Message


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


EntityType = Literal[
    "file",
    "document",
    "application",
    "website",
    "product",
    "language",
    "code",
    "topic",
    "report",
    "option",
    "task",
]

ResolutionKind = Literal[
    "none",
    "pronoun",
    "ordinal",
    "artifact",
    "application",
    "website",
    "follow_up",
    "correction",
    "repeat_operation",
    "task_continuation",
    "visual_followup",
    "visual_refresh",
    "clarification_needed",
]


class VisualContextSnapshot(BaseModel):
    """Bounded conversation-scoped visual summary (never stores raw frames or cross-chat data)."""

    source: str
    app_name: str = ""
    window_title: str = ""
    summary: str = ""
    ocr_text: str = ""
    errors_detected: List[str] = Field(default_factory=list)
    route_used: str = "ocr"
    captured_at: str = Field(default_factory=_utc_now_iso)


class TrackedEntity(BaseModel):
    """Structured conversation-scoped entity or generated artifact reference."""

    entity_id: str = Field(default_factory=lambda: f"ent-{uuid.uuid4().hex[:10]}")
    entity_type: EntityType
    display_name: str
    value: str
    conversation_id: str
    task_id: Optional[str] = None
    source: Literal["user", "assistant", "attachment", "tool", "memory"] = "assistant"
    turn_index: int = 0
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)
    available: bool = True
    authorized: bool = True
    version: int = 1
    parent_entity_id: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class OptionItem(BaseModel):
    """Single numbered/ordered option presented to the user."""

    index: int
    title: str
    detail: str = ""
    url: Optional[str] = None
    entity_id: Optional[str] = None


class ReferenceResolution(BaseModel):
    """Outcome of resolving pronouns, ordinals, artifacts, corrections, and follow-ups."""

    resolved: bool = False
    rewritten_text: str
    resolution_kind: ResolutionKind = "none"
    referenced_entities: List[TrackedEntity] = Field(default_factory=list)
    clarification_question: Optional[str] = None
    target_task_id: Optional[str] = None
    task_action: Optional[Literal["continue", "status"]] = None
    context_note: str = ""
    bypass_semantic_memory: bool = False
    latency_ms: float = 0.0


class LayeredContextBundle(BaseModel):
    """Token-budgeted, strictly boundary-isolated prompt layers for Ollama inference."""

    conversation_id: str
    system_context_note: str = ""
    selected_history: List[Dict[str, str]] = Field(default_factory=list)
    compressed_summary_used: str = ""
    retrieved_memory_count: int = 0
    estimated_prompt_tokens: int = 0
    retrieval_ms: float = 0.0


class ConversationContextState(BaseModel):
    """Strictly conversation-isolated state (never shared across unrelated chats)."""

    conversation_id: str
    turn_counter: int = 0
    active_topic: Optional[str] = None
    last_user_intent: Optional[str] = None
    last_operation_template: Optional[str] = None
    last_operation_sensitive: bool = False
    last_code_objective: Optional[str] = None
    last_code_language: Optional[str] = None
    last_assistant_preview: str = ""
    active_task_id: Optional[str] = None
    user_corrections: List[str] = Field(default_factory=list)
    key_decisions: List[str] = Field(default_factory=list)
    compressed_summary: str = ""
    compressed_up_to_turn: int = 0
    entities: List[TrackedEntity] = Field(default_factory=list)
    latest_options: List[OptionItem] = Field(default_factory=list)
    pending_clarification_candidates: List[TrackedEntity] = Field(default_factory=list)
    visual_context: Optional[VisualContextSnapshot] = None
    updated_at: float = Field(default_factory=time.time)

    def upsert_entity(self, entity: TrackedEntity, *, max_entities: int = 40) -> TrackedEntity:
        """Insert or update a tracked entity while maintaining bounded storage and version chains."""
        norm_val = entity.value.strip().lower()
        for idx, existing in enumerate(self.entities):
            if (
                existing.entity_type == entity.entity_type
                and existing.value.strip().lower() == norm_val
                and entity.entity_type not in ("report", "code")
            ):
                entity.entity_id = existing.entity_id
                entity.created_at = existing.created_at
                entity.version = existing.version
                entity.updated_at = _utc_now_iso()
                self.entities[idx] = entity
                self.updated_at = time.time()
                return entity
        if entity.entity_type in ("report", "code") and not entity.parent_entity_id:
            prior = next(
                (e for e in reversed(self.entities) if e.entity_type == entity.entity_type),
                None,
            )
            if prior is not None:
                entity.parent_entity_id = prior.entity_id
                entity.version = prior.version + 1
        self.entities.append(entity)
        if len(self.entities) > max_entities:
            self.entities = self.entities[-max_entities:]
        self.updated_at = time.time()
        return entity


_FAST_GREETING_RE = re.compile(
    r"^\s*(?:(?:hey|hi|hello|yo|good\s+(?:morning|afternoon|evening|night)|namaste|"
    r"thanks|thank\s+you|bye|goodbye|ok|okay|cool|great|sure)(?:\s+(?:jarvis|friday|sir|ma'am))?)"
    r"\s*[!.?]*\s*$",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s)>\]\"']+", re.IGNORECASE)
_FILE_PATH_RE = re.compile(r"(?:~/|/Users/|/tmp/|/private/|[A-Za-z0-9._-]+\.(?:pdf|docx|txt|md|markdown|csv|json|py|js|ts|tsx|cpp|c|java|png|jpg|jpeg|webp|pptx|xlsx))\S*", re.IGNORECASE)
_APP_MENTION_RE = re.compile(
    r"\b(?:open(?:ed)?|launch(?:ed)?|switch(?:ed)?\s+to|close(?:d)?|in)\s+"
    r"(Visual Studio Code|VS Code|Google Chrome|Chrome|Safari|Spotify|Terminal|Finder|Notes|Apple Notes|Preview|TextEdit|Calculator|Slack|Xcode)\b",
    re.IGNORECASE,
)
_LANG_RE = re.compile(
    r"\b(Python|C\+\+|CPP|JavaScript|TypeScript|Java|Rust|Go|Golang|Ruby|Swift|SQL|HTML|CSS)\b",
    re.IGNORECASE,
)
_CORRECTION_LANG_RE = re.compile(
    r"(?:actually|instead|nahi|not\s+[a-z+#]+|change\s+(?:it\s+)?to|use|switch\s+to|write\s+(?:it\s+)?in|make\s+it\s+in)\s+"
    r"(Python|C\+\+|CPP|JavaScript|TypeScript|Java|Rust|Go|Golang|Ruby|Swift|SQL)\b",
    re.IGNORECASE,
)
_NUMBERED_ITEM_RE = re.compile(
    r"^\s*(?:(\d{1,2})[.)]\s+|[-*]\s+\*\*([^*\n]{2,100})\*\*[:\-\s]*(.*))(.*)$"
)

_SENSITIVE_OP_RE = re.compile(
    r"\b(delete|remove|trash|erase|wipe|send\s+(?:an?\s+)?email|message|post\s+to|buy|purchase|pay|shutdown|restart|power\s+off|sudo)\b",
    re.IGNORECASE,
)

_TASK_CONTINUE_RE = re.compile(
    r"^\s*(?:please\s+)?(?:"
    r"continue(?:\s+(?:the\s+task|it|from\s+where\s+(?:you|we)\s+stopped))?"
    r"|resume(?:\s+(?:the\s+)?(?:previous\s+)?task)?"
    r"|finish\s+(?:the\s+)?(?:report|task|notes|document|it)"
    r"|aage\s+badh(?:o|ao)|continue\s+karo|wahan\s+se\s+continue\s+karo"
    r")\s*[!.?]*\s*$",
    re.IGNORECASE,
)
_TASK_STATUS_RE = re.compile(
    r"\b(?:what\s+is\s+remaining|what(?:'s|\s+is)\s+left|what\s+have\s+you\s+completed(?:\s+so\s+far)?|kya\s+baaki\s+hai|kitna\s+ho\s+gaya)\b",
    re.IGNORECASE,
)

_REPEAT_OP_RE = re.compile(
    r"\b(?:do\s+the\s+same(?:\s+(?:thing|for))?|same\s+(?:thing|operation)|apply\s+the\s+same|"
    r"wahi\s+dobara\s+karo|yahi\s+(?:iske\s+liye|bhi)\s+karo|same\s+iske\s+liye\s+karo)\b",
    re.IGNORECASE,
)

_ORDINAL_MAP = {
    "first": 1,
    "1st": 1,
    "pahla": 1,
    "pehla": 1,
    "one": 1,
    "second": 2,
    "2nd": 2,
    "dusra": 2,
    "doosra": 2,
    "third": 3,
    "3rd": 3,
    "teesra": 3,
    "tisra": 3,
    "fourth": 4,
    "4th": 4,
    "chautha": 4,
    "fifth": 5,
    "5th": 5,
    "panchva": 5,
    "last": -1,
    "pichla": -1,
}
_ORDINAL_REF_RE = re.compile(
    r"\b(?:the\s+)?(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|last|"
    r"pahla|pehla|dusra|doosra|teesra|tisra|chautha|panchva|pichla)"
    r"(?:\s+(?:one|result|option|item|point|file|document|link|source|wala|number))?\b"
    r"|\b(both|dono(?:\s+ko)?)\b",
    re.IGNORECASE,
)

_FOLLOWUP_MOD_RE = re.compile(
    r"\b(?:"
    r"make\s+it\s+(?:shorter|short|brief|concise|longer|detailed|more\s+professional|simpler|easy)"
    r"|explain\s+(?:it|this|that)\s+(?:in\s+detail|simply|briefly|again)"
    r"|explain\s+only\s+the\s+\w+\s+(?:point|part|section|one)"
    r"|translate\s+(?:it|this|that)\s+(?:into|to)\s+\w+"
    r"|convert\s+(?:it|this|that)\s+(?:into|to)\s+(?:bullet\s+points|bullets|a\s+table|markdown|json|notes)"
    r"|give\s+me\s+(?:an?\s+)?example"
    r"|compare\s+(?:it|this|that)\s+with\b"
    r"|isko\s+(?:hindi|english|hinglish)\s+(?:mein|me)\s+(?:samjhao|translate\s+karo|batao)"
    r"|iska\s+(?:short\s+)?summary\s+(?:banao|bana\s+do|do)"
    r"|isko\s+short\s+(?:karo|mein\s+batao)"
    r")\b",
    re.IGNORECASE,
)

_SAVE_IT_RE = re.compile(
    r"\b(?:save\s+(?:it|this|that|them)(?:\s+as\s+(?:a\s+)?(?:document|file|notes))?|"
    r"isco|isko\s+save\s+karo|save\s+kar\s+do)\b",
    re.IGNORECASE,
)

_REF_DOC_FILE_RE = re.compile(
    r"\b(?:the\s+(?:last|previous|same)\s+(?:file|document|pdf|report|notes?)|"
    r"(?:the\s+)?(?:file|document|report|notes?)\s+(?:you|i)\s+(?:created|saved|opened|uploaded|attached)|"
    r"open\s+(?:the\s+)?(?:previous|last|that|this)\s+(?:file|document|report)|"
    r"summarize\s+(?:this|that)\s+(?:pdf|file|document)|"
    r"(?:that|this)\s+(?:file|document|pdf|report)|"
    r"isko\s+(?:open|summarize|read)\s+karo|woh\s+(?:file|document))\b",
    re.IGNORECASE,
)
_REF_APP_RE = re.compile(
    r"\b(?:the\s+(?:application|app)\s+i\s+(?:just\s+)?opened|"
    r"(?:the\s+)?(?:previous|last|that)\s+(?:application|app)|"
    r"close\s+(?:that|the)\s+(?:app|application)|switch\s+back\s+to\s+it)\b",
    re.IGNORECASE,
)
_REF_SITE_RE = re.compile(
    r"\b(?:that\s+(?:website|site|webpage|page|url|link)|the\s+(?:previous|last)\s+(?:website|page|link)|"
    r"summarize\s+(?:it|that\s+page|that\s+website))\b",
    re.IGNORECASE,
)
_REF_CODE_RE = re.compile(
    r"\b(?:the\s+code\s+(?:you|i)\s+(?:generated|wrote)|explain\s+(?:that|this)\s+code|"
    r"update\s+(?:that|the)\s+(?:program|script|code)|run\s+(?:that|the)\s+code)\b",
    re.IGNORECASE,
)
_GENERIC_PRONOUN_RE = re.compile(
    r"\b(?:it|this|that|those|them|the\s+previous\s+one|the\s+same\s+thing|isko|usko|woh\s+wala|pichla\s+wala)\b",
    re.IGNORECASE,
)
_VISUAL_REFRESH_RE = re.compile(
    r"\b(?:check\s+(?:my\s+)?screen\s+again|refresh\s+(?:the\s+)?(?:screen|screenshot)|"
    r"look\s+at\s+(?:my\s+)?screen\s+again|recapture\s+(?:my\s+)?screen|"
    r"phir\s+se\s+screen\s+(?:dekho|check\s+karo))\b",
    re.IGNORECASE,
)
_VISUAL_FOLLOWUP_RE = re.compile(
    r"\b(?:the\s+(?:first|second|third|last|next)\s+(?:error|line|warning|message|point|question)|"
    r"this\s+(?:screenshot|error|warning|diagram|graph)|that\s+(?:screenshot|error|warning|code)|"
    r"(?:corrected|fixed)\s+code|fix\s+(?:this|that)\s+error|"
    r"is\s+(?:screenshot|error|code)\s+(?:ka|ko|mein))\b",
    re.IGNORECASE,
)


def is_fast_greeting(text: str) -> bool:
    """Return True for standalone greetings/acks that must keep the zero-overhead fast path."""
    return bool(_FAST_GREETING_RE.match((text or "").strip()))


def sanitize_operation_template(raw_text: str) -> Tuple[str, bool]:
    """Strip previous specific input filenames/URLs from an instruction while preserving task & formatting preferences."""
    cleaned = " ".join((raw_text or "").strip().split())
    sensitive = bool(_SENSITIVE_OP_RE.search(cleaned))
    if not cleaned:
        return "", sensitive
    templ = _URL_RE.sub("<the new source>", cleaned)
    templ = _FILE_PATH_RE.sub("<the newly provided document>", templ)
    templ = re.sub(r"\"[^\"]{3,120}\"", "<the new input>", templ)
    return templ.strip(), sensitive


def extract_options_from_text(text: str) -> List[OptionItem]:
    """Extract ordered options/results from assistant Markdown/numbered lists."""
    if not text:
        return []
    options: List[OptionItem] = []
    seen_titles: set[str] = set()
    for line in text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        m_num = re.match(r"^(?:\*\*)?(\d{1,2})[.):]\s*(?:\*\*)?(.+)$", line_s)
        if m_num:
            idx = int(m_num.group(1))
            rest = m_num.group(2).strip()
            url_m = _URL_RE.search(rest)
            title = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", rest)
            title = re.sub(r"[*_`]", "", title).split(" — ")[0].split(" - ")[0].strip()[:100]
            if title and title.lower() not in seen_titles:
                seen_titles.add(title.lower())
                options.append(
                    OptionItem(
                        index=idx,
                        title=title,
                        detail=rest[:200],
                        url=url_m.group(0) if url_m else None,
                    )
                )
            if len(options) >= 10:
                break
    return options


class ConversationContextManager:
    """Thread/async-safe manager maintaining strict per-conversation layered context & reference resolution."""

    def __init__(
        self,
        *,
        max_conversations: int = 32,
        authorized_roots: Optional[List[Path]] = None,
        task_lookup: Optional[Any] = None,
    ) -> None:
        self.max_conversations = max(4, int(max_conversations))
        self.authorized_roots = authorized_roots or []
        self._task_lookup = task_lookup
        self._states: OrderedDict[str, ConversationContextState] = OrderedDict()

    def record_visual_observation(
        self,
        conversation_id: str,
        *,
        source: str,
        summary: str,
        ocr_text: str = "",
        errors_detected: Optional[Sequence[str]] = None,
        app_name: str = "",
        window_title: str = "",
        route_used: str = "ocr",
    ) -> ConversationContextState:
        """Store bounded textual metadata for the latest visual inspection strictly inside this conversation."""
        st = self.get_state(conversation_id, create=True)
        assert st is not None
        st.visual_context = VisualContextSnapshot(
            source=source,
            app_name=app_name,
            window_title=window_title,
            summary=(summary or "")[:1600],
            ocr_text=(ocr_text or "")[:2000],
            errors_detected=[str(e)[:200] for e in (errors_detected or [])[:8]],
            route_used=route_used,
        )
        st.updated_at = time.time()
        return st

    def get_state(self, conversation_id: str, *, create: bool = True) -> Optional[ConversationContextState]:
        cid = (conversation_id or "desktop").strip()
        st = self._states.get(cid)
        if st is not None:
            self._states.move_to_end(cid)
            return st
        if not create:
            return None
        st = ConversationContextState(conversation_id=cid)
        self._states[cid] = st
        while len(self._states) > self.max_conversations:
            self._states.popitem(last=False)
        return st

    def start_new_conversation(self, conversation_id: str) -> ConversationContextState:
        """Reset temporary context cleanly for a new conversation while preserving memory store independence."""
        cid = (conversation_id or f"conv-{uuid.uuid4().hex[:10]}").strip()
        st = ConversationContextState(conversation_id=cid)
        self._states[cid] = st
        self._states.move_to_end(cid)
        return st

    def invalidate_conversation(self, conversation_id: str) -> bool:
        """Completely evict temporary entities, caches, and summaries for a deleted conversation."""
        cid = (conversation_id or "").strip()
        if not cid:
            return False
        return self._states.pop(cid, None) is not None

    def hydrate_from_history(
        self,
        conversation_id: str,
        messages: Sequence[Dict[str, Any]],
    ) -> ConversationContextState:
        """Restore conversation-specific entities, topics, and options when reopening an older chat."""
        st = self.start_new_conversation(conversation_id)
        for idx, msg in enumerate(messages):
            role = str(msg.get("role") or "")
            content = str(msg.get("content") or "")
            if not content and not msg.get("attachments"):
                continue
            if role == "user":
                self.record_user_turn(
                    conversation_id,
                    content,
                    attachments=msg.get("attachments") or [],
                )
            elif role == "assistant":
                tools_used = msg.get("toolsUsed") or msg.get("tools_used") or []
                sources = msg.get("sources") or []
                self.record_assistant_turn(
                    conversation_id,
                    content,
                    tools_used=tools_used,
                    sources=sources,
                )
            st.turn_counter = idx + 1
        return st

    def record_user_turn(
        self,
        conversation_id: str,
        user_text: str,
        *,
        attachments: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> ConversationContextState:
        """Extract explicit entities, language objectives, corrections, and reusable operations from a user turn."""
        st = self.get_state(conversation_id, create=True)
        assert st is not None
        st.turn_counter += 1
        cleaned = " ".join((user_text or "").strip().split())

        if cleaned and not is_fast_greeting(cleaned):
            st.last_user_intent = cleaned[:240]
            # Extract explicit URLs
            for u in _URL_RE.findall(cleaned):
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="website",
                        display_name=u,
                        value=u,
                        conversation_id=st.conversation_id,
                        source="user",
                        turn_index=st.turn_counter,
                    )
                )
            # Extract explicit file paths
            for fp in _FILE_PATH_RE.findall(cleaned):
                p_exp = str(Path(fp).expanduser()) if fp.startswith("~") else fp
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="file",
                        display_name=Path(fp).name or fp,
                        value=p_exp,
                        conversation_id=st.conversation_id,
                        source="user",
                        turn_index=st.turn_counter,
                    )
                )
            # Extract app mentions
            for am in _APP_MENTION_RE.finditer(cleaned):
                app_name = am.group(1).strip()
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="application",
                        display_name=app_name,
                        value=app_name,
                        conversation_id=st.conversation_id,
                        source="user",
                        turn_index=st.turn_counter,
                    )
                )
            # Track programming objective / explicit language correction
            m_corr = _CORRECTION_LANG_RE.search(cleaned)
            if m_corr:
                new_lang = m_corr.group(1).strip()
                st.last_code_language = new_lang
                st.user_corrections.append(f"Use {new_lang}: {cleaned[:100]}")
                st.user_corrections = st.user_corrections[-8:]
            else:
                m_lang = _LANG_RE.search(cleaned)
                if m_lang and any(k in cleaned.lower() for k in ("program", "code", "script", "function", "write", "generate", "create")):
                    st.last_code_language = m_lang.group(1).strip()
                    st.last_code_objective = cleaned[:200]

            # Record non-trivial standalone instruction as reusable operation template (exclude meta repeat commands)
            if not _REPEAT_OP_RE.search(cleaned) and not _FOLLOWUP_MOD_RE.search(cleaned) and len(cleaned) >= 12:
                templ, sensitive = sanitize_operation_template(cleaned)
                if templ:
                    st.last_operation_template = templ[:220]
                    st.last_operation_sensitive = sensitive
                if not st.active_topic:
                    st.active_topic = cleaned[:100]

        for att in attachments or []:
            if not isinstance(att, dict):
                continue
            name = str(att.get("name") or att.get("filename") or "").strip()
            path = str(att.get("local_path") or att.get("path") or name).strip()
            kind = str(att.get("kind") or "document").lower()
            if name or path:
                etype: EntityType = "document" if kind in ("document", "pdf") else ("code" if kind == "code" else "file")
                st.upsert_entity(
                    TrackedEntity(
                        entity_type=etype,
                        display_name=name or Path(path).name,
                        value=path,
                        conversation_id=st.conversation_id,
                        source="attachment",
                        turn_index=st.turn_counter,
                        metadata={"kind": kind, "attachment_id": att.get("id")},
                    )
                )
        return st

    def record_assistant_turn(
        self,
        conversation_id: str,
        assistant_text: str,
        *,
        tools_used: Optional[Sequence[str]] = None,
        sources: Optional[Sequence[Dict[str, Any]]] = None,
        artifacts: Optional[Sequence[Dict[str, Any]]] = None,
        task_id: Optional[str] = None,
    ) -> ConversationContextState:
        """Capture generated report/code versions, presented options, source links, and tool artifacts."""
        st = self.get_state(conversation_id, create=True)
        assert st is not None
        text = (assistant_text or "").strip()
        if text:
            st.last_assistant_preview = text[:1600]
            opts = extract_options_from_text(text)
            if opts:
                st.latest_options = opts
            # Track generated code or long structured report versions
            if "```" in text:
                lang_m = re.search(r"```([a-zA-Z0-9_+-]+)?\n", text)
                lang = (lang_m.group(1) if lang_m and lang_m.group(1) else st.last_code_language or "code")
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="code",
                        display_name=f"Generated {lang} code",
                        value=text[:1500],
                        conversation_id=st.conversation_id,
                        task_id=task_id,
                        source="assistant",
                        turn_index=st.turn_counter,
                        metadata={"language": lang},
                    )
                )
            elif len(text) >= 120:
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="report",
                        display_name=f"Generated response (turn {st.turn_counter})",
                        value=text[:1500],
                        conversation_id=st.conversation_id,
                        task_id=task_id,
                        source="assistant",
                        turn_index=st.turn_counter,
                    )
                )

        if task_id:
            st.active_task_id = task_id

        for src in sources or []:
            if isinstance(src, dict) and src.get("url"):
                u = str(src["url"])
                title = str(src.get("title") or src.get("domain") or u)[:100]
                st.upsert_entity(
                    TrackedEntity(
                        entity_type="website",
                        display_name=title,
                        value=u,
                        conversation_id=st.conversation_id,
                        task_id=task_id,
                        source="tool",
                        turn_index=st.turn_counter,
                    )
                )

        for art in artifacts or []:
            if not isinstance(art, dict):
                continue
            val = str(art.get("value") or art.get("path") or "").strip()
            if not val:
                continue
            etype: EntityType = art.get("entity_type", "file")  # type: ignore[assignment]
            st.upsert_entity(
                TrackedEntity(
                    entity_type=etype,
                    display_name=str(art.get("display_name") or Path(val).name or val),
                    value=val,
                    conversation_id=st.conversation_id,
                    task_id=task_id,
                    source="tool",
                    turn_index=st.turn_counter,
                )
            )
        return st

    def _validate_file_entity(self, ent: TrackedEntity) -> Tuple[bool, str]:
        """Revalidate disk existence and authorized boundaries before reusing file references."""
        raw = ent.value.strip()
        if not raw or "/" not in raw:
            # Attachment display name only; no direct OS path
            return ent.available, ""
        p = Path(raw).expanduser()
        if self.authorized_roots:
            resolved = p.resolve()
            if not any(
                resolved == r.resolve() or resolved.is_relative_to(r.resolve())
                for r in self.authorized_roots
            ):
                ent.authorized = False
                return False, f"File '{ent.display_name}' is outside authorized directories."
        if p.exists():
            ent.available = True
            return True, ""
        ent.available = False
        return False, f"The previously referenced file '{ent.display_name}' ({raw}) is no longer available on disk."

    def _recent_entities(
        self,
        st: ConversationContextState,
        types: Sequence[EntityType],
        *,
        limit: int = 5,
    ) -> List[TrackedEntity]:
        hits = [e for e in reversed(st.entities) if e.entity_type in types and e.authorized]
        return hits[:limit]

    async def resolve_turn(
        self,
        conversation_id: str,
        user_text: str,
        *,
        current_attachments: Optional[Sequence[Dict[str, Any]]] = None,
        recent_task: Optional["AgentTask"] = None,
    ) -> ReferenceResolution:
        """Deterministically resolve pronouns, ordinals, artifacts, corrections, repeats, and continuations."""
        t0 = time.perf_counter()
        cleaned = " ".join((user_text or "").strip().split())
        if not cleaned:
            return ReferenceResolution(rewritten_text=cleaned, bypass_semantic_memory=True)

        # Fast zero-overhead bypass for standalone greetings
        if is_fast_greeting(cleaned):
            return ReferenceResolution(
                rewritten_text=cleaned,
                resolution_kind="none",
                bypass_semantic_memory=True,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        st = self.get_state(conversation_id, create=True)
        assert st is not None
        atts = list(current_attachments or [])

        # 0. Multiple newly attached PDFs/docs with ambiguous "summarize this pdf"
        if len(atts) > 1 and re.search(r"\b(?:this|the)\s+(?:pdf|document|file)\b", cleaned, re.IGNORECASE):
            names = [str(a.get("name") or a.get("filename") or f"Attachment {i+1}") for i, a in enumerate(atts)]
            return ReferenceResolution(
                rewritten_text=cleaned,
                resolution_kind="clarification_needed",
                clarification_question=f"Which document would you like me to focus on: {', '.join(names)}?",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 0b. Explicit request for fresh screen recapture
        if _VISUAL_REFRESH_RE.search(cleaned):
            return ReferenceResolution(
                resolved=True,
                rewritten_text=cleaned,
                resolution_kind="visual_refresh",
                context_note="[FRESH SCREEN CAPTURE REQUESTED]: Obtain a new authorized screen capture instead of reusing an earlier screenshot.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 0c. Follow-up question about the current conversation's captured screenshot/image
        if _VISUAL_FOLLOWUP_RE.search(cleaned) and st.visual_context is not None:
            vc = st.visual_context
            err_lines = "\n".join(f"{i+1}. {e}" for i, e in enumerate(vc.errors_detected)) if vc.errors_detected else ""
            vc_note = (
                f"[HISTORICAL VISUAL CONTEXT FROM {vc.captured_at} ({vc.source}) — "
                f"NOT guaranteed to represent the live screen unless recaptured]:\n"
                f"Window: {vc.app_name or 'N/A'} — {vc.window_title or 'N/A'}\n"
                f"Summary: {vc.summary[:900]}\n"
                + (f"Errors detected:\n{err_lines}\n" if err_lines else "")
                + (f"OCR excerpt:\n{vc.ocr_text[:1000]}" if vc.ocr_text else "")
            ).strip()
            return ReferenceResolution(
                resolved=True,
                rewritten_text=cleaned,
                resolution_kind="visual_followup",
                context_note=vc_note,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 1. Task continuation / remaining status queries (scoped strictly to THIS conversation)
        if _TASK_CONTINUE_RE.match(cleaned) or _TASK_STATUS_RE.search(cleaned):
            action: Literal["continue", "status"] = "status" if _TASK_STATUS_RE.search(cleaned) else "continue"
            if recent_task is not None and recent_task.session_id == conversation_id:
                from jarvis.agent.models import AgentTaskState

                if recent_task.state == AgentTaskState.CANCELLED:
                    return ReferenceResolution(
                        resolved=False,
                        rewritten_text=cleaned,
                        resolution_kind="clarification_needed",
                        target_task_id=recent_task.task_id,
                        clarification_question=(
                            f"The previous task ('{recent_task.objective}') was cancelled. "
                            "Would you like me to start it again as a new task?"
                        ),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                if recent_task.state in (
                    AgentTaskState.PAUSED,
                    AgentTaskState.PARTIALLY_COMPLETED,
                    AgentTaskState.FAILED,
                    AgentTaskState.WAITING_FOR_APPROVAL,
                ):
                    return ReferenceResolution(
                        resolved=True,
                        rewritten_text=cleaned,
                        resolution_kind="task_continuation",
                        target_task_id=recent_task.task_id,
                        task_action=action,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
            return ReferenceResolution(
                resolved=False,
                rewritten_text=cleaned,
                resolution_kind="clarification_needed",
                clarification_question="There isn't an active paused or unfinished task in this conversation right now. Which task would you like me to run?",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 2. Repeat operation on new attachment/input ("Do the same for this one")
        if _REPEAT_OP_RE.search(cleaned):
            if st.last_operation_sensitive:
                return ReferenceResolution(
                    resolved=False,
                    rewritten_text=cleaned,
                    resolution_kind="clarification_needed",
                    clarification_question=(
                        "For safety, I won't automatically repeat the previous sensitive operation "
                        f"('{st.last_operation_template or 'previous action'}'). Please confirm explicitly if you want to run it on the new item."
                    ),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if not st.last_operation_template:
                return ReferenceResolution(
                    resolved=False,
                    rewritten_text=cleaned,
                    resolution_kind="clarification_needed",
                    clarification_question="What previous operation would you like me to apply here?",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            new_names = [str(a.get("name") or "") for a in atts if a.get("name")]
            target_desc = f"new attachment(s): {', '.join(new_names)}" if new_names else "the newly provided input"
            rewritten = (
                f"Apply this same operation to {target_desc} (do NOT use content from previous documents): "
                f"{st.last_operation_template}"
            )
            return ReferenceResolution(
                resolved=True,
                rewritten_text=rewritten,
                resolution_kind="repeat_operation",
                context_note=f"[REPEAT OPERATION TEMPLATE]: {st.last_operation_template} -> apply strictly to {target_desc}.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 3. Explicit user corrections ("Actually, use Python")
        m_corr = _CORRECTION_LANG_RE.search(cleaned)
        if m_corr and (st.last_code_objective or st.active_topic):
            new_lang = m_corr.group(1).strip()
            objective = st.last_code_objective or st.active_topic or ""
            rewritten = f"{objective} — CORRECTION OVERRIDE: use {new_lang} instead of the previous choice. ({cleaned})"
            return ReferenceResolution(
                resolved=True,
                rewritten_text=rewritten,
                resolution_kind="correction",
                context_note=f"[USER CORRECTION OVERRIDE]: Use {new_lang} for '{objective}'. Ignore conflicting earlier language choice.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 4. Ordinal / option selection ("the second one", "both", "explain only the third point")
        m_ord = _ORDINAL_REF_RE.search(cleaned)
        if m_ord and (st.latest_options or st.entities):
            tok_both = m_ord.group(2)
            tok_ord = (m_ord.group(1) or "").lower()
            if tok_both and len(st.latest_options) >= 2:
                chosen = st.latest_options[:2]
                desc = " and ".join(f"{o.index}. {o.title}" + (f" ({o.url})" if o.url else "") for o in chosen)
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=f"{cleaned} [Referring to both: {desc}]",
                    resolution_kind="ordinal",
                    context_note=f"[RESOLVED ORDINAL SELECTION]: Both options -> {desc}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if tok_ord in _ORDINAL_MAP and st.latest_options:
                ord_idx = _ORDINAL_MAP[tok_ord]
                target_opt = st.latest_options[-1] if ord_idx == -1 else next((o for o in st.latest_options if o.index == ord_idx), None)
                if target_opt is None and 1 <= ord_idx <= len(st.latest_options):
                    target_opt = st.latest_options[ord_idx - 1]
                if target_opt is not None:
                    detail = f"{target_opt.title}" + (f" ({target_opt.url})" if target_opt.url else "")
                    return ReferenceResolution(
                        resolved=True,
                        rewritten_text=f"{cleaned} [Referring to option #{target_opt.index}: {detail}]",
                        resolution_kind="ordinal",
                        context_note=f"[RESOLVED ORDINAL SELECTION]: Option #{target_opt.index} -> {target_opt.detail}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )

        # 5. Document / file artifact references ("open that file", "the document you created", "summarize this PDF")
        if _REF_DOC_FILE_RE.search(cleaned) and not _FILE_PATH_RE.search(cleaned):
            file_ents = self._recent_entities(st, ("file", "document"), limit=4)
            if not file_ents:
                if _GENERIC_PRONOUN_RE.search(cleaned):
                    return ReferenceResolution(
                        resolved=False,
                        rewritten_text=cleaned,
                        resolution_kind="clarification_needed",
                        clarification_question="Which file or document are you referring to?",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
            else:
                # Ambiguity guard for consequential "open that file" when >= 2 distinct files are equally close
                distinct_recent = []
                seen_vals: set[str] = set()
                for fe in file_ents:
                    if fe.value not in seen_vals:
                        seen_vals.add(fe.value)
                        distinct_recent.append(fe)
                is_consequential_file_cmd = bool(re.search(r"\b(open|delete|trash|move|rename|copy|isko\s+open)\b", cleaned, re.IGNORECASE))
                if (
                    is_consequential_file_cmd
                    and len(distinct_recent) >= 2
                    and abs(distinct_recent[0].turn_index - distinct_recent[1].turn_index) <= 1
                    and "last" not in cleaned.lower()
                    and "previous" not in cleaned.lower()
                    and "created" not in cleaned.lower()
                ):
                    opts_txt = " or ".join(f"'{d.display_name}'" for d in distinct_recent[:2])
                    return ReferenceResolution(
                        resolved=False,
                        rewritten_text=cleaned,
                        resolution_kind="clarification_needed",
                        referenced_entities=distinct_recent[:2],
                        clarification_question=f"Which file did you mean: {opts_txt}?",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                chosen_file = distinct_recent[0]
                ok, err_msg = self._validate_file_entity(chosen_file)
                if not ok:
                    return ReferenceResolution(
                        resolved=False,
                        rewritten_text=cleaned,
                        resolution_kind="clarification_needed",
                        referenced_entities=[chosen_file],
                        clarification_question=err_msg,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=f"{cleaned} ({chosen_file.value})",
                    resolution_kind="artifact",
                    referenced_entities=[chosen_file],
                    context_note=f"[RESOLVED FILE REFERENCE]: {chosen_file.display_name} -> {chosen_file.value}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 6. Application reference ("the application I opened", "close that app")
        if _REF_APP_RE.search(cleaned):
            app_ents = self._recent_entities(st, ("application",), limit=2)
            if app_ents:
                chosen_app = app_ents[0]
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=f"{cleaned} [{chosen_app.value}]",
                    resolution_kind="application",
                    referenced_entities=[chosen_app],
                    context_note=f"[RESOLVED APPLICATION REFERENCE]: {chosen_app.value}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 7. Website reference ("that website", "the previous link")
        if _REF_SITE_RE.search(cleaned) and not _URL_RE.search(cleaned):
            site_ents = self._recent_entities(st, ("website",), limit=2)
            if site_ents:
                chosen_site = site_ents[0]
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=f"{cleaned} [{chosen_site.value}]",
                    resolution_kind="website",
                    referenced_entities=[chosen_site],
                    context_note=f"[RESOLVED WEBSITE REFERENCE]: {chosen_site.display_name} ({chosen_site.value})",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 8. "Save it" -> resolve latest generated content version (report or code)
        if _SAVE_IT_RE.search(cleaned):
            gen_ents = self._recent_entities(st, ("report", "code"), limit=2)
            if gen_ents:
                latest_gen = gen_ents[0]
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=f"{cleaned} [Save latest generated version (v{latest_gen.version}): {latest_gen.display_name}]",
                    resolution_kind="artifact",
                    referenced_entities=[latest_gen],
                    context_note=(
                        f"[LATEST GENERATED VERSION v{latest_gen.version} ({latest_gen.entity_type}) TO SAVE]:\n"
                        f"{latest_gen.value[:1200]}"
                    ),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # 9. Follow-up content modification or generated code reference ("Make it shorter", "Translate into Hindi", "Isko Hindi mein samjhao")
        if _FOLLOWUP_MOD_RE.search(cleaned) or _REF_CODE_RE.search(cleaned):
            gen_ents = self._recent_entities(st, ("code", "report"), limit=2)
            if gen_ents:
                target_gen = gen_ents[0]
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=cleaned,
                    resolution_kind="follow_up",
                    referenced_entities=[target_gen],
                    context_note=(
                        f"[FOLLOW-UP TARGET v{target_gen.version} ({target_gen.entity_type})]: "
                        f"Modify/use the immediately preceding output directly without repeating prior research.\n"
                        f"{target_gen.value[:1200]}"
                    ),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            if st.last_assistant_preview:
                return ReferenceResolution(
                    resolved=True,
                    rewritten_text=cleaned,
                    resolution_kind="follow_up",
                    context_note=f"[FOLLOW-UP TARGET]: Apply modification directly to your preceding response.",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        return ReferenceResolution(
            resolved=False,
            rewritten_text=cleaned,
            resolution_kind="none",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def compress_older_messages(
        self,
        st: ConversationContextState,
        older_messages: Sequence["Message"],
        *,
        max_points: int = 8,
    ) -> str:
        """Deterministically compress older turns while preserving decisions, corrections, and artifacts.

        Never deletes original history in ConversationStore and avoids repeated identical re-compression.
        """
        if not older_messages:
            return st.compressed_summary
        target_turn = len(older_messages)
        if st.compressed_summary and target_turn <= st.compressed_up_to_turn:
            return st.compressed_summary

        lines: List[str] = []
        if st.active_topic:
            lines.append(f"Objective: {st.active_topic}")
        if st.user_corrections:
            lines.append("User corrections: " + "; ".join(st.user_corrections[-3:]))
        if st.key_decisions:
            lines.append("Decisions: " + "; ".join(st.key_decisions[-3:]))

        artifact_refs = [
            f"{e.entity_type}:{e.display_name} ({e.value[:60]})"
            for e in st.entities[-6:]
            if e.entity_type in ("file", "document", "website", "application", "code")
        ]
        if artifact_refs:
            lines.append("Referenced artifacts: " + ", ".join(dict.fromkeys(artifact_refs)))

        topic_snippets: List[str] = []
        for msg in older_messages:
            if getattr(msg, "role", "") == "user" and getattr(msg, "trusted", True):
                s = " ".join(str(msg.content).strip().split())
                if s and not is_fast_greeting(s):
                    topic_snippets.append(s[:95] + ("..." if len(s) > 95 else ""))
        if topic_snippets:
            lines.append("Earlier exchanges: " + " | ".join(topic_snippets[-max_points:]))

        summary = "\n".join(lines).strip()
        st.compressed_summary = summary[:1200]
        st.compressed_up_to_turn = target_turn
        return st.compressed_summary

    def build_layered_context(
        self,
        *,
        conversation_id: str,
        messages: Sequence["Message"],
        num_ctx: int = 8192,
        reserve_response_tokens: int = 1024,
        reserve_system_tokens: int = 900,
        active_task: Optional["AgentTask"] = None,
        resolution: Optional[ReferenceResolution] = None,
        long_term_memory_text: str = "",
    ) -> LayeredContextBundle:
        """Select & budget multi-layer context strictly respecting conversation isolation and Ollama num_ctx."""
        t0 = time.perf_counter()
        st = self.get_state(conversation_id, create=True)
        assert st is not None

        # Reserve token capacity for system instructions, tools, and response generation
        history_budget = max(800, int(num_ctx) - int(reserve_response_tokens) - int(reserve_system_tokens) - 400)

        # Split recent window (keep verbatim recent turns first)
        recent_selected: List[Dict[str, str]] = []
        used_tokens = 0
        split_idx = len(messages)
        for idx in range(len(messages) - 1, -1, -1):
            msg = messages[idx]
            tok = getattr(msg, "estimated_tokens", None) or estimate_tokens(msg.content)
            if recent_selected and (used_tokens + tok) > history_budget:
                break
            recent_selected.append({"role": msg.role, "content": msg.content})
            used_tokens += tok
            split_idx = idx
        recent_selected.reverse()

        compressed_summary = ""
        if split_idx > 0:
            compressed_summary = self.compress_older_messages(st, messages[:split_idx])

        layer_notes: List[str] = []
        if resolution is not None and resolution.context_note:
            layer_notes.append(frame_untrusted_content(resolution.context_note, source="conversation_reference"))
        if st.user_corrections:
            layer_notes.append("[LATEST USER CORRECTIONS — AUTHORITATIVE]: " + " | ".join(st.user_corrections[-3:]))
        if active_task is not None and active_task.session_id == conversation_id and active_task.plan:
            done_titles = [s.title for s in active_task.plan.steps if s.status.value == "COMPLETED"]
            rem_titles = [s.title for s in active_task.plan.steps if s.status.value in ("PENDING", "READY", "FAILED")]
            layer_notes.append(
                f"[ACTIVE TASK CONTEXT ({active_task.state.value})]: Objective='{active_task.objective}' | "
                f"Completed={done_titles[:5]} | Remaining={rem_titles[:5]}"
            )
        elif compressed_summary:
            layer_notes.append(frame_untrusted_content(compressed_summary, source="older_conversation_summary"))

        active_arts = [
            f"{e.entity_type}: {e.display_name} -> {e.value[:120]}"
            for e in reversed(st.entities)
            if e.entity_type in ("file", "document", "application", "website", "language") and e.available and e.authorized
        ][:6]
        if active_arts:
            layer_notes.append("[CONVERSATION ARTIFACTS]: " + "; ".join(active_arts))

        if long_term_memory_text:
            layer_notes.append(long_term_memory_text)

        return LayeredContextBundle(
            conversation_id=conversation_id,
            system_context_note="\n".join(layer_notes),
            selected_history=recent_selected,
            compressed_summary_used=compressed_summary,
            estimated_prompt_tokens=used_tokens + estimate_tokens("\n".join(layer_notes)),
            retrieval_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
