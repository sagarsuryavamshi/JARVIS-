"""Context-aware speech expression, language detection, and personality voice styling."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal, Optional

DeliveryStyle = Literal[
    "neutral",
    "friendly",
    "professional",
    "excited",
    "reassuring",
    "serious",
    "curious",
    "calm",
    "thoughtful",
]
SpeechLanguage = Literal["en", "hi", "hinglish"]

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_HINGLISH_MARKERS = {
    "aap", "aapka", "aapki", "aapko", "abhi", "acha", "accha", "batao",
    "bataiye", "band", "chalu", "kar", "karo", "karenge", "karna", "kya",
    "kaise", "hai", "hain", "hoon", "hum", "mai", "mein", "mil", "gayi",
    "gaya", "nahi", "nhi", "theek", "thik", "samjhao", "likho", "dekho",
    "haan", "han", "namaste", "dhanyavad", "shukriya", "madad", "sakta",
}
_STYLE_HINTS: tuple[tuple[DeliveryStyle, tuple[str, ...]], ...] = (
    ("serious", ("warning", "critical", "failed", "error", "cannot", "blocked", "denied", "alert", "danger")),
    ("reassuring", ("don't worry", "no problem", "all set", "sorted", "resolved", "you're welcome", "happy to help", "got it")),
    ("excited", ("awesome", "great news", "congratulations", "succeeded", "ready to roll", "perfect!")),
    ("thoughtful", ("consider", "however", "trade-off", "architecture", "analyze", "because", "depends on")),
    ("curious", ("would you like", "did you mean", "which one", "should i")),
    ("friendly", ("good morning", "good evening", "good afternoon", "hello", "hey ", "hi ", "welcome")),
)

_FILLER_COOLDOWN_SECONDS = 18.0
_PERSONALITY_FILLERS = {
    "jarvis": ("Of course, Sir —", "Alright —", "Hmm, let's see.", "So,", "Well,", "Let me check that."),
    "friday": ("Sure thing —", "Alright,", "Hmm...", "So,", "Well,", "That's interesting —"),
}
_PERSONALITY_FILLERS_HI = {
    "jarvis": ("जी सर —", "बिलकुल —"),
    "friday": ("हाँ, बिलकुल —", "अच्छा, सुनिए —"),
}


@dataclass(frozen=True)
class ExpressionDirective:
    """Resolved per-utterance delivery parameters for expressive TTS providers."""

    style: DeliveryStyle
    language: SpeechLanguage
    qwen_instruct: str
    exaggeration: float
    cfg_weight: float
    speed_multiplier: float


def detect_speech_language(text: str, auto_detect: bool = True, fallback: str = "en") -> SpeechLanguage:
    """Detect whether output text is English, Hindi (Devanagari), or Hinglish."""
    if not auto_detect:
        norm = (fallback or "en").strip().lower()
        if norm.startswith("hi"):
            return "hinglish" if "hinglish" in norm else "hi"
        return "en"

    stripped = text.strip()
    if not stripped:
        return "en"

    devanagari_chars = len(_DEVANAGARI_RE.findall(stripped))
    latin_words = [w.lower() for w in _LATIN_WORD_RE.findall(stripped)]
    hinglish_hits = sum(1 for w in latin_words if w in _HINGLISH_MARKERS)

    if devanagari_chars > 0:
        # Mixed Devanagari + meaningful English words (e.g. "Sir, आपकी PDF file...")
        if len(latin_words) >= 2:
            return "hinglish"
        return "hi"

    if hinglish_hits >= 2 or (hinglish_hits >= 1 and len(latin_words) <= 6):
        return "hinglish"
    return "en"


def infer_delivery_style(
    text: str,
    personality_id: str = "jarvis",
    preferred_style: Optional[str] = None,
) -> DeliveryStyle:
    """Infer natural conversational delivery style from text cues and personality."""
    if preferred_style and preferred_style in {
        "neutral", "friendly", "professional", "excited", "reassuring",
        "serious", "curious", "calm", "thoughtful",
    } and preferred_style != "neutral":
        return preferred_style  # type: ignore[return-value]

    low = text.strip().lower()
    if not low:
        return "calm" if personality_id.lower() == "jarvis" else "friendly"

    for style, cues in _STYLE_HINTS:
        if any(cue in low for cue in cues):
            return style

    if low.endswith("?"):
        return "curious"
    if personality_id.lower() == "friday":
        return "friendly"
    if len(low.split()) > 28:
        return "professional"
    return "calm"


def build_expression_directive(
    text: str,
    personality_id: str = "jarvis",
    intensity: float = 0.55,
    auto_language: bool = True,
    fallback_language: str = "en",
    preferred_style: Optional[str] = None,
) -> ExpressionDirective:
    """Build concrete instruct and prosody controls for the selected TTS engine."""
    pid = "friday" if personality_id.strip().lower() == "friday" else "jarvis"
    clamped = max(0.0, min(1.0, float(intensity)))
    lang = detect_speech_language(text, auto_detect=auto_language, fallback=fallback_language)
    style = infer_delivery_style(text, personality_id=pid, preferred_style=preferred_style)

    # Personality baseline
    if pid == "jarvis":
        base_persona = "Speak in a calm, composed, intelligent male assistant voice with clear enunciation and subtle warmth."
        base_exag = 0.25 + 0.30 * clamped
        base_cfg = 0.52
    else:
        base_persona = "Speak in a warm, friendly, confident female assistant voice with natural conversational energy."
        base_exag = 0.38 + 0.38 * clamped
        base_cfg = 0.48

    style_notes = {
        "calm": "Keep a steady, reassuring pace with smooth pauses.",
        "professional": "Use crisp, confident, measured professional delivery.",
        "friendly": "Sound warm, approachable, and naturally conversational.",
        "excited": "Add bright enthusiasm while remaining clear and articulate.",
        "reassuring": "Speak gently and reassuringly with relaxed phrasing.",
        "serious": "Use a serious, focused, grounded tone.",
        "curious": "End with an attentive, gently inquisitive inflection.",
        "thoughtful": "Use a reflective, thoughtful cadence with brief natural pauses.",
        "neutral": "Keep natural balanced pacing.",
    }
    speed_nudge = {
        "serious": 0.96,
        "thoughtful": 0.95,
        "reassuring": 0.97,
        "excited": 1.04,
        "friendly": 1.01,
        "curious": 1.0,
        "calm": 0.99,
        "professional": 1.0,
        "neutral": 1.0,
    }[style]

    # Lower cfg_weight for Hindi/Hinglish so cross-lingual prosody stays natural without English accent bleed
    if lang in ("hi", "hinglish"):
        base_cfg = min(base_cfg, 0.32)

    exag_adjust = {"excited": 0.14, "friendly": 0.06, "serious": -0.05, "calm": -0.04}.get(style, 0.0)
    final_exag = round(max(0.1, min(0.95, base_exag + exag_adjust)), 3)

    instruct = f"{base_persona} {style_notes[style]}".strip()
    return ExpressionDirective(
        style=style,
        language=lang,
        qwen_instruct=instruct,
        exaggeration=final_exag,
        cfg_weight=round(base_cfg, 3),
        speed_multiplier=speed_nudge,
    )


class ConversationalCueManager:
    """Rate-limited selector for occasional natural conversational acknowledgements.

    Never inserts repetitive fillers into every turn, greetings, errors, or stored chat text.
    """

    def __init__(self, cooldown_seconds: float = _FILLER_COOLDOWN_SECONDS) -> None:
        self.cooldown_seconds = cooldown_seconds
        self._last_used_at: float = 0.0
        self._turn_counter: int = 0

    def maybe_prefix_cue(
        self,
        sentence: str,
        personality_id: str,
        enabled: bool,
        is_first_sentence: bool,
        is_local_greeting: bool = False,
        language: str = "en",
    ) -> Optional[str]:
        """Optionally return a brief spoken cue ONLY when contextually appropriate."""
        if not enabled or not is_first_sentence or is_local_greeting:
            return None
        words = sentence.strip().split()
        if len(words) < 7:
            return None
        low = sentence.strip().lower()
        # Do not prepend fillers to warnings/errors, greetings, or sentences already starting with a cue
        if any(bad in low[:36] for bad in ("error", "sorry", "failed", "cannot", "warning", "good morning", "hello", "of course", "alright", "hmm", "sure thing")):
            return None

        now = time.monotonic()
        if now - self._last_used_at < self.cooldown_seconds:
            return None

        self._turn_counter += 1
        pid = "friday" if personality_id.strip().lower() == "friday" else "jarvis"
        pool = _PERSONALITY_FILLERS_HI[pid] if language in ("hi", "hinglish") else _PERSONALITY_FILLERS[pid]
        cue = pool[(self._turn_counter - 1) % len(pool)]
        self._last_used_at = now
        return cue
