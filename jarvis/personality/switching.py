"""Shared natural-language & wake-phrase personality switch parser (voice + typed)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from jarvis.personality.registry import PersonalityProfile

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]")

_EXPLICIT_SWITCH_VERBS = (
    "switch back to",
    "switch to",
    "change back to",
    "change to",
    "swap to",
    "hand over to",
    "pass me to",
    "transfer to",
    "connect me to",
    "talk to",
    "speak to",
    "speak with",
    "activate",
)

# Sentences like "I have a meeting on Friday" or "Tell me about Jarvis" must NEVER switch.
_LEADING_FILLER_RE = re.compile(r"^(?:please|can you|could you|would you|now)\s+")


@dataclass(frozen=True)
class PersonalitySwitchMatch:
    """Result of parsing an explicit or inline wake/switch directive."""

    profile: PersonalityProfile
    remainder: str = ""
    trigger_phrase: str = ""


def _normalize(text: str) -> str:
    return " ".join(_PUNCT_STRIP_RE.sub(" ", text.lower()).split())


def _aliases_for(profile: PersonalityProfile) -> List[str]:
    names = [profile.id, profile.assistant_name]
    stripped = _normalize(profile.assistant_name)
    aliases = []
    seen = set()
    for raw in names + [stripped]:
        norm = _normalize(raw)
        if norm and norm not in seen:
            seen.add(norm)
            aliases.append(norm)
    return aliases


def _extract_remainder_after_words(original_text: str, consumed_word_count: int) -> str:
    words = original_text.strip().split()
    if len(words) <= consumed_word_count:
        return ""
    rest = " ".join(words[consumed_word_count:]).lstrip(" ,.:;!?-")
    low_rest = rest.lower()
    for prefix in ("and ", "then ", "can you ", "could you ", "please "):
        if low_rest.startswith(prefix) and len(rest) > len(prefix):
            # Keep natural query meaning ("and what project..." -> "what project...")
            if prefix in ("and ", "then "):
                rest = rest[len(prefix) :].lstrip()
                break
    return rest


def detect_personality_switch(
    text: str,
    profiles: Iterable[PersonalityProfile],
    *,
    allow_mid_sentence_wake: bool = True,
) -> Optional[PersonalitySwitchMatch]:
    """Detect intentional personality switch or wake commands while ignoring incidental mentions.

    Examples that match:
    - "Hey Friday" / "Hey Jarvis, remember FleetCargex"
    - "Switch to Friday" / "Please switch to Jarvis and check disk space"
    - "Wake up Jarvis, check status"
    - "Please wake up Friday right now" (when allow_mid_sentence_wake=True)

    Examples that do NOT match (returns None):
    - "I have a meeting on Friday"
    - "Ask Jarvis vs Friday which is better"
    - "Remember my Jarvis project"
    """
    raw = text.strip()
    norm = _normalize(raw)
    if not norm:
        return None

    enabled_profiles = [p for p in profiles if p.enabled]
    if not enabled_profiles:
        return None

    # 1. Explicit switch verbs at start of utterance/message (longest phrase first)
    switch_candidates: List[Tuple[str, PersonalityProfile]] = []
    for profile in enabled_profiles:
        for alias in _aliases_for(profile):
            for verb in _EXPLICIT_SWITCH_VERBS:
                phrase = f"{verb} {alias}"
                switch_candidates.append((phrase, profile))
    switch_candidates.sort(key=lambda item: len(item[0]), reverse=True)

    trimmed_norm = norm
    trimmed_raw = raw
    filler_match = _LEADING_FILLER_RE.match(trimmed_norm)
    if filler_match:
        lead_words = len(filler_match.group(0).split())
        candidate_norm = trimmed_norm[filler_match.end() :]
        candidate_raw = " ".join(trimmed_raw.split()[lead_words:])
    else:
        candidate_norm = trimmed_norm
        candidate_raw = trimmed_raw

    for check_norm, check_raw in ((norm, raw), (candidate_norm, candidate_raw)):
        for phrase, profile in switch_candidates:
            if check_norm == phrase:
                return PersonalitySwitchMatch(profile=profile, remainder="", trigger_phrase=phrase)
            if check_norm.startswith(phrase + " "):
                consumed = len(phrase.split())
                remainder = _extract_remainder_after_words(check_raw, consumed)
                return PersonalitySwitchMatch(
                    profile=profile, remainder=remainder, trigger_phrase=phrase
                )

    # 2. Wake phrases ("Hey Jarvis", "Hey Friday", "Okay Jarvis", "Wake up Friday")
    wake_candidates: List[Tuple[str, PersonalityProfile]] = []
    for profile in enabled_profiles:
        for wp in profile.all_wake_phrases():
            wake_norm = _normalize(wp)
            if wake_norm:
                wake_candidates.append((wake_norm, profile))
    wake_candidates.sort(key=lambda item: len(item[0]), reverse=True)

    for wake_norm, profile in wake_candidates:
        if norm == wake_norm:
            return PersonalitySwitchMatch(profile=profile, remainder="", trigger_phrase=wake_norm)
        if norm.startswith(wake_norm + " "):
            consumed = len(wake_norm.split())
            remainder = _extract_remainder_after_words(raw, consumed)
            return PersonalitySwitchMatch(
                profile=profile, remainder=remainder, trigger_phrase=wake_norm
            )

    # 3. Mid-sentence multi-word wake phrases (e.g., "Please wake up Friday right now")
    if allow_mid_sentence_wake:
        padded = f" {norm} "
        for wake_norm, profile in wake_candidates:
            if len(wake_norm.split()) >= 2 and f" {wake_norm} " in padded:
                return PersonalitySwitchMatch(
                    profile=profile, remainder=raw, trigger_phrase=wake_norm
                )

    return None
