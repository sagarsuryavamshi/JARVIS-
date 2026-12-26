"""Per-turn response selection without an additional inference call."""

from __future__ import annotations

import re
from dataclasses import dataclass

LOCAL_GREETING = "local-greeting"

# The engine processes wake phrases first. Never match just a prefix.
_GREETINGS = {
    "hi": "Hello", "hello": "Hello", "hey": "Hello",
    "good morning": "Good morning", "good afternoon": "Good afternoon",
    "good evening": "Good evening", "good night": "Good night",
    "namaste": "Namaste", "नमस्ते": "Namaste", "सुप्रभात": "Good morning",
    "गुड मॉर्निंग": "Good morning",
}
_DEEP = re.compile(
    r"\b(?:debug(?:ging)?|troubleshoot|refactor|implement|optimi[sz]e|diagnose|"
    r"prove|derive|analyse|analyze|evaluate|design|architect|compare|contrast|"
    r"traceback|segfault|deadlock|trade[- ]?offs?|root cause|time complexity|"
    r"step[- ]by[- ]step|think (?:deeply|carefully)|in detail|walk me through|"
    r"(?:write|generate|create|build|fix|review|explain|solve|plan)\b.{0,70}\b"
    r"(?:code|script|query|function|algorithm|program|app|bug|error|equation|"
    r"problem|solution|architecture|plan|itinerary|schedule|roadmap|python|java)|"
    r"plan (?:a|an|my|our|the)|solve for|(?:code|bug|error) (?:likho|samjhao|theek))\b"
    r"|```|(?:विश्लेषण|समझाओ|विस्तार से|हल करो|कोड लिखो|योजना बनाओ|तुलना)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ResponsePlan:
    think: bool | None
    greeting: str | None = None


def choose_response(
    message: str, *, model: str, address: str, enabled: bool,
    override: bool | None, agent: bool, has_attachment: bool = False,
) -> ResponsePlan:
    """An explicit API setting wins. None preserves the client's configured default."""
    if not enabled or override is not None:
        return ResponsePlan(override)
    normalized = " ".join(message.casefold().split()).strip(" .,!?।…")
    if not agent and not has_attachment:
        greeting = _GREETINGS.get(normalized)
        if greeting:
            return ResponsePlan(False, f"{greeting}, {address}." if address else f"{greeting}.")
    if model.split(":")[0].split("/")[-1].lower() != "qwen3":
        return ResponsePlan(None)
    if agent:
        return ResponsePlan(True)
    if normalized.startswith(("what is ", "what does ", "define ")) and len(normalized.split()) <= 6:
        return ResponsePlan(False)
    return ResponsePlan(bool(_DEEP.search(normalized)))
