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
    r"prove|derive|analyse|analyze|evaluate|design|architect|compare|contrast|recommend|"
    r"traceback|segfault|deadlock|trade[- ]?offs?|root cause|potential causes?|time complexity|"
    r"step[- ]by[- ]step|think (?:deeply|carefully)|in detail|walk me through|"
    r"(?:write|generate|create|build|fix|review|explain|solve|plan|examine|inspect)\b.{0,80}\b"
    r"(?:code|script|query|function|algorithm|algorithms|program|app|bug|error|traceback|equation|"
    r"problem|solution|architecture|plan|itinerary|schedule|roadmap|project|directory|python|java)|"
    r"plan (?:a|an|my|our|the)|solve for|(?:code|bug|error) (?:likho|samjhao|theek)|"
    r"(?:kaun\s*sa|konsa)\s+(?:best|behtar|suitable)|(?:compare|tulna)\s+kar[oe]?)\b"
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
    performance_profile: str = "balanced",
) -> ResponsePlan:
    """An explicit API setting wins. Fast mode skips unnecessary think overhead while keeping deep paths smart."""
    if not enabled or override is not None:
        return ResponsePlan(override)
    normalized = " ".join(message.casefold().split()).strip(" .,!?।…")
    if not agent and not has_attachment:
        greet_key = re.sub(r"[\s,]+(?:jarvis|friday|sir|boss)$", "", normalized).strip()
        greeting = _GREETINGS.get(greet_key) or _GREETINGS.get(normalized)
        if greeting:
            return ResponsePlan(False, f"{greeting}, {address}." if address else f"{greeting}.")
    if model.split(":")[0].split("/")[-1].lower() != "qwen3":
        return ResponsePlan(None)
    if normalized.startswith(("what is ", "what does ", "define ")) and len(normalized.split()) <= 6:
        return ResponsePlan(False)
    is_deep = bool(_DEEP.search(normalized))
    if performance_profile == "fast" and not agent:
        return ResponsePlan(False)
    if agent:
        return ResponsePlan(True)
    return ResponsePlan(is_deep)
