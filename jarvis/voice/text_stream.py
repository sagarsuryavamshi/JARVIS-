"""Streaming text filters: strip internal reasoning, markdown/symbols, and split into speakable sentences."""

from __future__ import annotations

import re
from typing import List

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
_MARKDOWN_BOLD_RE = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_MARKDOWN_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)|(?<!_)_(?!_)(.+?)(?<!_)_(?!_)")
_MARKDOWN_CODE_RE = re.compile(r"`([^`]+)`")
_HORIZONTAL_RULE_RE = re.compile(r"(?:^|\s)[-*_]{3,}(?=\s|$)")
_MARKDOWN_HEADER_RE = re.compile(r"(?:^|\s)#{1,6}\s*")
_MARKDOWN_BULLET_RE = re.compile(r"(?:^|\n)\s*[-*•]+\s+")
_EMOJI_SYMBOL_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"  # emojis, pictographs, symbols
    "\U00002600-\U000027BF"  # dingbats & misc symbols
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # ZWJ
    "]+",
    flags=re.UNICODE,
)
_LATEX_BLOCK_RE = re.compile(r"\$\$[\s\S]*?\$\$|\\\[[\s\S]*?\\\]")
_LATEX_INLINE_RE = re.compile(r"\$([^$\n]+)\$|\\\(([^)]+)\\\)")
_STRAY_SYMBOLS_RE = re.compile(r"[#*~`|]+")
_RAW_URL_RE = re.compile(r"https?://[^\s)\]>]+", re.IGNORECASE)
_CITATION_BRACKET_RE = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_WHITESPACE_RE = re.compile(r"\s+")

_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_for_speech(text: str) -> str:
    """Normalize markdown, emojis, LaTeX, and formatting artifacts so TTS reads natural prose."""
    cleaned = text
    cleaned = _FENCED_CODE_RE.sub(" (code block omitted) ", cleaned) if "```" in cleaned and len(cleaned) > 160 else _FENCED_CODE_RE.sub(" ", cleaned)
    cleaned = _LATEX_BLOCK_RE.sub(" ", cleaned)
    cleaned = _LATEX_INLINE_RE.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub("", cleaned)
    cleaned = _CITATION_BRACKET_RE.sub("", cleaned)
    cleaned = _HORIZONTAL_RULE_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_HEADER_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_BULLET_RE.sub(" ", cleaned)
    cleaned = _MARKDOWN_BOLD_RE.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = _MARKDOWN_ITALIC_RE.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = _MARKDOWN_CODE_RE.sub(r"\1", cleaned)
    cleaned = _EMOJI_SYMBOL_RE.sub(" ", cleaned)
    cleaned = _STRAY_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    # Skip chunks that have no alphanumeric speech content (e.g. lone punctuation)
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def strip_markdown_for_tts(text: str) -> str:
    """Convert full markdown assistant response into clean speakable prose without raw syntax."""
    lines = []
    in_fence = False
    added_code_note = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            if in_fence and not added_code_note:
                lines.append("Code snippet included.")
                added_code_note = True
            continue
        if in_fence:
            continue
        # Skip raw markdown table divider lines
        if stripped and all(ch in "|-: " for ch in stripped):
            continue
        lines.append(line)
    return clean_for_speech(" ".join(lines))


class ReasoningFilter:
    """Streaming filter that strips `<think>...</think>` reasoning blocks.

    Ensures internal chain-of-thought reasoning is never emitted to TTS even if
    model thinking mode is enabled.
    """

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buffer = ""

    def feed(self, chunk: str) -> str:
        """Process a streamed text chunk and return only visible/speakable text."""
        if not chunk:
            return ""

        self._buffer += chunk
        output: List[str] = []

        while self._buffer:
            if self._in_think:
                close_idx = self._buffer.find(self.CLOSE_TAG)
                if close_idx != -1:
                    self._buffer = self._buffer[close_idx + len(self.CLOSE_TAG) :]
                    self._in_think = False
                    continue
                keep = len(self.CLOSE_TAG) - 1
                if len(self._buffer) > keep:
                    self._buffer = self._buffer[-keep:]
                break
            else:
                open_idx = self._buffer.find(self.OPEN_TAG)
                if open_idx != -1:
                    if open_idx > 0:
                        output.append(self._buffer[:open_idx])
                    self._buffer = self._buffer[open_idx + len(self.OPEN_TAG) :]
                    self._in_think = True
                    continue

                hold = 0
                max_check = min(len(self._buffer), len(self.OPEN_TAG) - 1)
                for length in range(max_check, 0, -1):
                    if self.OPEN_TAG.startswith(self._buffer[-length:]):
                        hold = length
                        break

                emit_len = len(self._buffer) - hold
                if emit_len > 0:
                    output.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                break

        return "".join(output)

    def flush(self) -> str:
        """Flush any remaining non-reasoning text at end of stream."""
        if self._in_think:
            self._buffer = ""
            return ""
        remaining = self._buffer
        self._buffer = ""
        return remaining


class SentenceChunker:
    """Accumulates streamed tokens and yields natural speakable chunks for continuous TTS."""

    def __init__(self, min_chars: int = 40) -> None:
        self.min_chars = min_chars
        self._buffer = ""
        self._in_code_fence = False
        self._announced_code_skip = False

    def feed(self, text: str) -> List[str]:
        """Add streamed text and return any complete speakable chunks without reading large code blocks."""
        if not text:
            return []

        self._buffer += text
        # Skip streaming multi-token fenced code blocks cleanly during voice output
        while "```" in self._buffer:
            idx = self._buffer.find("```")
            if not self._in_code_fence:
                before = self._buffer[:idx]
                after = self._buffer[idx + 3 :]
                if not self._announced_code_skip:
                    self._announced_code_skip = True
                    self._buffer = f"{before} Code snippet included. "
                else:
                    self._buffer = f"{before} "
                self._in_code_fence = True
                # If closing fence is already in the remainder, consume it too
                if "```" in after:
                    close_idx = after.find("```")
                    self._in_code_fence = False
                    self._buffer += after[close_idx + 3 :]
                else:
                    break
            else:
                self._buffer = self._buffer[idx + 3 :]
                self._in_code_fence = False

        if self._in_code_fence:
            return []

        parts = _SENTENCE_BOUNDARY_RE.split(self._buffer)
        if len(parts) <= 1:
            return []

        ready: List[str] = []
        pending = ""
        for part in parts[:-1]:
            cleaned_part = clean_for_speech(part)
            if not cleaned_part:
                continue
            candidate = f"{pending} {cleaned_part}".strip() if pending else cleaned_part
            if len(candidate) < self.min_chars:
                pending = candidate
                continue
            ready.append(candidate)
            pending = ""

        tail = parts[-1]
        self._buffer = f"{pending} {tail}".strip() if pending else tail
        return ready

    def flush(self) -> str:
        """Flush any remaining buffered text at the end of the response."""
        if self._in_code_fence:
            self._buffer = ""
            self._in_code_fence = False
            self._announced_code_skip = False
            return ""
        cleaned = clean_for_speech(self._buffer)
        self._buffer = ""
        self._announced_code_skip = False
        return cleaned
