"""Abstract interfaces for Phase 2+ subsystems.

Each protocol defines a local-first boundary so future modules can be added
without modifying the core intelligence engine or FastAPI transport layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, runtime_checkable


@dataclass
class MemoryRecord:
    """Structured long-term memory item for future persistent memory backends."""

    record_id: str
    content: str
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    trusted: bool = True
    speaker_id: str = "owner"


@dataclass
class TaskPlan:
    """Represents a multi-step autonomous task plan."""

    task_id: str
    goal: str
    steps: List[str] = field(default_factory=list)
    status: str = "pending"


@runtime_checkable
class VoiceInput(Protocol):
    """Contract for local speech-to-text and wake-word detection (Phase 3)."""

    def configure_wake_word(self, wake_word: str, language: str = "en") -> None:
        """Update the active wake-word phrase and language at runtime."""
        ...

    async def listen_once(self) -> str:
        """Capture audio from microphone and transcribe to text."""
        ...

    async def stream_transcripts(self) -> AsyncIterator[str]:
        """Continuously yield wake-word-triggered or VAD-segmented transcripts."""
        ...


@runtime_checkable
class SpeechOutput(Protocol):
    """Contract for local text-to-speech (e.g., Kokoro / Piper / macOS say)."""

    def configure_voice(
        self,
        voice: str,
        language: str = "en",
        speaking_speed: float = 1.0,
    ) -> None:
        """Update voice profile, language, and speaking speed at runtime."""
        ...

    async def speak(self, text: str) -> None:
        """Synthesize and play speech locally."""
        ...

    async def stop(self) -> None:
        """Interrupt active speech playback."""
        ...


@runtime_checkable
class AutomationTool(Protocol):
    """Contract for macOS system automation (AppleScript, Shortcuts, Accessibility)."""

    name: str
    description: str

    async def execute(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a local automation action and return structured output."""
        ...


@runtime_checkable
class VisionProvider(Protocol):
    """Contract for local computer vision (screen capture, camera, local VLM)."""

    async def describe_screen(self, prompt: Optional[str] = None) -> str:
        """Capture and analyze current screen context locally."""
        ...


@runtime_checkable
class MemoryStore(Protocol):
    """Contract for local persistent memory (SQLite + vector embeddings)."""

    async def store(self, record: MemoryRecord) -> None:
        """Persist a memory record locally."""
        ...

    async def recall(self, query: str, limit: int = 5) -> List[MemoryRecord]:
        """Retrieve relevant memories for a query."""
        ...


@runtime_checkable
class TaskExecutor(Protocol):
    """Contract for autonomous multi-step planning and execution."""

    async def plan(self, goal: str) -> TaskPlan:
        """Decompose a user goal into verifiable local steps."""
        ...

    async def run(self, plan: TaskPlan) -> TaskPlan:
        """Execute a task plan with safety checks and progress reporting."""
        ...
