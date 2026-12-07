"""Extension contracts for future J.A.R.V.I.S. phases.

Phase 1 defines the abstract protocols and registry only; concrete
implementations (STT, TTS, macOS automation, vision, persistent memory,
autonomous task execution) will be plugged in during Phases 2+.
"""

from jarvis.interfaces.base import (
    AutomationTool,
    MemoryRecord,
    MemoryStore,
    SpeechOutput,
    TaskExecutor,
    TaskPlan,
    VisionProvider,
    VoiceInput,
)
from jarvis.interfaces.registry import CapabilityRegistry

__all__ = [
    "AutomationTool",
    "CapabilityRegistry",
    "MemoryRecord",
    "MemoryStore",
    "SpeechOutput",
    "TaskExecutor",
    "TaskPlan",
    "VisionProvider",
    "VoiceInput",
]
