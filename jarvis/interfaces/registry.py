"""Capability registry for discovering and managing Phase 2+ subsystems."""

from __future__ import annotations

from typing import Dict, List, Optional

from jarvis.interfaces.base import (
    AutomationTool,
    MemoryStore,
    SpeechOutput,
    TaskExecutor,
    VisionProvider,
    VoiceInput,
)


class CapabilityRegistry:
    """Central registry holding optional Phase 2+ subsystem implementations."""

    def __init__(self) -> None:
        self.voice_input: Optional[VoiceInput] = None
        self.speech_output: Optional[SpeechOutput] = None
        self.memory_store: Optional[MemoryStore] = None
        self.vision_provider: Optional[VisionProvider] = None
        self.task_executor: Optional[TaskExecutor] = None
        self._automation_tools: Dict[str, AutomationTool] = {}

    def register_tool(self, tool: AutomationTool) -> None:
        """Register a local automation tool by its unique name."""
        self._automation_tools[tool.name] = tool

    def get_tool(self, name: str) -> Optional[AutomationTool]:
        """Look up a registered automation tool."""
        return self._automation_tools.get(name)

    def list_tools(self) -> List[str]:
        """Return names of registered automation tools."""
        return sorted(self._automation_tools.keys())

    def describe_active(self) -> List[str]:
        """Return a human-readable list of active optional subsystems."""
        active: List[str] = []
        if self.voice_input is not None:
            active.append("voice_input")
        if self.speech_output is not None:
            active.append("speech_output")
        if self.memory_store is not None:
            active.append("memory_store")
        if self.vision_provider is not None:
            active.append("vision_provider")
        if self.task_executor is not None:
            active.append("task_executor")
        if self._automation_tools:
            active.append(f"automation_tools({len(self._automation_tools)})")
        return active
