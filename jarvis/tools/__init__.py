"""Phase 4: Native macOS Control and Intelligent Tool Execution."""

from pathlib import Path
from typing import List, Optional

from jarvis.tools.browser import register_browser_tools
from jarvis.tools.developer import register_developer_tools
from jarvis.tools.files import register_file_tools
from jarvis.tools.macos import register_macos_tools
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolResult
from jarvis.tools.security import (
    ApprovalManager,
    AuditLogger,
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    EmergencyStopController,
    RiskLevel,
)


def create_default_tool_registry(
    authorized_roots: Optional[List[Path]] = None,
) -> ToolRegistry:
    """Create and populate the default Phase 4 ToolRegistry."""
    registry = ToolRegistry(authorized_roots=authorized_roots)
    register_macos_tools(registry)
    register_file_tools(registry)
    register_browser_tools(registry)
    register_developer_tools(registry)
    return registry


__all__ = [
    "ApprovalManager",
    "AuditLogger",
    "BlockedActionError",
    "ConfirmationRequiredError",
    "EmergencyStopActiveError",
    "EmergencyStopController",
    "RiskLevel",
    "ToolContext",
    "ToolDefinition",
    "ToolRegistry",
    "ToolResult",
    "create_default_tool_registry",
]
