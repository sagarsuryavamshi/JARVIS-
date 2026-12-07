"""Core intelligence engine, identity, session management, and local Ollama client."""

from jarvis.core.engine import JarvisEngine
from jarvis.core.identity import AssistantIdentity, IdentityManager
from jarvis.core.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaStatus,
)
from jarvis.core.session import Session, SessionManager

__all__ = [
    "AssistantIdentity",
    "IdentityManager",
    "JarvisEngine",
    "OllamaClient",
    "OllamaConnectionError",
    "OllamaError",
    "OllamaModelNotFoundError",
    "OllamaResponseError",
    "OllamaStatus",
    "Session",
    "SessionManager",
]
