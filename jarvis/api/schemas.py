"""Pydantic request and response schemas for the J.A.R.V.I.S. FastAPI backend."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class GenerationOptions(BaseModel):
    """Optional per-request model parameter overrides."""

    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=200)
    repeat_penalty: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    num_predict: Optional[int] = Field(default=None, ge=16, le=8192)
    num_ctx: Optional[int] = Field(default=None, ge=512, le=40960)
    think: Optional[bool] = None

    def to_ollama_overrides(self) -> Dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repeat_penalty": self.repeat_penalty,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
        }


class ChatRequest(BaseModel):
    """Incoming chat message payload."""

    message: str = Field(..., min_length=1, max_length=32000)
    session_id: Optional[str] = Field(default=None, max_length=64)
    options: Optional[GenerationOptions] = None


class ChatResponse(BaseModel):
    """Non-streaming chat response payload."""

    session_id: str
    assistant_name: str
    reply: str
    model: str
    message_count: int
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


class IdentityResponse(BaseModel):
    """Current assistant identity configuration."""

    assistant_name: str
    creator: str
    address_user_as: str
    personality: str
    voice: str
    language: str
    speaking_speed: float
    wake_word: str
    greeting: str = "At your service, Sir."
    ui_accent: str = "#00B4FF"


class IdentityUpdateRequest(BaseModel):
    """Partial or full update to the assistant identity configuration."""

    assistant_name: Optional[str] = Field(default=None, min_length=1, max_length=64)
    creator: Optional[str] = Field(default=None, min_length=1, max_length=64)
    address_user_as: Optional[str] = Field(default=None, min_length=1, max_length=64)
    personality: Optional[str] = Field(default=None, min_length=1, max_length=500)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=128)
    language: Optional[str] = Field(default=None, min_length=2, max_length=32)
    speaking_speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    wake_word: Optional[str] = Field(default=None, min_length=1, max_length=64)
    greeting: Optional[str] = Field(default=None, min_length=1, max_length=200)
    ui_accent: Optional[str] = Field(default=None, min_length=4, max_length=32)


class PersonalityCreateRequest(BaseModel):
    """Payload to register a new personality."""

    id: str = Field(..., min_length=1, max_length=32, pattern=r"^[a-z0-9_-]+$")
    assistant_name: str = Field(..., min_length=1, max_length=64)
    creator: str = Field(default="User", min_length=1, max_length=64)
    address_user_as: str = Field(default="Sir", min_length=1, max_length=64)
    personality: str = Field(..., min_length=1, max_length=500)
    voice: str = Field(default="bm_george", min_length=1, max_length=128)
    macos_fallback_voice: str = Field(default="Daniel", min_length=1, max_length=64)
    language: str = Field(default="en-gb", min_length=2, max_length=32)
    speaking_speed: float = Field(default=1.0, ge=0.5, le=2.0)
    wake_phrase: str = Field(..., min_length=2, max_length=64)
    wake_phrases: List[str] = Field(default_factory=list)
    greeting: str = Field(default="How can I help?", min_length=1, max_length=200)
    ui_accent: str = Field(default="#00B4FF", min_length=4, max_length=32)
    enabled: bool = True


class PersonalityUpdateRequest(BaseModel):
    """Partial update to an existing personality."""

    assistant_name: Optional[str] = Field(default=None, min_length=1, max_length=64)
    creator: Optional[str] = Field(default=None, min_length=1, max_length=64)
    address_user_as: Optional[str] = Field(default=None, min_length=1, max_length=64)
    personality: Optional[str] = Field(default=None, min_length=1, max_length=500)
    voice: Optional[str] = Field(default=None, min_length=1, max_length=128)
    macos_fallback_voice: Optional[str] = Field(default=None, min_length=1, max_length=64)
    language: Optional[str] = Field(default=None, min_length=2, max_length=32)
    speaking_speed: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    wake_phrase: Optional[str] = Field(default=None, min_length=2, max_length=64)
    wake_phrases: Optional[List[str]] = None
    greeting: Optional[str] = Field(default=None, min_length=1, max_length=200)
    ui_accent: Optional[str] = Field(default=None, min_length=4, max_length=32)
    enabled: Optional[bool] = None


class PersonalityResponse(BaseModel):
    """Serialized personality profile."""

    id: str
    assistant_name: str
    creator: str
    address_user_as: str
    personality: str
    voice: str
    macos_fallback_voice: str
    language: str
    speaking_speed: float
    wake_phrase: str
    wake_phrases: List[str] = Field(default_factory=list)
    greeting: str
    ui_accent: str
    enabled: bool
    active: bool = False


class ToolExecuteRequest(BaseModel):
    """Direct schema-validated tool execution request."""

    tool_name: str = Field(..., min_length=1, max_length=100)
    arguments: Dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(default="api", max_length=64)
    approval_id: Optional[str] = Field(default=None, max_length=32)


class ToolExecuteResponse(BaseModel):
    """Structured tool execution response."""

    success: bool
    verified: bool
    output: str
    data: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    pending_approval_id: Optional[str] = None


class SessionCreateRequest(BaseModel):
    """Optional metadata when creating a new session."""

    session_id: Optional[str] = Field(default=None, max_length=64)
    metadata: Optional[Dict[str, Any]] = None


class MessageItem(BaseModel):
    """Serialized conversation message."""

    role: str
    content: str
    timestamp: datetime
    estimated_tokens: int


class SessionSummary(BaseModel):
    """Summary of an active conversation session."""

    session_id: str
    created_at: float
    updated_at: float
    message_count: int
    total_estimated_tokens: int
    metadata: Dict[str, Any] = Field(default_factory=dict)


class SessionDetail(SessionSummary):
    """Full session details including message history."""

    messages: List[MessageItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """System and Ollama connectivity health report."""

    status: str
    assistant_name: str
    identity: IdentityResponse
    ollama_reachable: bool
    ollama_base_url: str
    configured_model: str
    model_available: bool
    available_models: List[str] = Field(default_factory=list)
    active_subsystems: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class ConfigResponse(BaseModel):
    """Active non-sensitive runtime configuration."""

    assistant_name: str
    identity_config_path: str
    ollama_base_url: str
    ollama_model: str
    ollama_num_ctx: int
    ollama_num_predict: int
    temperature: float
    top_p: float
    top_k: int
    repeat_penalty: float
    think: bool
    max_history_tokens: int
    max_history_messages: int
    session_ttl_seconds: int
    max_sessions: int


class VoiceStatusResponse(BaseModel):
    """Local voice subsystem readiness report."""

    whisper_model: str
    whisper_model_available: bool
    kokoro_model_available: bool
    silero_vad_available: bool
    has_microphone: bool
    has_speaker: bool
    input_device_name: Optional[str] = None
    output_device_name: Optional[str] = None
    vad_threshold: float
    silence_duration_ms: int
    allow_interruption: bool
    error: Optional[str] = None
    compute_backend: Optional[str] = None
    permission_granted: bool = True
    permission_status: str = "unknown"
    fallback_notice: Optional[str] = None
