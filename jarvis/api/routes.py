"""FastAPI route handlers for J.A.R.V.I.S."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import StreamingResponse

from pydantic import BaseModel, Field, ValidationError

from jarvis.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConfigResponse,
    HealthResponse,
    IdentityResponse,
    IdentityUpdateRequest,
    MessageItem,
    PersonalityCreateRequest,
    PersonalityResponse,
    PersonalityUpdateRequest,
    SessionCreateRequest,
    SessionDetail,
    SessionSummary,
    ToolExecuteRequest,
    ToolExecuteResponse,
    VoiceStatusResponse,
)
from jarvis.core.engine import JarvisEngine
from jarvis.core.identity import AssistantIdentity
from jarvis.personality.registry import PersonalityProfile
from collections import OrderedDict
from jarvis.tools.security import (
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    SecurityError,
    redact_sensitive_args,
)
from jarvis.voice.audio import check_audio_devices
from jarvis.voice.stt import WhisperSTT
from jarvis.core.ollama_client import (
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaResponseError,
)
from jarvis.core.session import Session

logger = logging.getLogger("jarvis.api")

router = APIRouter()


def get_engine(request: Request) -> JarvisEngine:
    """Dependency returning the initialized `JarvisEngine` from app state."""
    return request.app.state.engine


def _session_to_summary(session: Session) -> SessionSummary:
    return SessionSummary(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
        total_estimated_tokens=session.total_estimated_tokens,
        metadata=session.metadata,
    )


def _identity_to_response(identity: AssistantIdentity) -> IdentityResponse:
    return IdentityResponse(**identity.model_dump())


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check(engine: JarvisEngine = Depends(get_engine)) -> HealthResponse:
    """Check API health, current assistant identity, local Ollama connectivity, and model availability."""
    ollama_status = await engine.ollama.check_health()
    current_identity = engine.identity
    overall = (
        "ok"
        if (ollama_status.reachable and ollama_status.model_available)
        else "degraded"
    )
    return HealthResponse(
        status=overall,
        assistant_name=current_identity.assistant_name,
        identity=_identity_to_response(current_identity),
        ollama_reachable=ollama_status.reachable,
        ollama_base_url=ollama_status.base_url,
        configured_model=ollama_status.configured_model,
        model_available=ollama_status.model_available,
        available_models=ollama_status.available_models,
        active_subsystems=engine.capabilities.describe_active(),
        error=ollama_status.error,
    )


@router.get("/config", response_model=ConfigResponse, tags=["system"])
async def get_config(engine: JarvisEngine = Depends(get_engine)) -> ConfigResponse:
    """Return active model and memory-optimization settings."""
    s = engine.settings
    return ConfigResponse(
        assistant_name=engine.identity.assistant_name,
        identity_config_path=s.identity_config_path,
        ollama_base_url=s.ollama_base_url,
        ollama_model=s.ollama_model,
        ollama_num_ctx=s.ollama_num_ctx,
        ollama_num_predict=s.ollama_num_predict,
        temperature=s.temperature,
        top_p=s.top_p,
        top_k=s.top_k,
        repeat_penalty=s.repeat_penalty,
        think=s.think,
        max_history_tokens=s.max_history_tokens,
        max_history_messages=s.max_history_messages,
        session_ttl_seconds=s.session_ttl_seconds,
        max_sessions=s.max_sessions,
    )


@router.get("/identity", response_model=IdentityResponse, tags=["identity"])
async def get_identity(engine: JarvisEngine = Depends(get_engine)) -> IdentityResponse:
    """Return the current assistant identity configuration."""
    return _identity_to_response(engine.identity)


@router.put("/identity", response_model=IdentityResponse, tags=["identity"])
@router.patch("/identity", response_model=IdentityResponse, tags=["identity"])
async def update_identity(
    payload: IdentityUpdateRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> IdentityResponse:
    """Update and persist assistant identity settings at runtime."""
    updates = payload.model_dump(exclude_unset=True)
    try:
        updated = await engine.update_identity(updates)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    return _identity_to_response(updated)


@router.post("/identity/reload", response_model=IdentityResponse, tags=["identity"])
async def reload_identity(engine: JarvisEngine = Depends(get_engine)) -> IdentityResponse:
    """Reload assistant identity configuration from disk."""
    try:
        reloaded = await engine.reload_identity()
    except (ValidationError, ValueError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to reload identity config: {exc}",
        ) from exc
    return _identity_to_response(reloaded)


def _profile_to_response(profile: PersonalityProfile, active_id: str) -> PersonalityResponse:
    return PersonalityResponse(**profile.model_dump(), active=(profile.id == active_id))


@router.get("/personalities", response_model=List[PersonalityResponse], tags=["personalities"])
async def list_personalities(engine: JarvisEngine = Depends(get_engine)) -> List[PersonalityResponse]:
    """List all configured assistant personalities."""
    active = engine.active_personality
    return [_profile_to_response(p, active.id) for p in engine.personalities.list_personalities()]


@router.get("/personalities/active", response_model=PersonalityResponse, tags=["personalities"])
async def get_active_personality(engine: JarvisEngine = Depends(get_engine)) -> PersonalityResponse:
    """Return the currently active personality."""
    active = engine.active_personality
    return _profile_to_response(active, active.id)


@router.post(
    "/personalities/{personality_id}/activate",
    response_model=PersonalityResponse,
    tags=["personalities"],
)
async def activate_personality(
    personality_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> PersonalityResponse:
    """Switch the active assistant personality at runtime while preserving conversation context."""
    try:
        profile = await engine.switch_personality(personality_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _profile_to_response(profile, profile.id)


@router.post(
    "/personalities",
    response_model=PersonalityResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["personalities"],
)
async def create_personality(
    payload: PersonalityCreateRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> PersonalityResponse:
    """Register a new custom personality."""
    profile = PersonalityProfile(**payload.model_dump())
    saved = await engine.personalities.add_or_update(profile)
    return _profile_to_response(saved, engine.active_personality.id)


@router.patch(
    "/personalities/{personality_id}",
    response_model=PersonalityResponse,
    tags=["personalities"],
)
async def update_personality(
    personality_id: str,
    payload: PersonalityUpdateRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> PersonalityResponse:
    """Edit, enable, or disable an existing personality."""
    try:
        updated = await engine.personalities.update_fields(
            personality_id,
            payload.model_dump(exclude_unset=True),
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _profile_to_response(updated, engine.active_personality.id)


@router.delete("/personalities/{personality_id}", tags=["personalities"])
async def delete_personality(
    personality_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Remove a custom or non-last personality."""
    try:
        removed = await engine.personalities.remove(personality_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if not removed:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Personality '{personality_id}' not found.",
        )
    return {"id": personality_id, "deleted": True}


@router.get("/daemon/status", tags=["daemon"])
async def daemon_status(request: Request, engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Return background daemon, LaunchAgent, and voice pipeline state."""
    from jarvis.daemon.launchagent import launchctl_status

    pipeline = getattr(request.app.state, "voice_pipeline", None)
    return {
        "launch_agent": launchctl_status(),
        "voice_state": pipeline.state.value if pipeline else "inactive",
        "muted": pipeline.is_muted if pipeline else False,
        "active_personality": engine.active_personality.id,
    }


@router.post("/daemon/mute", tags=["daemon"])
async def daemon_mute(request: Request) -> dict:
    """Mute the background voice pipeline."""
    pipeline = getattr(request.app.state, "voice_pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Voice standby pipeline is not running in this process.",
        )
    pipeline.set_muted(True)
    return {"muted": True, "voice_state": pipeline.state.value}


@router.post("/daemon/unmute", tags=["daemon"])
async def daemon_unmute(request: Request) -> dict:
    """Unmute the background voice pipeline."""
    pipeline = getattr(request.app.state, "voice_pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Voice standby pipeline is not running in this process.",
        )
    pipeline.set_muted(False)
    return {"muted": False, "voice_state": pipeline.state.value}


@router.get("/tools", tags=["tools"])
async def list_tools(engine: JarvisEngine = Depends(get_engine)) -> List[dict]:
    """List all registered tools, categories, and risk levels."""
    return [
        {
            "name": t.name,
            "description": t.description,
            "category": t.category,
            "risk_level": t.risk_level.value,
            "parameters": t.parameters_model.model_json_schema(),
        }
        for t in engine.tools.list_tools()
    ]


@router.post("/tools/execute", response_model=ToolExecuteResponse, tags=["tools"])
async def execute_tool(
    payload: ToolExecuteRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> ToolExecuteResponse:
    """Execute a registered tool with schema validation and security checks."""
    try:
        res = await engine.tools.execute(
            payload.tool_name,
            payload.arguments,
            session_id=payload.session_id,
            personality_id=engine.active_personality.id,
            approval_id=payload.approval_id,
        )
        return ToolExecuteResponse(
            success=res.success,
            verified=res.verified,
            output=res.output,
            data=res.data,
            error=res.error,
        )
    except ConfirmationRequiredError as exc:
        return ToolExecuteResponse(
            success=False,
            verified=False,
            output=str(exc),
            pending_approval_id=exc.approval.approval_id,
        )
    except (BlockedActionError, EmergencyStopActiveError) as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except SecurityError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/tools/approvals", tags=["tools"])
async def list_pending_approvals(
    session_id: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """List pending confirmation requests with sensitive arguments redacted."""
    return [
        {
            "approval_id": a.approval_id,
            "tool_name": a.tool_name,
            "summary": a.summary,
            "session_id": a.session_id,
            "expires_at": a.expires_at,
            "approved": a.approved,
            "arguments": redact_sensitive_args(a.arguments),
            "risk_level": "CONFIRMATION_REQUIRED",
        }
        for a in engine.tools.approvals.get_pending(session_id=session_id)
    ]


@router.post("/tools/approve/{approval_id}", response_model=ToolExecuteResponse, tags=["tools"])
async def approve_and_execute(
    approval_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> ToolExecuteResponse:
    """Approve a pending action and immediately execute it."""
    try:
        pending = engine.tools.approvals.approve(approval_id)
        res = await engine.tools.execute(
            pending.tool_name,
            pending.arguments,
            session_id=pending.session_id,
            personality_id=engine.active_personality.id,
            approval_id=pending.approval_id,
        )
        return ToolExecuteResponse(
            success=res.success,
            verified=res.verified,
            output=res.output,
            data=res.data,
            error=res.error,
        )
    except SecurityError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/tools/deny/{approval_id}", tags=["tools"])
async def deny_approval(
    approval_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Deny and discard a pending action."""
    denied = engine.tools.approvals.deny(approval_id)
    if not denied:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Approval not found.")
    return {"approval_id": approval_id, "denied": True}


@router.post("/tools/emergency-stop", tags=["tools"])
async def trigger_emergency_stop(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Trigger global emergency stop, halting all tool executions."""
    engine.tools.emergency_stop.trigger("API emergency stop")
    return {"emergency_stop": True}


@router.post("/tools/emergency-stop/clear", tags=["tools"])
async def clear_emergency_stop(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Clear the global emergency stop."""
    engine.tools.emergency_stop.clear()
    return {"emergency_stop": False}


class MemoryCreateBody(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    category: str = "personal"
    ui_category: Optional[str] = None
    pinned: bool = False


class MemoryPatchBody(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=2000)
    category: Optional[str] = None
    ui_category: Optional[str] = None
    pinned: Optional[bool] = None


class MemoryBulkDeleteBody(BaseModel):
    ids: List[str] = Field(default_factory=list)


class MemoryClearBody(BaseModel):
    ui_category: Optional[str] = None
    all: bool = False
    confirm: bool = False


class MemoryImportBody(BaseModel):
    memories: List[Dict[str, Any]] = Field(default_factory=list)


def _serialize_memory_item(m: Any, score: Optional[float] = None) -> dict:
    from jarvis.memory.store import infer_ui_category

    meta = getattr(m, "metadata", {}) or {}
    ui_cat = infer_ui_category(m.category, m.content, meta)
    out = {
        "id": m.id,
        "category": m.category.value,
        "ui_category": ui_cat,
        "content": m.content,
        "source_type": m.source_type,
        "source_ref": m.source_ref,
        "personality_id": m.personality_id,
        "confidence": m.confidence,
        "importance": m.importance,
        "is_confirmed": m.is_confirmed,
        "pinned": bool(meta.get("pinned", False)),
        "metadata": meta,
        "created_at": m.created_at,
        "updated_at": m.updated_at,
    }
    if score is not None:
        out["score"] = round(float(score), 4)
    return out


@router.get("/memory/stats", tags=["memory"])
async def memory_stats(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Return persistent memory database statistics."""
    return await engine.memory.get_stats()


@router.get("/memory", tags=["memory"])
async def list_memories(
    category: Optional[str] = None,
    ui_category: Optional[str] = None,
    limit: int = 200,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """List active permanent memories."""
    from jarvis.memory.models import MemoryCategory

    cat = MemoryCategory(category) if category else None
    items = await engine.memory.list_memories(category=cat, limit=limit)
    serialized = [_serialize_memory_item(m) for m in items]
    if ui_category:
        target = ui_category.strip().lower()
        serialized = [m for m in serialized if m["ui_category"] == target]
    return serialized


@router.get("/memory/search", tags=["memory"])
async def search_memories(
    q: str,
    limit: int = 24,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """Semantic search across permanent memories."""
    items = await engine.memory.search(q, limit=limit, min_relevance=0.15)
    return [_serialize_memory_item(m, score=m.score) for m in items]


@router.post("/memory", tags=["memory"])
async def create_memory(
    content: Optional[str] = None,
    category: str = "personal",
    body: Optional[MemoryCreateBody] = Body(default=None),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Store a new permanent memory."""
    from jarvis.memory.models import MemoryCategory
    from jarvis.memory.store import UI_MEMORY_CATEGORIES

    raw_content = (body.content if body is not None else content) or ""
    raw_cat = (body.category if body is not None else category) or "personal"
    try:
        cat = MemoryCategory(raw_cat.strip().lower())
    except ValueError:
        cat = MemoryCategory.PERSONAL

    meta: Dict[str, Any] = {}
    if body is not None:
        if body.ui_category and body.ui_category.strip().lower() in UI_MEMORY_CATEGORIES:
            meta["ui_category"] = body.ui_category.strip().lower()
        if body.pinned:
            meta["pinned"] = True

    was_enabled = engine.memory.is_enabled
    # Manual dashboard additions are explicitly user-initiated; remember() respects is_enabled.
    if not raw_content.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Memory content cannot be empty.")

    entry, status_msg = await engine.memory.remember(
        raw_content,
        category=cat,
        source_type="user_dashboard" if body is not None else "user_explicit",
        personality_id=engine.active_personality.id,
        importance=0.92 if meta.get("pinned") else 0.72,
        metadata=meta,
    )
    if entry is None:
        if not was_enabled:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Automatic memory storage is disabled. Enable memory before adding entries.",
            )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=status_msg)
    item = _serialize_memory_item(entry)
    item["status"] = status_msg
    return item


@router.patch("/memory/{memory_id}", tags=["memory"])
async def update_memory(
    memory_id: str,
    content: Optional[str] = None,
    body: Optional[MemoryPatchBody] = Body(default=None),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Edit an existing permanent memory content, category, or pinned status."""
    from jarvis.memory.models import MemoryCategory

    next_content = body.content if (body is not None and body.content is not None) else content
    next_cat = None
    if body is not None and body.category:
        try:
            next_cat = MemoryCategory(body.category.strip().lower())
        except ValueError:
            next_cat = None
    try:
        updated = await engine.memory.update_memory_entry(
            memory_id,
            content=next_content,
            category=next_cat,
            ui_category=body.ui_category if body is not None else None,
            pinned=body.pinned if body is not None else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")
    return _serialize_memory_item(updated)


@router.post("/memory/bulk-delete", tags=["memory"])
async def bulk_delete_memories(
    body: MemoryBulkDeleteBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Delete multiple selected memories and their embeddings."""
    _require_desktop_token(request)
    deleted = await engine.memory.delete_memories(body.ids)
    return {"deleted": deleted}


@router.post("/memory/clear", tags=["memory"])
async def clear_memories_dashboard(
    body: MemoryClearBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Clear selected memory category or all permanent memories (preserving conversation history)."""
    _require_desktop_token(request)
    if not body.confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit confirmation is required to clear memories.",
        )
    if body.all:
        cnt = await engine.memory.clear_all_memories_only()
        return {"cleared": cnt, "scope": "all"}
    if body.ui_category:
        cnt = await engine.memory.clear_by_ui_category(body.ui_category)
        return {"cleared": cnt, "scope": body.ui_category}
    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Specify ui_category or all=true.")


@router.get("/memory/export-json", tags=["memory"])
async def export_memories_json_payload(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return structured JSON export of all memories for download."""
    _require_desktop_token(request)
    return await engine.memory.export_memories_payload()


@router.post("/memory/import", tags=["memory"])
async def import_memories_json_payload(
    body: MemoryImportBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Validate and import JSON memory entries."""
    _require_desktop_token(request)
    return await engine.memory.import_memories_payload(body.memories)


@router.delete("/memory/{memory_id}", tags=["memory"])
async def delete_memory(
    memory_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Delete a memory and its associated embedding."""
    deleted = await engine.memory.delete_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")
    return {"id": memory_id, "deleted": True}


@router.post("/memory/export", tags=["memory"])
async def export_memories(
    output_path: str = "data/memory_export.json",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Export all memories, projects, tasks, and summaries to JSON."""
    dest = await engine.memory.export_json(output_path)
    return {"exported_to": str(dest)}


@router.post("/memory/backup", tags=["memory"])
async def backup_memories(
    backup_path: str = "data/memory_backup.db",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Create an online SQLite backup of the permanent memory database."""
    dest = await engine.memory.backup_db(backup_path)
    return {"backup_path": str(dest)}


@router.post("/memory/restore", tags=["memory"])
async def restore_memories(
    backup_path: str = "data/memory_backup.db",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Restore permanent memory from a SQLite backup."""
    try:
        await engine.memory.restore_db(backup_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"restored_from": backup_path}


@router.post("/memory/enable", tags=["memory"])
async def enable_memory(engine: JarvisEngine = Depends(get_engine)) -> dict:
    await engine.memory.set_enabled(True)
    return {"enabled": True}


@router.post("/memory/disable", tags=["memory"])
async def disable_memory(engine: JarvisEngine = Depends(get_engine)) -> dict:
    await engine.memory.set_enabled(False)
    return {"enabled": False}


@router.get("/memory/projects", tags=["memory"])
async def list_projects(engine: JarvisEngine = Depends(get_engine)) -> List[dict]:
    return [p.__dict__ for p in await engine.memory.list_projects()]


@router.get("/memory/tasks", tags=["memory"])
async def list_tasks(engine: JarvisEngine = Depends(get_engine)) -> List[dict]:
    return [t.__dict__ for t in await engine.memory.list_tasks()]


@router.get("/system/hardware", tags=["system"])
async def system_hardware(
    refresh: bool = False,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return sanitized unified hardware intelligence + backwards-compatible host summary."""
    from dataclasses import asdict
    from jarvis.platform import (
        detect_hardware_profile,
        get_capability_registry,
        get_hardware_service,
        get_platform_adapter,
    )

    hw = asdict(detect_hardware_profile())
    adapter = get_platform_adapter()
    hw["native_automation_supported"] = adapter.supports_native_automation()
    cap_reg = get_capability_registry()
    hw["capabilities"] = {k: v.state.value for k, v in cap_reg.list_all().items()}
    unified = await get_hardware_service().get_profile(
        force_refresh=refresh,
        ollama_client=engine.ollama,
        settings=engine.settings,
    )
    hw["hardware_intelligence"] = unified.to_dict()
    return hw


@router.get("/system/models/recommend", tags=["system"])
async def recommend_system_models(
    refresh: bool = False,
    mode: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return hardware-aware AI model catalog, compatibility, memory budget, and setup preparation."""
    return await engine.get_model_recommendations(force_refresh=refresh, performance_mode=mode)


@router.post("/system/models/apply", tags=["system"])
async def apply_system_model_configuration(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Validate, snapshot, apply, and verify AI model configuration with automatic rollback."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    res = await engine.apply_model_configuration(payload)
    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None and (res.get("applied") or res.get("rolled_back")):
        await bridge.broadcast(DesktopEnvelope(event_type="settings_updated", payload={"settings": res["settings"]}))
        await bridge.broadcast(DesktopEnvelope(event_type="state_update", payload=bridge.snapshot_state()))
    return res


@router.post("/system/models/rollback", tags=["system"])
async def rollback_system_model_configuration(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Restore the last known working AI model configuration."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    res = await engine.rollback_model_configuration()
    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None and res.get("restored"):
        await bridge.broadcast(DesktopEnvelope(event_type="settings_updated", payload={"settings": res["settings"]}))
        await bridge.broadcast(DesktopEnvelope(event_type="state_update", payload=bridge.snapshot_state()))
    return res


@router.get("/permissions/status", tags=["permissions"])
async def get_permissions_status(
    refresh: bool = False,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return cross-platform OS + JARVIS feature permission status, folders, and onboarding summary."""
    perms = [r.to_dict() for r in engine.permissions.inspect_all(force_refresh=refresh)]
    folders = [f.to_dict() for f in engine.permissions.get_authorized_folder_rules()]
    return {
        "permissions": perms,
        "authorized_folders": folders,
        "onboarding": engine.permissions.get_onboarding_summary(),
    }


@router.post("/permissions/preference", tags=["permissions"])
async def update_permission_preference(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Enable/disable a persistent JARVIS feature permission with immediate live device stop on revoke."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    key = str(payload.get("preference_key") or "").strip()
    enabled = bool(payload.get("enabled", False))
    res = await engine.permissions.set_feature_preference(key, enabled)
    if not res.get("ok"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res.get("message", "Invalid preference"))
    if key == "voice_enabled" and not enabled:
        bridge = getattr(request.app.state, "desktop_bridge", None)
        if bridge is not None:
            try:
                await bridge.set_voice_muted(True)
            except Exception:
                pass
    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        await bridge.broadcast(DesktopEnvelope(event_type="settings_updated", payload={"settings": engine.desktop_settings.as_dict()}))
    return res


@router.post("/permissions/request", tags=["permissions"])
async def request_permission_check(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Single-flight user-initiated permission status check & OS settings guidance."""
    _require_desktop_token(request)
    pid = str(payload.get("permission_id") or "").strip()
    return await engine.permissions.request_permission(pid)


@router.post("/permissions/open-settings", tags=["permissions"])
async def open_permission_system_settings(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Open OS privacy settings page cleanly for the specified permission identifier."""
    _require_desktop_token(request)
    pid = str(payload.get("permission_id") or "").strip()
    return await asyncio.to_thread(engine.permissions.open_system_settings, pid)


@router.post("/permissions/folders", tags=["permissions"])
async def authorize_folder_access(
    request: Request,
    payload: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Add or update a scoped authorized folder (`read_only` or `read_write`)."""
    _require_desktop_token(request)
    raw_path = str(payload.get("path") or "").strip()
    access = "read_only" if str(payload.get("access") or "").lower() == "read_only" else "read_write"
    try:
        return await engine.permissions.add_authorized_folder(raw_path, access=access, label=payload.get("label"))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.delete("/permissions/folders", tags=["permissions"])
async def revoke_folder_access(
    request: Request,
    path: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Remove a remembered folder authorization."""
    _require_desktop_token(request)
    return await engine.permissions.remove_authorized_folder(path)


@router.post("/agent/tasks", tags=["agent"])
async def create_agent_task(
    objective: str,
    session_id: str = "api",
    autonomy_mode: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Create, plan, and execute an autonomous multi-step task."""
    from jarvis.agent import AutonomyMode

    mode = AutonomyMode(autonomy_mode) if autonomy_mode else None
    task = await engine.agent.create_and_run_task(
        objective,
        session_id=session_id,
        personality_id=engine.active_personality.id,
        autonomy_mode=mode,
    )
    return task.model_dump()


@router.get("/agent/tasks", tags=["agent"])
async def list_agent_tasks(
    session_id: Optional[str] = None,
    limit: int = 50,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """List persistent multi-step agent tasks with sensitive arguments redacted."""
    from jarvis.agent.orchestrator import AgentOrchestrator

    tasks = await engine.agent.list_tasks(session_id=session_id, limit=limit)
    pending_map = {a.approval_id: a for a in engine.tools.approvals.get_pending()}
    out = []
    for t in tasks:
        d = AgentOrchestrator.sanitize_task_for_api(t)
        if t.pending_approval_id and t.pending_approval_id in pending_map:
            ap = pending_map[t.pending_approval_id]
            d["pending_approval"] = {
                "approval_id": ap.approval_id,
                "tool_name": ap.tool_name,
                "summary": ap.summary,
                "arguments": redact_sensitive_args(ap.arguments),
                "risk_level": "CONFIRMATION_REQUIRED",
                "session_id": ap.session_id,
            }
        out.append(d)
    return out


@router.get("/agent/tasks/{task_id}", tags=["agent"])
async def get_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Inspect an agent task, its plan, step statuses, and execution history."""
    from jarvis.agent.orchestrator import AgentOrchestrator

    task = await engine.agent.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    return AgentOrchestrator.sanitize_task_for_api(task)


@router.get("/desktop/conversations/{conversation_id}/tasks", tags=["desktop"])
async def list_desktop_conversation_tasks(
    conversation_id: str,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return sanitized task progress snapshots scoped to a conversation for UI reconnect restoration."""
    _require_desktop_token(request)
    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        snaps = list(bridge._task_snapshots_by_conv.get(conversation_id, {}).values())
        if snaps:
            return {"conversation_id": conversation_id, "tasks": snaps}

    persisted = await engine.agent.list_tasks(session_id=conversation_id, limit=6)
    return {
        "conversation_id": conversation_id,
        "tasks": [t.to_progress_snapshot() for t in persisted],
    }


@router.get("/agent/tasks/{task_id}/stream", tags=["agent"])
async def stream_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> StreamingResponse:
    """Stream real-time SSE progress events for a task (for Tauri UI / clients)."""
    import asyncio
    from dataclasses import asdict

    task = await engine.agent.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")

    async def _gen() -> AsyncIterator[str]:
        q: asyncio.Queue = asyncio.Queue()

        def _cb(ev) -> None:
            if ev.task_id == task_id:
                q.put_nowait(asdict(ev))

        engine.agent.subscribe(_cb)
        try:
            yield f"data: {json.dumps({'task_id': task_id, 'state': task.state.value, 'progress': task.progress})}\n\n"
            while True:
                curr = await engine.agent.get_task(task_id)
                if curr and curr.state.value in ("COMPLETED", "PARTIALLY_COMPLETED", "FAILED", "CANCELLED"):
                    break
                try:
                    item = await asyncio.wait_for(q.get(), timeout=1.0)
                    yield f"data: {json.dumps(item)}\n\n"
                except asyncio.TimeoutError:
                    continue
        finally:
            engine.agent.unsubscribe(_cb)

    return StreamingResponse(_gen(), media_type="text/event-stream")


class BrowserOpenUrlBody(BaseModel):
    url: str = Field(..., min_length=1, max_length=2000)
    new_tab: bool = True


@router.post("/browser/open", tags=["browser"])
async def open_url_in_managed_browser(
    body: BrowserOpenUrlBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Safely open a cited or requested http/https URL inside the managed Phase 10.1 browser."""
    _require_desktop_token(request)
    from jarvis.tools.browser import validate_safe_url

    safe_url = validate_safe_url(body.url)
    action = "new_tab" if body.new_tab else "navigate"
    res = await engine.tools.execute(
        "browser_action",
        {"action": action, "url": safe_url},
        personality_id=engine.active_personality.id,
    )
    if not res.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.output or res.error or "Failed to open URL in managed browser.",
        )
    return {"opened": True, "url": res.data.get("url", safe_url), "title": res.data.get("title", "")}


# ----------------------------------------------------------------------
# Phase 9.9: Centralized Settings, Export/Import, Voice Preview & Diagnostics
# ----------------------------------------------------------------------


class DesktopSettingsResetBody(BaseModel):
    category: Optional[str] = None
    confirm: bool = False


class DesktopSettingsImportBody(BaseModel):
    settings: Optional[Dict[str, Any]] = None
    payload: Optional[Dict[str, Any]] = None


class VoicePreviewBody(BaseModel):
    personality_id: str = "jarvis"
    voice: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    volume: float = Field(default=1.0, ge=0.0, le=1.0)
    text: Optional[str] = None


def _collect_audio_devices_safe() -> Dict[str, List[Dict[str, Any]]]:
    inputs: List[Dict[str, Any]] = []
    outputs: List[Dict[str, Any]] = []
    try:
        from jarvis.platform.audio_backend import enumerate_portaudio_devices

        all_devs = enumerate_portaudio_devices()
        if all_devs:
            for d in all_devs:
                item = d.to_dict()
                if d.kind == "input":
                    inputs.append(item)
                else:
                    outputs.append(item)
            return {"input_devices": inputs, "output_devices": outputs}

        import sounddevice as sd

        devs = sd.query_devices()
        for idx, d in enumerate(devs):
            name = str(d.get("name", f"Device {idx}"))
            if int(d.get("max_input_channels", 0) or 0) > 0:
                inputs.append({"index": idx, "name": name})
            if int(d.get("max_output_channels", 0) or 0) > 0:
                outputs.append({"index": idx, "name": name})
    except Exception:
        pass
    return {"input_devices": inputs, "output_devices": outputs}


def _collect_voices_safe(engine: JarvisEngine) -> List[Dict[str, str]]:
    from jarvis.voice.tts import QWEN3_TTS_SPEAKERS

    voices: List[Dict[str, str]] = [
        {"id": "bm_george", "label": "George — British Male (Default J.A.R.V.I.S.)", "lang": "en-gb"},
        {"id": "bm_daniel", "label": "Daniel — British Male", "lang": "en-gb"},
        {"id": "bm_fable", "label": "Fable — British Male", "lang": "en-gb"},
        {"id": "bm_lewis", "label": "Lewis — British Male", "lang": "en-gb"},
        {"id": "bf_emma", "label": "Emma — British Female", "lang": "en-gb"},
        {"id": "bf_isabella", "label": "Isabella — British Female", "lang": "en-gb"},
        {"id": "af_heart", "label": "Heart — American Female (Default FRIDAY)", "lang": "en-us"},
        {"id": "af_bella", "label": "Bella — American Female", "lang": "en-us"},
        {"id": "af_sarah", "label": "Sarah — American Female", "lang": "en-us"},
        {"id": "af_nova", "label": "Nova — American Female", "lang": "en-us"},
        {"id": "am_adam", "label": "Adam — American Male", "lang": "en-us"},
        {"id": "am_michael", "label": "Michael — American Male", "lang": "en-us"},
        {"id": "hm_omega", "label": "Omega — Hindi Male (Kokoro)", "lang": "hi"},
        {"id": "hm_psi", "label": "Psi — Hindi Male (Kokoro)", "lang": "hi"},
        {"id": "hf_alpha", "label": "Alpha — Hindi Female (Kokoro)", "lang": "hi"},
        {"id": "hf_beta", "label": "Beta — Hindi Female (Kokoro)", "lang": "hi"},
    ]
    voices.extend(QWEN3_TTS_SPEAKERS)
    return voices


def _collect_tts_engines_safe(engine: JarvisEngine) -> Dict[str, Any]:
    from jarvis.voice.tts import (
        ChatterboxMultilingualProvider,
        IsolatedTTSWorkerClient,
        KokoroTTSProvider,
        MacOSSayTTSProvider,
        Qwen3TTSProvider,
        WindowsSapiTTSProvider,
    )

    s = engine.settings
    worker = IsolatedTTSWorkerClient(python_bin=s.tts_worker_python)
    kokoro = KokoroTTSProvider(s.kokoro_model_path, s.kokoro_voices_path)
    qwen = Qwen3TTSProvider(worker, model_path=s.qwen3_tts_model_path)
    cb = ChatterboxMultilingualProvider(worker, model_path=s.chatterbox_model_path, kokoro_provider=kokoro)
    macos = MacOSSayTTSProvider()
    win_sapi = WindowsSapiTTSProvider()
    return {
        "qwen3-tts": {
            "label": "Qwen3-TTS 0.6B CustomVoice",
            "available": qwen.is_available(),
            "role": "Primary expressive English engine (Apple Silicon)",
        },
        "chatterbox": {
            "label": "Chatterbox Multilingual v3",
            "available": cb.is_available(),
            "role": "Hindi & Hinglish multilingual engine (Apple Silicon)",
        },
        "kokoro": {
            "label": "Kokoro-82M ONNX",
            "available": kokoro.is_available(),
            "role": "Cross-platform local neural speech engine",
        },
        "macos": {
            "label": "macOS Native Speech",
            "available": macos.is_available(),
            "role": "Native macOS fallback",
        },
        "windows-sapi": {
            "label": "Windows SAPI5 Speech",
            "available": win_sapi.is_available(),
            "role": "Native Windows offline fallback",
        },
    }


async def _gather_settings_runtime(engine: JarvisEngine) -> Dict[str, Any]:
    import platform as _plat
    import socket as _sock
    from pathlib import Path as _Path
    from jarvis import __version__
    from jarvis.platform import get_hardware_service, get_platform_adapter
    from jarvis.tools.browser import get_browser_manager

    ollama_status = await engine.ollama.check_health()
    hw_intel = (
        await get_hardware_service().get_profile(
            ollama_client=engine.ollama,
            settings=engine.settings,
        )
    ).to_dict()
    model_recs = await engine.get_model_recommendations(force_refresh=False)
    audio_devs = _collect_audio_devices_safe()
    adapter = get_platform_adapter()
    detailed_perms = (
        adapter.check_all_permissions()
        if hasattr(adapter, "check_all_permissions")
        else {}
    )
    managed_stat = await get_browser_manager().health_check()
    chrome_app = _Path("/Applications/Google Chrome.app").exists() if _plat.system() == "Darwin" else False
    b_cfg = engine.desktop_settings.get().browser
    # Fast non-blocking check if local internet DNS is reachable without making heavy web requests
    internet_ok = False
    try:
        await asyncio.to_thread(_sock.getaddrinfo, "duckduckgo.com", 443, type=_sock.SOCK_STREAM)
        internet_ok = True
    except OSError:
        internet_ok = False

    return {
        "app_name": "JARVIS",
        "app_version": __version__,
        "active_phase": "Phase 11.4 — Cross-Application Workflows, Delegation & Planning",
        "platform": {
            "system": _plat.system(),
            "release": _plat.release(),
            "machine": _plat.machine(),
            "python": _plat.python_version(),
        },
        "ollama": {
            "reachable": ollama_status.reachable,
            "base_url": ollama_status.base_url,
            "configured_model": engine.ollama.model,
            "available_models": ollama_status.available_models,
        },
        "services": {
            "ollama": {
                "label": "Local Ollama LLM",
                "available": ollama_status.reachable,
                "detail": f"{engine.ollama.model} ({len(ollama_status.available_models)} model(s))" if ollama_status.reachable else "Not running on 127.0.0.1:11434",
            },
            "vaani_asr": (
                lambda _desc: {
                    "label": "Vaani-1 Speech Recognition",
                    "available": _desc.vaani_multilingual_ready,
                    "detail": f"{_desc.preferred_compute_backend} · {'Ready' if _desc.model_exists else 'Model missing'}",
                }
            )(
                __import__("jarvis.voice.stt", fromlist=["inspect_asr_runtime_compatibility"]).inspect_asr_runtime_compatibility(
                    model_name=engine.settings.whisper_model,
                    models_dir=engine.settings.whisper_models_dir,
                )
            ),
            "vision_model": {
                "label": "Vision Engine",
                "available": ollama_status.reachable,
                "detail": getattr(engine.settings, "vision_model", "qwen2.5vl:7b"),
            },
            "embedding_model": {
                "label": "Memory Embeddings",
                "available": ollama_status.reachable,
                "detail": engine.settings.memory_embedding_model,
            },
            "managed_browser": {
                "label": "Managed Playwright Browser",
                "available": bool(managed_stat.get("available")),
                "detail": (
                    f"Running ({managed_stat.get('tab_count', 0)} tab(s), recoveries={managed_stat.get('recovery_attempts', 0)})"
                    if managed_stat.get("running")
                    else ("Ready (lazy launch)" if managed_stat.get("available") else "Unavailable")
                ),
            },
            "personal_chrome": {
                "label": "Personal Google Chrome",
                "available": chrome_app,
                "detail": (
                    "Installed · Tab discovery enabled"
                    if (chrome_app and getattr(b_cfg, "allow_personal_chrome_tabs", False))
                    else ("Installed · Tab discovery disabled (opt-in)" if chrome_app else "Not installed")
                ),
            },
            "internet": {
                "label": "Internet Connectivity",
                "available": internet_ok,
                "detail": "Online" if internet_ok else "Offline (local features still available)",
            },
        },
        "voices": _collect_voices_safe(engine),
        "tts_engines": _collect_tts_engines_safe(engine),
        "input_devices": audio_devs["input_devices"],
        "output_devices": audio_devs["output_devices"],
        "detailed_permissions": detailed_perms,
        "permission_records": [r.to_dict() for r in engine.permissions.inspect_all()],
        "authorized_folders": [f.to_dict() for f in engine.permissions.get_authorized_folder_rules()],
        "hardware_intelligence": hw_intel,
        "model_recommendations": model_recs,
        "unsupported_options": [
            "voice_pitch (Kokoro-82M ONNX fixed pitch per voice profile)",
            "custom_wake_word_phrase (Sherpa-ONNX keyword model uses Hey Jarvis / Hey Friday)",
        ],
        "restart_required_fields": [
            "general.startup_mode",
            "general.start_minimized",
            "mic.input_device",
            "voice.output_device",
            "developer.log_level",
        ],
    }


@router.get("/desktop/settings", tags=["desktop"])
async def get_all_desktop_settings(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return full versioned desktop settings plus live hardware/model runtime info."""
    _require_desktop_token(request)
    conv_prefs = await engine.conversations.get_preferences()
    await engine.desktop_settings.bootstrap_from_runtime(
        conv_prefs=conv_prefs,
        default_model=engine.settings.ollama_model,
        memory_enabled=engine.memory.is_enabled,
        autonomy_mode=engine.agent.autonomy_mode.value,
    )
    runtime = await _gather_settings_runtime(engine)
    return {
        "settings": engine.desktop_settings.as_dict(),
        "runtime": runtime,
    }


@router.patch("/desktop/settings", tags=["desktop"])
async def patch_all_desktop_settings(
    request: Request,
    updates: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Validate, atomically persist, apply at runtime, and broadcast updated settings."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    try:
        cfg = await engine.desktop_settings.patch(updates)
        await engine.apply_desktop_settings(cfg)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="settings_updated",
                payload={"settings": cfg.model_dump()},
            )
        )
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="state_update",
                payload=bridge.snapshot_state(),
            )
        )
    return {"settings": cfg.model_dump(), "saved": True}


@router.post("/desktop/settings/reset", tags=["desktop"])
async def reset_all_desktop_settings(
    body: DesktopSettingsResetBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Reset one category or all preferences without touching memories or conversations."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    if not body.category and not body.confirm:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Confirmation required.")
    try:
        cfg = await engine.desktop_settings.reset(category=body.category)
        await engine.apply_desktop_settings(cfg)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="settings_updated",
                payload={"settings": cfg.model_dump()},
            )
        )
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="state_update",
                payload=bridge.snapshot_state(),
            )
        )
    return {"settings": cfg.model_dump(), "reset": True}


@router.get("/desktop/settings/export", tags=["desktop"])
async def export_desktop_settings(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Export sanitized JSON settings (excludes tokens, credentials, memories, and chats)."""
    _require_desktop_token(request)
    return engine.desktop_settings.export_payload()


@router.post("/desktop/settings/import", tags=["desktop"])
async def import_desktop_settings(
    request: Request,
    body: Dict[str, Any] = Body(...),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Validate and apply an imported settings JSON payload cleanly."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    try:
        cfg = await engine.desktop_settings.import_payload(body)
        await engine.apply_desktop_settings(cfg)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="settings_updated",
                payload={"settings": cfg.model_dump()},
            )
        )
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="state_update",
                payload=bridge.snapshot_state(),
            )
        )
    return {"settings": cfg.model_dump(), "imported": True}


@router.post("/voice/preview", tags=["voice"])
async def preview_voice_sample(
    body: VoicePreviewBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Speak a short voice sample locally without triggering Ollama, tools, or memory writes."""
    _require_desktop_token(request)
    from jarvis.voice.audio import InterruptibleAudioPlayer
    from jarvis.voice.tts import (
        VoiceSynthesizer,
        resolve_kokoro_lang,
        resolve_macos_fallback_voice,
    )

    pid = body.personality_id.strip().lower()
    profile = engine.personalities.get(pid) or engine.active_personality
    voice_id = (body.voice or profile.voice).strip()
    target_lang = resolve_kokoro_lang(profile.language, voice_id)
    target_fb = resolve_macos_fallback_voice(voice_id, profile.macos_fallback_voice)
    sample_text = (
        body.text.strip()
        if body.text and body.text.strip()
        else (
            (
                "नमस्ते! मैं फ्राइडे हूँ, आपकी सहायता के लिए तैयार हूँ।"
                if pid == "friday"
                else "नमस्ते सर, मैं जार्विस हूँ। सभी सिस्टम सामान्य रूप से काम कर रहे हैं।"
            )
            if target_lang == "hi"
            else (
                f"Hello, this is {profile.assistant_name}. Systems are nominal."
                if pid == "friday"
                else f"Good day, Sir. {profile.assistant_name} online and ready."
            )
        )
    )

    # Stop any ongoing read-aloud or prior preview before playing the new sample
    bridge = getattr(request.app.state, "desktop_bridge", None)
    if bridge is not None:
        try:
            await bridge.stop_speaking_aloud()
        except Exception:
            pass
    prev_player = getattr(request.app.state, "_voice_preview_player", None)
    if prev_player is not None:
        try:
            prev_player.stop()
        except Exception:
            pass

    cfg = engine.desktop_settings.get()
    tts: Optional[VoiceSynthesizer] = getattr(request.app.state, "_voice_preview_tts", None)
    if tts is None:
        s = engine.settings
        tts = VoiceSynthesizer(
            kokoro_model_path=s.kokoro_model_path,
            kokoro_voices_path=s.kokoro_voices_path,
            voice=voice_id,
            language=target_lang,
            speaking_speed=body.speed,
            voice_override=None,
            macos_fallback_voice=target_fb,
            tts_engine=cfg.voice.tts_engine,
            performance_mode=cfg.voice.performance_mode,
            expression_intensity=cfg.voice.expression_intensity,
            natural_expressions=cfg.voice.natural_expressions,
            auto_language_detection=cfg.voice.auto_language_detection,
            qwen3_tts_model_path=s.qwen3_tts_model_path,
            chatterbox_model_path=s.chatterbox_model_path,
            tts_worker_python=s.tts_worker_python,
            tts_idle_unload_seconds=s.tts_idle_unload_seconds,
            tts_refs_dir=s.tts_refs_dir,
        )
        tts.personality_id = pid
        request.app.state._voice_preview_tts = tts
    else:
        tts.voice_override = None
        tts.configure_voice(voice_id, target_lang, body.speed, personality_id=pid)
        tts.configure_speech_options(
            tts_engine=cfg.voice.tts_engine,
            performance_mode=cfg.voice.performance_mode,
            expression_intensity=cfg.voice.expression_intensity,
            natural_expressions=cfg.voice.natural_expressions,
            auto_language_detection=cfg.voice.auto_language_detection,
        )
        tts.macos_fallback_voice = target_fb
    tts.set_output_volume(body.volume)

    synth_res = await asyncio.to_thread(tts.synthesize_with_details, sample_text)
    samples, sr = synth_res.samples, synth_res.sample_rate
    played = False
    if len(samples) > 0:
        player = InterruptibleAudioPlayer(
            output_device=cfg.voice.output_device,
            auto_fallback=bool(getattr(cfg.voice, "auto_fallback_device", False)),
        )
        request.app.state._voice_preview_player = player
        played = bool(await player.play(samples, sr))
    return {"played": played, "voice": voice_id, "speed": body.speed, "backend": synth_res.engine}


@router.get("/desktop/diagnostics", tags=["desktop"])
async def get_sanitized_diagnostics(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return sanitized diagnostic info without tokens, API keys, or personal data."""
    _require_desktop_token(request)
    from jarvis.platform import get_platform_adapter

    runtime = await _gather_settings_runtime(engine)
    perms = get_platform_adapter().check_vision_permissions()
    return {
        "app_name": runtime["app_name"],
        "app_version": runtime["app_version"],
        "active_phase": runtime["active_phase"],
        "platform": runtime["platform"],
        "ollama": runtime["ollama"],
        "permissions": perms,
        "detailed_permissions": runtime.get("detailed_permissions", {}),
        "memory_enabled": engine.memory.is_enabled,
        "autonomy_mode": engine.agent.autonomy_mode.value,
        "active_personality": engine.active_personality.id,
        "vision_model": engine.settings.vision_model,
    }


@router.post("/desktop/system/wake", tags=["desktop"])
async def handle_system_wake_recovery(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Safely re-verify Ollama, audio devices, and active voice stream after macOS wake without duplicating pipelines."""
    _require_desktop_token(request)
    from jarvis.api.desktop_bridge import DesktopEnvelope

    ollama_status = await engine.ollama.check_health()
    bridge = getattr(request.app.state, "desktop_bridge", None)
    recovered_mic = False
    if bridge is not None and bridge.voice_active and not bridge._mic_muted:
        vp = getattr(bridge, "_voice_pipeline", None)
        if vp is not None and hasattr(vp, "_recover_microphone"):
            try:
                await vp._recover_microphone()
                recovered_mic = True
            except Exception:
                pass
        await bridge.broadcast(
            DesktopEnvelope(
                event_type="state_update",
                payload=bridge.snapshot_state(),
            )
        )
    return {
        "ok": True,
        "ollama_reachable": ollama_status.reachable,
        "recovered_mic": recovered_mic,
    }


# ---- Phase 9.1: Authenticated Desktop WebSocket & Voice Control ----


def _require_desktop_token(request: Request) -> None:
    expected = os.environ.get("JARVIS_DESKTOP_TOKEN", "").strip()
    if not expected:
        return
    token = (
        request.query_params.get("token")
        or request.headers.get("X-Jarvis-Token")
        or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
    )
    if token != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid desktop session token.")


class DesktopConversationCreate(BaseModel):
    conversation_id: Optional[str] = None
    title: str = "New Chat"
    personality_id: Optional[str] = None
    temporary: bool = False


class DesktopConversationPatch(BaseModel):
    title: Optional[str] = Field(default=None, max_length=140)
    pinned: Optional[bool] = None
    archived: Optional[bool] = None
    personality_id: Optional[str] = None
    activate: bool = False
    temporary: bool = False


class DesktopPreferencesPatch(BaseModel):
    restore_last_conversation: Optional[bool] = None
    last_conversation_id: Optional[str] = None
    auto_speak_replies: Optional[bool] = None
    show_timestamps: Optional[bool] = None


class DesktopAttachmentUpload(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    content_base64: str = Field(..., min_length=1)
    conversation_id: str = "desktop"
    temporary: bool = False


class DesktopCaptureRequest(BaseModel):
    conversation_id: str = "desktop"
    temporary: bool = False
    mode: str = "active_window"


class DesktopSaveFileRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content: str = Field(...)


@router.get("/desktop/state", tags=["desktop"])
async def get_desktop_state(request: Request) -> dict:
    """Return synchronized assistant, personality, microphone, and Ollama state for desktop UI."""
    bridge = request.app.state.desktop_bridge
    return await bridge.refresh_health()


@router.get("/desktop/capabilities", tags=["desktop"])
async def get_desktop_capabilities(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return cross-platform desktop UI, tray, shortcut, session, and runtime prerequisites."""
    from jarvis.platform import get_platform_adapter, get_platform_adapter_registry

    reg = get_platform_adapter_registry()
    info = reg.get_platform_info()
    adapter = get_platform_adapter()
    cap_snap = reg.get_capability_registry().snapshot()
    session_limits = (
        adapter.get_session_limitations() if hasattr(adapter, "get_session_limitations") else []
    )
    runtime_prereqs: Dict[str, Any] = {}
    if info.os_family == "windows":
        runtime_prereqs = {
            "webview_runtime": "Microsoft Edge WebView2 Evergreen Runtime",
            "vc_redist": "Visual C++ 2015-2022 Redistributable (optional depending on Python wheels)",
            "notes": "No automatic runtime installation is performed; Phase 13 installer handles prerequisites.",
        }
    elif info.os_family == "linux":
        runtime_prereqs = {
            "webview_runtime": "webkit2gtk-4.1",
            "audio_tools": ["wpctl (PipeWire)", "pactl (PulseAudio)", "amixer (ALSA)"],
            "desktop_tools": ["xdg-open", "notify-send", "grim/scrot", "nmcli", "wmctrl (X11)"],
            "session_type": info.display_server or "unknown",
        }
    elif info.os_family == "macos":
        runtime_prereqs = {
            "webview_runtime": "WKWebView (built into macOS)",
        }

    return {
        "platform": info.to_dict(),
        "capabilities": cap_snap["capabilities"],
        "desktop": {
            "titlebar_style": "overlay_traffic_lights" if info.os_family == "macos" else "custom_native_controls",
            "window_controls_side": "left" if info.os_family == "macos" else "right",
            "shortcut_modifier": "Cmd" if info.os_family == "macos" else "Ctrl",
            "session_limitations": session_limits,
            "voice_permission_granted": bool(
                next(
                    (
                        r.effective_allowed
                        for r in engine.permissions.inspect_all()
                        if r.permission_id == "microphone"
                    ),
                    False,
                )
            ),
        },
        "runtime_prerequisites": runtime_prereqs,
    }


@router.post("/desktop/mic/toggle", tags=["desktop"])
async def toggle_desktop_mic(request: Request) -> dict:
    """Toggle microphone mute/voice standby from menu bar, global shortcuts, or floating mode."""
    _require_desktop_token(request)
    bridge = request.app.state.desktop_bridge
    return await bridge.toggle_mic_state()


@router.post("/desktop/personality/switch", tags=["desktop"])
async def switch_desktop_personality(
    request: Request,
    personality_id: Optional[str] = None,
) -> dict:
    """Switch or cycle personality cleanly from menu bar or shortcuts."""
    _require_desktop_token(request)
    bridge = request.app.state.desktop_bridge
    return await bridge.switch_personality_synced(personality_id)


@router.get("/desktop/preferences", tags=["desktop"])
async def get_desktop_preferences(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    return await engine.conversations.get_preferences()


@router.patch("/desktop/preferences", tags=["desktop"])
async def update_desktop_preferences(
    body: DesktopPreferencesPatch,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    return await engine.conversations.update_preferences(body.model_dump(exclude_none=True))


@router.get("/desktop/conversations", tags=["desktop"])
async def list_desktop_conversations(
    request: Request,
    q: str = "",
    include_archived: bool = True,
    limit: int = 120,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    items = await engine.conversations.list_conversations(
        query=q,
        include_archived=include_archived,
        limit=max(1, min(300, limit)),
    )
    return {"conversations": [c.to_dict() for c in items]}


@router.post("/desktop/conversations", tags=["desktop"])
async def create_desktop_conversation(
    body: DesktopConversationCreate,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    bridge = request.app.state.desktop_bridge
    pid = (body.personality_id or engine.active_personality.id).strip().lower()
    if body.temporary:
        import uuid

        cid = body.conversation_id or f"tmp-{uuid.uuid4().hex[:12]}"
        await bridge.set_active_conversation(cid, temporary=True)
        return {
            "conversation": {
                "id": cid,
                "title": body.title or "Temporary Chat",
                "is_auto_title": True,
                "pinned": False,
                "archived": False,
                "temporary": True,
                "personality_id": pid,
                "created_at": "",
                "updated_at": "",
                "message_count": 0,
                "preview": "",
                "last_speaker": "",
            }
        }
    conv = await engine.conversations.create_conversation(
        conversation_id=body.conversation_id,
        title=body.title or "New Chat",
        personality_id=pid,
    )
    engine.invalidate_conversation_context(conv.id)
    await bridge.set_active_conversation(conv.id, temporary=False)
    return {"conversation": conv.to_dict()}


@router.get("/desktop/conversations/{conversation_id}", tags=["desktop"])
async def get_desktop_conversation(
    conversation_id: str,
    request: Request,
    activate: bool = True,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    data = await engine.conversations.get_conversation(conversation_id)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    if activate:
        bridge = request.app.state.desktop_bridge
        await bridge.set_active_conversation(conversation_id, temporary=False)
    return data


@router.patch("/desktop/conversations/{conversation_id}", tags=["desktop"])
async def update_desktop_conversation(
    conversation_id: str,
    body: DesktopConversationPatch,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    updated = await engine.conversations.update_conversation(
        conversation_id,
        title=body.title,
        pinned=body.pinned,
        archived=body.archived,
        personality_id=body.personality_id,
    )
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    if body.activate:
        bridge = request.app.state.desktop_bridge
        await bridge.set_active_conversation(conversation_id, temporary=body.temporary)
    return {"conversation": updated.to_dict()}


@router.delete("/desktop/conversations/{conversation_id}", tags=["desktop"])
async def delete_desktop_conversation(
    conversation_id: str,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    deleted, _att_ids = await engine.conversations.delete_conversation(conversation_id)
    await engine.sessions.delete_session(conversation_id)
    engine.invalidate_conversation_context(conversation_id)
    removed_files = engine.attachments.cleanup_conversation(conversation_id)
    return {"deleted": deleted or removed_files > 0, "removed_attachments": removed_files}


@router.get("/desktop/conversations/{conversation_id}/export", tags=["desktop"])
async def export_desktop_conversation(
    conversation_id: str,
    request: Request,
    format: str = "markdown",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    res = await engine.conversations.export_conversation(conversation_id, fmt=format)
    if res is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
    filename, content = res
    return {"filename": filename, "content": content}


@router.post("/desktop/attachments", tags=["desktop"])
async def upload_desktop_attachment(
    body: DesktopAttachmentUpload,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    raw_b64 = body.content_base64.split(",", 1)[-1].strip()
    try:
        raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid attachment encoding: {exc}") from exc
    try:
        staged = await engine.attachments.stage_bytes(
            filename=body.filename,
            raw_bytes=raw_bytes,
            conversation_id=body.conversation_id,
            temporary=body.temporary,
        )
        return {"attachment": staged.to_metadata()}
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Could not read attachment: {exc}") from exc


@router.delete("/desktop/attachments/{attachment_id}", tags=["desktop"])
async def delete_desktop_attachment(
    attachment_id: str,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    return {"deleted": engine.attachments.remove(attachment_id)}


@router.post("/desktop/capture/screen", tags=["desktop"])
async def capture_screen_attachment(
    request: Request,
    body: DesktopCaptureRequest = Body(default_factory=DesktopCaptureRequest),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    from pathlib import Path
    from jarvis.vision.models import CaptureMode

    try:
        mode = CaptureMode(body.mode)
    except ValueError:
        mode = CaptureMode.ACTIVE_WINDOW

    try:
        cap_res = await engine.vision.screen.capture(mode=mode)
        if not cap_res.success or not cap_res.image_path:
            raise RuntimeError(cap_res.error or "Screen capture failed.")
        cap_path = Path(cap_res.image_path)
        try:
            staged = await engine.attachments.stage_local_path(
                cap_path,
                conversation_id=body.conversation_id,
                temporary=body.temporary,
            )
            return {"attachment": staged.to_metadata(), "capture_meta": cap_res.model_dump()}
        finally:
            try:
                cap_path.unlink(missing_ok=True)
            except OSError:
                pass
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/desktop/capture/camera", tags=["desktop"])
async def capture_camera_attachment(
    request: Request,
    body: DesktopCaptureRequest = Body(default_factory=DesktopCaptureRequest),
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    from pathlib import Path

    was_active = engine.camera.is_active
    try:
        if not was_active:
            engine.camera.start()
        frame_path = await engine.camera.capture_frame()
        try:
            staged = await engine.attachments.stage_local_path(
                frame_path,
                conversation_id=body.conversation_id,
                temporary=body.temporary,
            )
            return {"attachment": staged.to_metadata()}
        finally:
            try:
                Path(frame_path).unlink(missing_ok=True)
            except OSError:
                pass
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    finally:
        if not was_active and engine.camera.is_active:
            engine.camera.stop()


@router.post("/desktop/save-file", tags=["desktop"])
async def save_desktop_file(
    body: DesktopSaveFileRequest,
    request: Request,
) -> dict:
    _require_desktop_token(request)
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    saved_path = await asyncio.to_thread(adapter.save_text_with_dialog, body.filename, body.content)
    return {"saved": saved_path is not None, "path": saved_path}


@router.post("/voice/control", tags=["voice"])
async def control_voice_pipeline(
    request: Request,
    action: str,
    session_id: Optional[str] = None,
    hands_free: bool = False,
) -> dict:
    """Start, stop, mute, or unmute the managed VoicePipeline from the desktop UI."""
    bridge = request.app.state.desktop_bridge
    act = action.lower().strip()
    if act == "start":
        return await bridge.start_voice(session_id=session_id, hands_free=hands_free)
    if act == "stop":
        return await bridge.stop_voice()
    if act == "mute":
        return await bridge.set_muted(True)
    if act == "unmute":
        return await bridge.set_muted(False)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Invalid voice action. Use start, stop, mute, or unmute.",
    )


@router.websocket("/ws/desktop")
async def desktop_websocket(websocket: WebSocket) -> None:
    """Authenticated localhost WebSocket bridge for real-time desktop state and streaming chat."""
    import os

    expected = os.environ.get("JARVIS_DESKTOP_TOKEN", "").strip()
    if expected:
        token = websocket.query_params.get("token") or websocket.headers.get("X-Jarvis-Token") or ""
        if token != expected:
            await websocket.close(code=4401)
            return

    bridge = websocket.app.state.desktop_bridge
    await bridge.connect(websocket)
    try:
        while True:
            data = await websocket.receive_json()
            await bridge.handle_ws_message(websocket, data)
    except WebSocketDisconnect:
        bridge.disconnect(websocket)
    except Exception:
        bridge.disconnect(websocket)


@router.post("/agent/tasks/{task_id}/approve", tags=["agent"])
async def approve_agent_task(
    task_id: str,
    approval_id: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    try:
        task = await engine.agent.approve_task(task_id, approval_id=approval_id)
        return task.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/agent/tasks/{task_id}/pause", tags=["agent"])
async def pause_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    try:
        return (await engine.agent.pause_task(task_id)).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/agent/tasks/{task_id}/resume", tags=["agent"])
async def resume_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    try:
        return (await engine.agent.resume_task(task_id, personality_id=engine.active_personality.id)).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/agent/tasks/{task_id}/cancel", tags=["agent"])
async def cancel_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    try:
        from jarvis.agent.orchestrator import AgentOrchestrator

        return AgentOrchestrator.sanitize_task_for_api(await engine.agent.cancel_task(task_id))
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/agent/tasks/{task_id}/retry", tags=["agent"])
async def retry_agent_task(
    task_id: str,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    try:
        from jarvis.agent.orchestrator import AgentOrchestrator

        task = await engine.agent.retry_task(task_id, personality_id=engine.active_personality.id)
        return AgentOrchestrator.sanitize_task_for_api(task)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


class AgentTaskClearBody(BaseModel):
    task_ids: List[str] = Field(default_factory=list)
    confirm: bool = False


@router.post("/agent/tasks/clear", tags=["agent"])
async def clear_agent_tasks(
    body: AgentTaskClearBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    _require_desktop_token(request)
    if not body.task_ids and not body.confirm:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Confirmation required.")
    deleted = await engine.agent.clear_finished_tasks(body.task_ids or None)
    return {"deleted": deleted}


@router.patch("/agent/autonomy", tags=["agent"])
async def set_autonomy_mode(mode: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    from jarvis.agent import AutonomyMode

    try:
        updated = engine.agent.set_autonomy_mode(AutonomyMode(mode.lower()))
        return {"autonomy_mode": updated.value}
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/voice/speaker", tags=["voice"])
async def get_speaker_profile_status(request: Request, engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Inspect owner voice profile enrollment and guest-mode status."""
    from jarvis.voice.speaker import SpeakerVerifier

    pipeline = getattr(request.app.state, "voice_pipeline", None)
    verifier = (
        pipeline.speaker_verifier
        if pipeline is not None
        else SpeakerVerifier(
            model_path=engine.settings.speaker_model_path,
            profile_path=engine.settings.speaker_profile_path,
            similarity_threshold=engine.settings.speaker_similarity_threshold,
            owner_only_mode=engine.settings.owner_only_mode,
            guest_mode=engine.settings.guest_mode,
        )
    )
    return {
        "enrolled": verifier.is_enrolled,
        "model_available": verifier.is_model_available,
        "similarity_threshold": verifier.similarity_threshold,
        "owner_only_mode": verifier.owner_only_mode,
        "guest_mode": verifier.guest_mode,
    }


@router.post("/voice/speaker/guest", tags=["voice"])
async def set_guest_mode(enabled: bool, request: Request) -> dict:
    """Manually enable or disable guest mode on the active voice pipeline."""
    pipeline = getattr(request.app.state, "voice_pipeline", None)
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Voice standby pipeline is not running in this process.",
        )
    pipeline.speaker_verifier.guest_mode = enabled
    return {"guest_mode": enabled}


@router.delete("/voice/speaker", tags=["voice"])
async def delete_speaker_profile(request: Request, engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Delete the enrolled owner voiceprint profile."""
    from jarvis.voice.speaker import SpeakerVerifier

    pipeline = getattr(request.app.state, "voice_pipeline", None)
    verifier = (
        pipeline.speaker_verifier
        if pipeline is not None
        else SpeakerVerifier(
            model_path=engine.settings.speaker_model_path,
            profile_path=engine.settings.speaker_profile_path,
        )
    )
    deleted = verifier.delete_profile()
    return {"deleted": deleted}


@router.get("/voice/status", response_model=VoiceStatusResponse, tags=["voice"])
async def voice_status(engine: JarvisEngine = Depends(get_engine)) -> VoiceStatusResponse:
    """Inspect local STT, TTS, VAD, and cross-platform audio device readiness."""
    from pathlib import Path

    s = engine.settings
    cfg = engine.desktop_settings.get()
    stt = WhisperSTT(
        model_name=s.whisper_model,
        models_dir=s.whisper_models_dir,
        n_threads=s.whisper_threads,
    )
    runtime_desc = stt.inspect_runtime()
    mic_pref = cfg.mic.input_device if cfg.mic.input_device is not None else s.mic_device
    out_pref = cfg.voice.output_device if cfg.voice.output_device is not None else s.output_device
    audio = check_audio_devices(
        mic_device=mic_pref,
        output_device=out_pref,
        auto_fallback=bool(getattr(cfg.mic, "auto_fallback_device", False)),
    )
    return VoiceStatusResponse(
        whisper_model=s.whisper_model,
        whisper_model_available=stt.resolve_model_path() is not None,
        kokoro_model_available=(
            Path(s.kokoro_model_path).is_file() and Path(s.kokoro_voices_path).is_file()
        ),
        silero_vad_available=Path(s.silero_vad_model_path).is_file(),
        has_microphone=audio.has_input,
        has_speaker=audio.has_output,
        input_device_name=audio.input_name,
        output_device_name=audio.output_name,
        vad_threshold=s.vad_threshold,
        silence_duration_ms=s.silence_duration_ms,
        allow_interruption=s.allow_interruption,
        error=audio.error,
        compute_backend=runtime_desc.preferred_compute_backend,
        permission_granted=audio.permission_granted,
        permission_status=audio.permission_status,
        fallback_notice=audio.fallback_notice,
    )


@router.get("/voice/device-status", tags=["voice"])
async def voice_device_status(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Inspect active audio backends, selected microphone/output, permissions, and device list."""
    cfg = engine.desktop_settings.get()
    s = engine.settings
    mic_pref = cfg.mic.input_device if cfg.mic.input_device is not None else s.mic_device
    out_pref = cfg.voice.output_device if cfg.voice.output_device is not None else s.output_device
    status = check_audio_devices(
        mic_device=mic_pref,
        output_device=out_pref,
        auto_fallback=bool(getattr(cfg.mic, "auto_fallback_device", False)),
    )
    devs = _collect_audio_devices_safe()
    return {
        "has_microphone": status.has_input,
        "has_speaker": status.has_output,
        "input_device_name": status.input_name,
        "output_device_name": status.output_name,
        "selection_source": status.selection_source,
        "host_api": status.host_api,
        "fallback_notice": status.fallback_notice,
        "permission_granted": status.permission_granted,
        "permission_status": status.permission_status,
        "permission_settings_url": status.permission_settings_url,
        "auto_fallback_device": bool(getattr(cfg.mic, "auto_fallback_device", False)),
        "error": status.error,
        "input_devices": devs["input_devices"],
        "output_devices": devs["output_devices"],
    }


@router.post("/voice/mic-test", tags=["voice"])
async def test_microphone_level(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Measure transient microphone input level on demand without persisting raw audio."""
    _require_desktop_token(request)
    from jarvis.voice.audio import AudioDeviceError, MicrophoneStream, compute_normalized_level

    body: Dict[str, Any] = {}
    try:
        raw = await request.json()
        if isinstance(raw, dict):
            body = raw
    except Exception:
        body = {}

    cfg = engine.desktop_settings.get()
    target_device = body.get("input_device", cfg.mic.input_device)
    duration_s = max(0.25, min(1.2, float(body.get("duration_seconds", 0.6))))
    auto_fallback = bool(getattr(cfg.mic, "auto_fallback_device", False))

    probe = MicrophoneStream(
        sample_rate=engine.settings.voice_sample_rate,
        chunk_samples=engine.settings.voice_chunk_samples,
        device=target_device,
        auto_fallback=auto_fallback,
        owner_id="settings_mic_test",
    )
    peak_level = 0.0
    speech_detected = False
    try:
        await probe.start()
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            frame = await probe.read_frame(timeout=0.15)
            if frame is None:
                continue
            lvl, _ = compute_normalized_level(frame)
            if lvl > peak_level:
                peak_level = lvl
            if lvl >= 0.08:
                speech_detected = True
        return {
            "ok": True,
            "level": round(peak_level, 3),
            "speech_detected": speech_detected,
            "device_name": probe.resolved_device_name or "System Default",
            "notice": probe.last_selection_notice,
        }
    except AudioDeviceError as exc:
        return {
            "ok": False,
            "level": 0.0,
            "speech_detected": False,
            "device_name": target_device or "System Default",
            "error": str(exc),
        }
    finally:
        await probe.stop()


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(
    payload: ChatRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> ChatResponse:
    """Send a message to J.A.R.V.I.S. and receive a complete response."""
    overrides = payload.options.to_ollama_overrides() if payload.options else None
    think = payload.options.think if payload.options else None

    try:
        reply = await engine.chat(
            user_message=payload.message,
            session_id=payload.session_id,
            option_overrides=overrides,
            think=think,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except OllamaConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    except OllamaResponseError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)
        ) from exc

    return ChatResponse(
        session_id=reply.session_id,
        assistant_name=reply.assistant_name,
        reply=reply.content,
        model=reply.model,
        message_count=reply.message_count,
        total_duration_ms=reply.total_duration_ms,
        prompt_eval_count=reply.prompt_eval_count,
        eval_count=reply.eval_count,
    )


@router.post("/chat/stream", tags=["chat"])
async def chat_stream(
    payload: ChatRequest,
    engine: JarvisEngine = Depends(get_engine),
) -> StreamingResponse:
    """Stream J.A.R.V.I.S. response tokens as Server-Sent Events (SSE)."""
    if not payload.message.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User message cannot be empty.",
        )

    overrides = payload.options.to_ollama_overrides() if payload.options else None
    think = payload.options.think if payload.options else None

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for event in engine.chat_stream(
                user_message=payload.message,
                session_id=payload.session_id,
                option_overrides=overrides,
                think=think,
            ):
                data: dict = {
                    "session_id": event.session_id,
                    "assistant_name": event.assistant_name,
                    "content": event.content,
                    "done": event.done,
                }
                if event.done:
                    data.update(
                        {
                            "model": event.model,
                            "message_count": event.message_count,
                            "total_duration_ms": event.total_duration_ms,
                            "prompt_eval_count": event.prompt_eval_count,
                            "eval_count": event.eval_count,
                            "sources": event.sources,
                        }
                    )
                yield f"data: {json.dumps(data)}\n\n"
        except OllamaError as exc:
            logger.error("Streaming error: %s", exc)
            yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"
        except Exception as exc:  # pragma: no cover - defensive SSE safeguard
            logger.exception("Unexpected error during chat stream")
            yield f"data: {json.dumps({'error': str(exc), 'done': True})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/sessions",
    response_model=SessionSummary,
    status_code=status.HTTP_201_CREATED,
    tags=["sessions"],
)
async def create_session(
    payload: Optional[SessionCreateRequest] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> SessionSummary:
    """Create a new conversation session."""
    session = await engine.sessions.create_session(
        session_id=payload.session_id if payload else None,
        metadata=payload.metadata if payload else None,
    )
    return _session_to_summary(session)


@router.get("/sessions", response_model=List[SessionSummary], tags=["sessions"])
async def list_sessions(
    engine: JarvisEngine = Depends(get_engine),
) -> List[SessionSummary]:
    """List active conversation sessions."""
    sessions = await engine.sessions.list_sessions()
    return [_session_to_summary(s) for s in sessions]


@router.get("/sessions/{session_id}", response_model=SessionDetail, tags=["sessions"])
async def get_session(
    session_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> SessionDetail:
    """Retrieve a session and its conversation history."""
    session = await engine.sessions.get_session(session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return SessionDetail(
        session_id=session.session_id,
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=session.message_count,
        total_estimated_tokens=session.total_estimated_tokens,
        metadata=session.metadata,
        messages=[
            MessageItem(
                role=m.role,
                content=m.content,
                timestamp=m.timestamp,
                estimated_tokens=m.estimated_tokens,
            )
            for m in session.messages
        ],
    )


@router.post("/sessions/{session_id}/clear", tags=["sessions"])
async def clear_session(
    session_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Clear all messages in an existing session."""
    cleared = await engine.sessions.clear_session(session_id)
    if not cleared:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return {"session_id": session_id, "cleared": True}


@router.delete("/sessions/{session_id}", tags=["sessions"])
async def delete_session(
    session_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Delete a conversation session."""
    deleted = await engine.sessions.delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session '{session_id}' not found.",
        )
    return {"session_id": session_id, "deleted": True}


# ---- Phase 7: Computer Vision, Screen Awareness, Camera & Gesture APIs ----


@router.get("/vision/status", tags=["vision"])
async def vision_status(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Inspect vision permissions, active screen/camera/gesture sessions, OCR, and model config."""
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    ocr_caps = (
        engine.vision.ocr.inspect_capabilities()
        if hasattr(engine.vision.ocr, "inspect_capabilities")
        else {"active_backend": getattr(engine.vision.ocr, "name", "apple-vision")}
    )
    model_desc = await engine.vision.inspect_model_compatibility()
    return {
        "vision_model": engine.settings.vision_model,
        "vision_model_loaded": model_desc.available,
        "vision_model_info": model_desc.to_dict(),
        "ocr_capabilities": ocr_caps,
        "permissions": adapter.check_vision_permissions(),
        "detailed_permissions": adapter.check_all_permissions() if hasattr(adapter, "check_all_permissions") else {},
        "displays": adapter.get_displays(),
        "screen_session": engine.vision.screen.session_status(),
        "camera": engine.camera.status(),
        "gesture": engine.gesture.status(),
    }


@router.post("/vision/screen/start", tags=["vision"])
async def start_screen_session(
    mode: str = "active_window",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    from jarvis.vision.models import CaptureMode

    try:
        cm = CaptureMode(mode.lower())
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return engine.vision.screen.start_session(cm)


@router.post("/vision/screen/stop", tags=["vision"])
async def stop_screen_session(engine: JarvisEngine = Depends(get_engine)) -> dict:
    return engine.vision.screen.stop_session()


@router.post("/vision/screen/observe", tags=["vision"])
async def observe_screen_endpoint(
    prompt: str = "What is on my screen?",
    mode: str = "active_window",
    remember: bool = False,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    from jarvis.vision.models import CaptureMode

    try:
        cm = CaptureMode(mode.lower())
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    obs = await engine.vision.observe_screen(prompt=prompt, mode=cm)
    memory_id = None
    if remember and obs.route_used != "unavailable":
        entry = await engine.vision.remember_observation(
            obs,
            authorized=True,
            personality_id=engine.active_personality.id,
        )
        memory_id = entry.id if entry else None
    payload = obs.model_dump()
    payload["memory_id"] = memory_id
    return payload


@router.get("/vision/camera/list", tags=["vision"])
async def list_cameras(engine: JarvisEngine = Depends(get_engine)) -> dict:
    return {"cameras": engine.camera.list_cameras(), "active": engine.camera.is_active}


@router.post("/vision/camera/start", tags=["vision"])
async def start_camera(
    device_index: Optional[int] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    try:
        return engine.camera.start(device_index)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/vision/camera/stop", tags=["vision"])
async def stop_camera(engine: JarvisEngine = Depends(get_engine)) -> dict:
    return engine.camera.stop()


@router.post("/vision/camera/observe", tags=["vision"])
async def observe_camera(
    prompt: str = "Describe what is visible in front of the camera.",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    if not engine.camera.is_active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Camera is turned off.")
    frame_path = await engine.camera.capture_frame()
    try:
        obs = await engine.vision.analyze_image(frame_path, prompt=prompt)
    finally:
        from pathlib import Path as _Path

        try:
            _Path(frame_path).unlink(missing_ok=True)
        except OSError:
            pass
    return obs.model_dump()


@router.post("/vision/gesture/config", tags=["vision"])
async def configure_gesture(
    enabled: bool,
    cursor_enabled: Optional[bool] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    return engine.gesture.set_enabled(enabled, cursor_enabled=cursor_enabled)


@router.get("/vision/memories", tags=["vision"])
async def list_visual_memories(
    limit: int = 20,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    entries = await engine.vision.list_visual_memories(limit=limit)
    return [
        {
            "id": e.id,
            "content": e.content,
            "confidence": e.confidence,
            "metadata": e.metadata,
            "created_at": e.created_at,
        }
        for e in entries
    ]


@router.delete("/vision/memories/{memory_id}", tags=["vision"])
async def delete_visual_memory(
    memory_id: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    deleted = await engine.vision.delete_visual_memory(memory_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Visual memory not found.")
    return {"deleted": True, "memory_id": memory_id}


@router.post("/vision/model/unload", tags=["vision"])
async def unload_vision_model(engine: JarvisEngine = Depends(get_engine)) -> dict:
    unloaded = await engine.vision.unload_vision_model()
    return {"unloaded": unloaded, "model": engine.settings.vision_model}


_TRANSIENT_VISION_FRAMES: "OrderedDict[str, bytes]" = OrderedDict()


def _put_transient_frame(png_or_jpg_bytes: bytes) -> str:
    import uuid as _uuid

    fid = _uuid.uuid4().hex[:12]
    _TRANSIENT_VISION_FRAMES[fid] = png_or_jpg_bytes
    while len(_TRANSIENT_VISION_FRAMES) > 6:
        _TRANSIENT_VISION_FRAMES.popitem(last=False)
    return fid


class VisionScreenCaptureBody(BaseModel):
    mode: str = "full_display"
    window_id: Optional[int] = None
    region: Optional[List[int]] = None


class VisionScreenAnalyzeBody(BaseModel):
    frame_id: Optional[str] = None
    prompt: str = "Describe what is on this screen."
    mode: str = "analyze"  # "analyze" | "ocr"


class VisionImageAnalyzeBody(BaseModel):
    image_base64: str = Field(..., min_length=1)
    filename: str = "image.png"
    prompt: str = "Describe what is visible in this image."
    mode: str = "analyze"  # "analyze" | "ocr"


@router.get("/vision/windows", tags=["vision"])
async def list_vision_windows(request: Request) -> dict:
    """List capturable application windows excluding J.A.R.V.I.S. overlays."""
    _require_desktop_token(request)
    from jarvis.platform import get_platform_adapter

    raw = get_platform_adapter().list_windows()
    filtered = [
        w
        for w in raw
        if str(w.get("app_name", "")).strip().lower() not in ("j.a.r.v.i.s.", "jarvis-desktop", "jarvis")
        and int(w.get("width", 0)) >= 80
        and int(w.get("height", 0)) >= 80
    ]
    return {"windows": filtered[:30]}


@router.websocket("/vision/camera/ws")
async def stream_camera_websocket(websocket: WebSocket) -> None:
    """Stream smooth binary JPEG frames over localhost WebSocket while camera is active."""
    import os

    expected = os.environ.get("JARVIS_DESKTOP_TOKEN", "").strip()
    supplied = websocket.query_params.get("token") or websocket.headers.get("X-Jarvis-Token") or ""
    if expected and supplied != expected:
        await websocket.close(code=4401)
        return

    engine: JarvisEngine = websocket.app.state.engine
    await websocket.accept()
    try:
        while engine.camera.is_active:
            jpg = await asyncio.to_thread(engine.camera.read_jpeg_bytes, 640, 72)
            if jpg:
                await websocket.send_bytes(jpg)
            await asyncio.sleep(0.036)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


@router.get("/vision/camera/stream", tags=["vision"])
async def stream_camera_mjpeg(
    request: Request,
    token: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> StreamingResponse:
    """Stream live MJPEG frames (~30 FPS) in-memory while camera is explicitly enabled."""
    import os

    expected = os.environ.get("JARVIS_DESKTOP_TOKEN", "").strip()
    supplied = request.headers.get("X-Jarvis-Token") or token or ""
    if expected and supplied != expected:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Unauthorized.")
    if not engine.camera.is_active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Camera is turned off.")

    async def _frame_generator():
        while engine.camera.is_active:
            if await request.is_disconnected():
                break
            jpg = await asyncio.to_thread(engine.camera.read_jpeg_bytes)
            if jpg:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    + jpg + b"\r\n"
                )
            await asyncio.sleep(0.032)

    return StreamingResponse(
        _frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@router.get("/vision/camera/frame", tags=["vision"])
async def get_camera_preview_frame(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Capture a single resized JPEG preview frame when camera is explicitly enabled."""
    _require_desktop_token(request)
    if not engine.camera.is_active:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Camera is turned off.")
    from pathlib import Path as _Path
    import io
    from PIL import Image

    frame_path = await engine.camera.capture_frame()
    try:
        with Image.open(frame_path) as im:
            rgb = im.convert("RGB")
            rgb.thumbnail((720, 540), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=78)
            raw_bytes = buf.getvalue()
        fid = _put_transient_frame(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {
            "frame_id": fid,
            "preview_data_url": f"data:image/jpeg;base64,{b64}",
            "width": rgb.size[0],
            "height": rgb.size[1],
        }
    finally:
        try:
            _Path(frame_path).unlink(missing_ok=True)
        except OSError:
            pass


@router.post("/vision/screen/capture", tags=["vision"])
async def capture_screen_preview(
    body: VisionScreenCaptureBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Capture screen/window/region once for dashboard preview without permanently saving."""
    _require_desktop_token(request)
    from pathlib import Path as _Path
    from jarvis.vision.models import CaptureMode

    try:
        cm = CaptureMode(body.mode.lower())
    except ValueError:
        cm = CaptureMode.FULL_DISPLAY

    region_tuple = (
        (int(body.region[0]), int(body.region[1]), int(body.region[2]), int(body.region[3]))
        if body.region and len(body.region) == 4
        else None
    )
    cap_res = await engine.vision.screen.capture(
        mode=cm,
        window_id=body.window_id,
        region=region_tuple,
    )
    if not cap_res.success or not cap_res.image_path:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=cap_res.error or "Screen capture failed.",
        )
    p = _Path(cap_res.image_path)
    try:
        raw_bytes = p.read_bytes()
        fid = _put_transient_frame(raw_bytes)
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        return {
            "frame_id": fid,
            "preview_data_url": f"data:image/png;base64,{b64}",
            "width": cap_res.width,
            "height": cap_res.height,
            "app_name": cap_res.app_name,
            "window_title": cap_res.window_title,
            "capture_mode": cap_res.mode.value,
        }
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


@router.post("/vision/screen/analyze", tags=["vision"])
async def analyze_captured_screen(
    body: VisionScreenAnalyzeBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Analyze or run OCR on an in-memory captured screen frame."""
    _require_desktop_token(request)
    from pathlib import Path as _Path
    import tempfile
    from jarvis.vision.models import VisualSource

    if not body.frame_id or body.frame_id not in _TRANSIENT_VISION_FRAMES:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Captured screenshot frame expired or not found. Capture again first.",
        )
    raw_bytes = _TRANSIENT_VISION_FRAMES[body.frame_id]
    suffix = ".jpg" if raw_bytes[:3] == b"\xff\xd8\xff" else ".png"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix, dir=str(engine.vision.screen.scratch_dir))
    os.close(fd)
    p = _Path(tmp_path)
    try:
        p.write_bytes(raw_bytes)
        prompt = "Extract and transcribe all readable text from this image cleanly." if body.mode == "ocr" else body.prompt
        obs = await engine.vision.analyze_image(
            p,
            prompt=prompt,
            source=VisualSource.SCREEN,
            force_vlm=(body.mode != "ocr"),
        )
        engine.context_manager.record_visual_observation(
            body.conversation_id if hasattr(body, "conversation_id") else "desktop",
            source="screen",
            summary=obs.summary,
            ocr_text=obs.ocr_text,
            errors_detected=obs.errors_detected,
            app_name=obs.app_name,
            window_title=obs.window_title,
            route_used=obs.route_used,
        )
        return obs.model_dump()
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


@router.post("/vision/image/analyze", tags=["vision"])
async def analyze_uploaded_image(
    body: VisionImageAnalyzeBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Analyze or OCR an uploaded/pasted/dropped image locally without permanent storage."""
    _require_desktop_token(request)
    from pathlib import Path as _Path
    import tempfile
    from jarvis.vision.models import VisualSource

    b64_data = body.image_base64
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(b64_data)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid base64 image.") from exc

    ext = _Path(body.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
        ext = ".png"
    fd, tmp_path = tempfile.mkstemp(suffix=ext, dir=str(engine.vision.screen.scratch_dir))
    os.close(fd)
    p = _Path(tmp_path)
    try:
        p.write_bytes(raw_bytes)
        prompt = "Extract and transcribe all readable text from this image cleanly." if body.mode == "ocr" else body.prompt
        obs = await engine.vision.analyze_image(
            p,
            prompt=prompt,
            source=VisualSource.IMAGE_FILE,
            force_vlm=(body.mode != "ocr"),
        )
        return obs.model_dump()
    finally:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


@router.get("/vision/events", tags=["vision"])
async def stream_vision_events(engine: JarvisEngine = Depends(get_engine)) -> StreamingResponse:
    """SSE stream of real-time visual observations, sessions, and gesture events for Tauri UI."""
    q: asyncio.Queue = asyncio.Queue(maxsize=100)

    def _on_ev(ev) -> None:
        try:
            q.put_nowait(ev)
        except asyncio.QueueFull:
            pass

    engine.vision.add_listener(_on_ev)

    async def _gen():
        try:
            yield f"data: {json.dumps({'event_type': 'connected', 'source': 'vision'})}\n\n"
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                    yield f"data: {ev.model_dump_json()}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            engine.vision.remove_listener(_on_ev)

    return StreamingResponse(_gen(), media_type="text/event-stream")


class BrowserOpenUrlBody(BaseModel):
    url: str = Field(..., min_length=1, max_length=2000)
    new_tab: bool = True


@router.post("/browser/open", tags=["browser"])
async def open_url_in_managed_browser(
    body: BrowserOpenUrlBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Safely open a cited or requested http/https URL inside the managed Phase 10.1 browser."""
    _require_desktop_token(request)
    from jarvis.tools.browser import validate_safe_url

    safe_url = validate_safe_url(body.url)
    action = "new_tab" if body.new_tab else "navigate"
    res = await engine.tools.execute(
        "browser_action",
        {"action": action, "url": safe_url},
        personality_id=engine.active_personality.id,
    )
    if not res.success:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.output or res.error or "Failed to open URL in managed browser.",
        )
    return {"opened": True, "url": res.data.get("url", safe_url), "title": res.data.get("title", "")}


class DownloadRevealBody(BaseModel):
    path: str = Field(..., min_length=1, max_length=1000)


@router.post("/downloads/reveal", tags=["downloads"])
async def reveal_downloaded_file_in_finder(
    body: DownloadRevealBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Reveal a validated local downloaded file in macOS Finder."""
    _require_desktop_token(request)
    from pathlib import Path as _Path
    import subprocess
    from jarvis.tools.security import default_authorized_roots, validate_path

    dl_dirs = [_Path(d).expanduser().resolve() for d in (getattr(engine.desktop_settings.get().general, "download_directories", []) or [])]
    res_dir = str(getattr(engine.desktop_settings.get().browser, "research_reports_dir", "") or "").strip()
    extra_roots = [d for d in dl_dirs if d.is_dir()]
    if res_dir:
        rp = _Path(res_dir).expanduser().resolve()
        if rp.is_dir():
            extra_roots.append(rp)
    roots = default_authorized_roots() + extra_roots
    resolved = validate_path(body.path, authorized_roots=roots, must_exist=True)
    res = await asyncio.to_thread(
        subprocess.run,
        ["open", "-R", str(resolved)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.stderr.strip() or "Failed to reveal file in Finder.",
        )
    return {"revealed": True, "path": str(resolved)}


@router.get("/browser/tabs", tags=["browser"])
async def list_permitted_browser_tabs(
    request: Request,
    source: Optional[str] = None,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """On-demand discovery of permitted Personal Chrome or Managed browser tabs."""
    _require_desktop_token(request)
    b_cfg = engine.desktop_settings.get().browser
    explicit = None
    if source in ("personal_chrome", "managed_playwright"):
        explicit = source
    elif source == "managed":
        explicit = "managed_playwright"

    resolved_browser, tabs, msg = await engine.unified_tabs.resolve_source_tabs(
        explicit_browser=explicit,  # type: ignore[arg-type]
        allow_personal_chrome_tabs=bool(getattr(b_cfg, "allow_personal_chrome_tabs", False)),
        preferred_browser_source=getattr(b_cfg, "preferred_browser_source", "auto") or "auto",  # type: ignore[arg-type]
        blocked_domains=list(getattr(b_cfg, "blocked_domains", []) or []),
        active_only=False,
    )
    return {
        "browser_source": resolved_browser,
        "message": msg,
        "max_comparison_tabs": int(getattr(b_cfg, "max_comparison_tabs", 4) or 4),
        "tabs": [
            {
                "tab_index": t.tab_index,
                "title": t.title,
                "url": t.sanitized_url,
                "domain": t.domain,
                "active": t.active,
                "browser_type": t.browser_type,
                "sensitive_blocked": t.sensitive_blocked,
                "sensitive_reason": t.sensitive_reason,
                "likely_authenticated": t.likely_authenticated,
            }
            for t in tabs[:20]
        ],
    }


@router.post("/browser/context/clear", tags=["browser"])
async def clear_temporary_browser_context_route(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Clear temporary conversation-scoped browser, tab, and search contexts."""
    _require_desktop_token(request)
    engine.clear_temporary_browser_context()
    return {"cleared": True}


@router.post("/research/open", tags=["research"])
async def open_saved_research_report(
    body: DownloadRevealBody,
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Open an explicitly user-clicked local research report (.md, .txt, .pdf)."""
    _require_desktop_token(request)
    from pathlib import Path as _Path
    import subprocess
    from jarvis.tools.research import default_research_reports_dir
    from jarvis.tools.security import default_authorized_roots, validate_path

    res_dir = str(getattr(engine.desktop_settings.get().browser, "research_reports_dir", "") or "").strip()
    roots = default_authorized_roots() + [default_research_reports_dir()]
    if res_dir:
        roots.append(_Path(res_dir).expanduser().resolve())
    resolved = validate_path(body.path, authorized_roots=roots, must_exist=True)
    if resolved.suffix.lower() not in (".md", ".txt", ".pdf"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported report file type.")
    res = await asyncio.to_thread(
        subprocess.run,
        ["open", str(resolved)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=res.stderr.strip() or "Failed to open research report.",
        )
    return {"opened": True, "path": str(resolved)}


@router.get("/browser/diagnostics", tags=["browser"])
async def get_browser_diagnostics(
    request: Request,
    limit: int = 40,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Return strictly non-sensitive local browser activity diagnostics (zero URLs/queries/titles)."""
    _require_desktop_token(request)
    b_cfg = engine.desktop_settings.get().browser
    return {
        "enabled": bool(getattr(b_cfg, "diagnostics_enabled", True)),
        "retention_days": int(getattr(b_cfg, "diagnostics_retention_days", 14) or 14),
        "records": engine.browser_diagnostics.list_recent(limit=limit),
    }


@router.delete("/browser/diagnostics", tags=["browser"])
async def clear_browser_diagnostics(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Erase local browser diagnostic logs cleanly."""
    _require_desktop_token(request)
    removed = engine.browser_diagnostics.clear()
    return {"cleared": True, "removed": removed}


@router.post("/browser/search-cache/clear", tags=["browser"])
async def clear_web_search_and_reader_caches(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Clear ephemeral web search and extracted webpage caches."""
    _require_desktop_token(request)
    s_cnt = await engine.web_search.clear_cache()
    r_cnt = await engine.web_reader.clear_cache()
    return {"cleared": True, "search_entries": s_cnt, "page_entries": r_cnt}


@router.post("/downloads/cleanup", tags=["downloads"])
async def cleanup_temporary_downloads_route(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Clean only JARVIS-owned .jarvis_partial files safely."""
    _require_desktop_token(request)
    from pathlib import Path as _Path

    b_cfg = engine.desktop_settings.get().browser
    d_cfg = str(getattr(b_cfg, "default_download_dir", "") or "").strip()
    removed = engine.file_downloader.prune_partial_files(_Path(d_cfg) if d_cfg else None)
    return {"cleaned": True, "removed": removed}


@router.post("/browser/idle-cleanup", tags=["browser"])
async def cleanup_idle_managed_browser(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Release idle JARVIS-owned Playwright browser if inactive past threshold (or on request)."""
    _require_desktop_token(request)
    from jarvis.tools.browser import get_browser_manager

    await get_browser_manager().close()
    return {"closed": True}


@router.post("/system/ollama/start", tags=["system"])
async def start_local_ollama_if_needed(
    request: Request,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Authorized manual trigger to start local Ollama only if not already running (no duplicate spawns)."""
    _require_desktop_token(request)
    import subprocess
    from pathlib import Path as _Path

    health = await engine.ollama.check_health()
    if health.reachable:
        return {"running": True, "started": False, "detail": "Ollama is already running."}
    if _plat.system() != "Darwin":
        return {"running": False, "started": False, "detail": "Automatic Ollama app launch is macOS-specific; start ollama serve locally."}
    ollama_app = _Path("/Applications/Ollama.app")
    if ollama_app.is_dir():
        await asyncio.to_thread(
            subprocess.Popen,
            ["open", "-g", "-a", str(ollama_app)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return {"running": False, "started": True, "detail": "Starting Ollama.app in background..."}
    return {"running": False, "started": False, "detail": "Ollama.app was not found under /Applications."}
