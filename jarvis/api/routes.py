"""FastAPI route handlers for J.A.R.V.I.S."""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from pydantic import ValidationError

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
from jarvis.tools.security import (
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    SecurityError,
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
    """List pending confirmation requests."""
    return [
        {
            "approval_id": a.approval_id,
            "tool_name": a.tool_name,
            "summary": a.summary,
            "session_id": a.session_id,
            "expires_at": a.expires_at,
            "approved": a.approved,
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


@router.get("/memory/stats", tags=["memory"])
async def memory_stats(engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Return persistent memory database statistics."""
    return await engine.memory.get_stats()


@router.get("/memory", tags=["memory"])
async def list_memories(
    category: Optional[str] = None,
    limit: int = 50,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """List active permanent memories."""
    from jarvis.memory.models import MemoryCategory

    cat = MemoryCategory(category) if category else None
    items = await engine.memory.list_memories(category=cat, limit=limit)
    return [
        {
            "id": m.id,
            "category": m.category.value,
            "content": m.content,
            "source_type": m.source_type,
            "personality_id": m.personality_id,
            "confidence": m.confidence,
            "importance": m.importance,
            "is_confirmed": m.is_confirmed,
            "updated_at": m.updated_at,
        }
        for m in items
    ]


@router.get("/memory/search", tags=["memory"])
async def search_memories(
    q: str,
    limit: int = 8,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """Semantic search across permanent memories."""
    items = await engine.memory.search(q, limit=limit, min_relevance=0.2)
    return [
        {
            "id": m.id,
            "category": m.category.value,
            "content": m.content,
            "score": round(m.score, 4),
            "updated_at": m.updated_at,
        }
        for m in items
    ]


@router.post("/memory", tags=["memory"])
async def create_memory(
    content: str,
    category: str = "personal",
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Store a new permanent memory."""
    from jarvis.memory.models import MemoryCategory

    entry, status_msg = await engine.memory.remember(
        content,
        category=MemoryCategory(category),
        personality_id=engine.active_personality.id,
    )
    if entry is None:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=status_msg)
    return {"id": entry.id, "status": status_msg, "content": entry.content}


@router.patch("/memory/{memory_id}", tags=["memory"])
async def update_memory(
    memory_id: str,
    content: str,
    engine: JarvisEngine = Depends(get_engine),
) -> dict:
    """Edit an existing permanent memory."""
    try:
        updated = await engine.memory.update_memory(memory_id, content)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found.")
    return {"id": updated.id, "content": updated.content}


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
async def system_hardware() -> dict:
    """Return detected hardware capabilities and recommended local model settings."""
    from dataclasses import asdict
    from jarvis.platform import detect_hardware_profile, get_platform_adapter

    hw = asdict(detect_hardware_profile())
    hw["native_automation_supported"] = get_platform_adapter().supports_native_automation()
    return hw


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
    limit: int = 20,
    engine: JarvisEngine = Depends(get_engine),
) -> List[dict]:
    """List persistent multi-step agent tasks."""
    tasks = await engine.agent.list_tasks(session_id=session_id, limit=limit)
    return [t.model_dump() for t in tasks]


@router.get("/agent/tasks/{task_id}", tags=["agent"])
async def get_agent_task(task_id: str, engine: JarvisEngine = Depends(get_engine)) -> dict:
    """Inspect an agent task, its plan, step statuses, and execution history."""
    task = await engine.agent.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found.")
    return task.model_dump()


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
        return (await engine.agent.cancel_task(task_id)).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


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
    """Inspect local STT, TTS, VAD, and macOS audio device readiness."""
    from pathlib import Path

    s = engine.settings
    stt = WhisperSTT(
        model_name=s.whisper_model,
        models_dir=s.whisper_models_dir,
        n_threads=s.whisper_threads,
    )
    audio = check_audio_devices(mic_device=s.mic_device, output_device=s.output_device)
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
    )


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
    """Inspect vision permissions, active screen/camera/gesture sessions, and model config."""
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    return {
        "vision_model": engine.settings.vision_model,
        "permissions": adapter.check_vision_permissions(),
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
