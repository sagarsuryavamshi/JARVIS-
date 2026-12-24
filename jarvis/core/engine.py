"""Core Intelligence Engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from jarvis.agent import (
    AgentOrchestrator,
    AgentTask,
    AgentTaskState,
    AgentTaskStore,
    AutonomyMode,
    should_use_agent,
)
from jarvis.config import Settings
from jarvis.core.identity import AssistantIdentity, IdentityManager
from jarvis.core.ollama_client import (
    OllamaChatResult,
    OllamaClient,
    OllamaStatus,
    OllamaToolCall,
)
from jarvis.core.session import Session, SessionManager
from jarvis.interfaces.registry import CapabilityRegistry
from jarvis.memory import (
    LocalEmbedder,
    SQLiteMemoryStore,
    extract_candidate_memories,
    format_memories_for_prompt,
    summarize_older_turns,
)
from jarvis.personality import build_system_prompt
from jarvis.personality.registry import PersonalityProfile, PersonalityRegistry
from jarvis.tools import (
    BlockedActionError,
    ConfirmationRequiredError,
    EmergencyStopActiveError,
    ToolRegistry,
    create_default_tool_registry,
)
from jarvis.tools.memory_tools import register_memory_tools
from jarvis.tools.vision_tools import register_vision_tools
from jarvis.vision import CameraManager, GestureController, VisionEngine

logger = logging.getLogger("jarvis.engine")


@dataclass
class EngineReply:
    """Complete non-streaming reply from the intelligence engine."""

    session_id: str
    assistant_name: str
    content: str
    model: str
    message_count: int
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    tools_used: List[str] = field(default_factory=list)
    pending_approval_id: Optional[str] = None


@dataclass
class EngineStreamEvent:
    """Streaming event emitted by `JarvisEngine.chat_stream`."""

    session_id: str
    content: str
    done: bool = False
    assistant_name: Optional[str] = None
    model: Optional[str] = None
    message_count: Optional[int] = None
    total_duration_ms: Optional[float] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None


class JarvisEngine:
    """Coordinates dynamic identity, conversation context, local LLM inference, and future capabilities."""

    def __init__(
        self,
        settings: Settings,
        ollama_client: Optional[OllamaClient] = None,
        session_manager: Optional[SessionManager] = None,
        capability_registry: Optional[CapabilityRegistry] = None,
        identity_manager: Optional[IdentityManager] = None,
        personality_registry: Optional[PersonalityRegistry] = None,
        tool_registry: Optional[ToolRegistry] = None,
        memory_store: Optional[SQLiteMemoryStore] = None,
        agent_orchestrator: Optional[AgentOrchestrator] = None,
    ) -> None:
        self.settings = settings
        self.identity_manager = identity_manager or IdentityManager(
            config_path=settings.identity_config_path
        )
        self.personalities = personality_registry or PersonalityRegistry(
            config_path=settings.personalities_config_path
        )
        self.ollama = ollama_client or OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
            default_think=settings.think,
        )
        self.sessions = session_manager or SessionManager(
            max_history_tokens=settings.max_history_tokens,
            max_history_messages=settings.max_history_messages,
            session_ttl_seconds=settings.session_ttl_seconds,
            max_sessions=settings.max_sessions,
        )
        self.capabilities = capability_registry or CapabilityRegistry()
        self.memory = memory_store or SQLiteMemoryStore(
            db_path=settings.memory_db_path,
            embedder=LocalEmbedder(
                ollama_client=self.ollama,
                model=settings.memory_embedding_model,
            ),
            dedup_threshold=settings.memory_dedup_threshold,
            min_relevance=settings.memory_min_relevance,
            default_enabled=settings.memory_enabled,
        )
        self.capabilities.memory_store = self.memory
        self.tools = tool_registry or create_default_tool_registry()
        register_memory_tools(self.tools, self.memory)
        self.vision = VisionEngine(
            settings=settings,
            ollama=self.ollama,
            memory=self.memory,
        )
        self.camera = CameraManager(
            default_device_index=settings.camera_device_index,
            enabled=settings.camera_enabled,
        )
        self.gesture = GestureController(
            enabled=settings.gesture_enabled,
            cursor_enabled=settings.gesture_cursor_enabled,
            confidence_threshold=settings.gesture_confidence_threshold,
            stabilization_frames=settings.gesture_stabilization_frames,
            cooldown_seconds=settings.gesture_cooldown_seconds,
        )
        self.capabilities.vision = self.vision
        register_vision_tools(self.tools, vision=self.vision, camera=self.camera)
        self.tools.emergency_stop.register_stop_callback(self._on_visual_emergency_stop)
        self.agent = agent_orchestrator or AgentOrchestrator(
            ollama=self.ollama,
            tools=self.tools,
            memory=self.memory,
            store=AgentTaskStore(db_path=settings.agent_db_path),
            default_autonomy=AutonomyMode(settings.autonomy_mode),
            max_steps=settings.agent_max_steps,
            max_tool_calls=settings.agent_max_tool_calls,
            max_replans=settings.agent_max_replans,
            step_timeout_seconds=settings.agent_step_timeout_seconds,
            max_step_retries=settings.agent_max_step_retries,
        )
        self.capabilities.task_executor = self.agent
        self.identity_manager.subscribe(self._on_identity_changed)
        self.personalities.subscribe(self._on_personality_changed)

    def _on_personality_changed(self, profile: PersonalityProfile) -> None:
        """Propagate active personality changes to voice/speech subsystems."""
        if self.capabilities.voice_input is not None:
            configure_wake = getattr(self.capabilities.voice_input, "configure_wake_word", None)
            if callable(configure_wake):
                configure_wake(profile.wake_phrase, profile.language)

        if self.capabilities.speech_output is not None:
            configure_voice = getattr(self.capabilities.speech_output, "configure_voice", None)
            if callable(configure_voice):
                configure_voice(
                    profile.voice,
                    profile.language,
                    profile.speaking_speed,
                )
            if hasattr(self.capabilities.speech_output, "macos_fallback_voice"):
                self.capabilities.speech_output.macos_fallback_voice = profile.macos_fallback_voice

    def _on_identity_changed(self, identity: AssistantIdentity) -> None:
        """Propagate runtime identity changes to registered voice/speech subsystems."""
        if self.capabilities.voice_input is not None:
            configure_wake = getattr(self.capabilities.voice_input, "configure_wake_word", None)
            if callable(configure_wake):
                configure_wake(identity.wake_word, identity.language)

        if self.capabilities.speech_output is not None:
            configure_voice = getattr(self.capabilities.speech_output, "configure_voice", None)
            if callable(configure_voice):
                configure_voice(
                    identity.voice,
                    identity.language,
                    identity.speaking_speed,
                )

    @property
    def identity(self) -> AssistantIdentity:
        """Return the current assistant identity (auto-reloading if changed on disk)."""
        return self.identity_manager.get_identity()

    @property
    def active_personality(self) -> PersonalityProfile:
        """Return the currently active personality profile."""
        return self.personalities.get_active()

    async def switch_personality(self, personality_id: str) -> PersonalityProfile:
        """Switch active personality and sync IdentityManager while preserving sessions."""
        profile = await self.personalities.activate(personality_id)
        await self.identity_manager.update_identity(
            {
                "assistant_name": profile.assistant_name,
                "creator": profile.creator,
                "address_user_as": profile.address_user_as,
                "personality": profile.personality,
                "voice": profile.voice,
                "language": profile.language,
                "speaking_speed": profile.speaking_speed,
                "wake_word": profile.wake_phrase,
                "greeting": profile.greeting,
                "ui_accent": profile.ui_accent,
            }
        )
        return profile

    async def update_identity(self, updates: Dict[str, Any]) -> AssistantIdentity:
        """Update and persist assistant identity without touching sessions or capabilities."""
        return await self.identity_manager.update_identity(updates)

    async def reload_identity(self) -> AssistantIdentity:
        """Reload assistant identity from the JSON configuration file."""
        return await self.identity_manager.reload()

    async def startup_check(self) -> OllamaStatus:
        """Check local Ollama connectivity and model availability at startup."""
        status = await self.ollama.check_health()
        current_identity = self.identity
        if not status.reachable:
            logger.error("Ollama startup check failed: %s", status.error)
        elif not status.model_available:
            logger.warning(
                "Ollama is reachable, but model '%s' is missing. Available models: %s",
                status.configured_model,
                status.available_models,
            )
        else:
            logger.info(
                "%s ready at %s with model '%s' (num_ctx=%d, max_history_tokens=%d).",
                current_identity.assistant_name,
                status.base_url,
                status.configured_model,
                self.settings.ollama_num_ctx,
                self.settings.max_history_tokens,
            )
        return status

    def _on_visual_emergency_stop(self) -> None:
        """Immediately halt screen observation, camera capture, and gesture control on emergency stop."""
        self.vision.screen.stop_session()
        self.camera.stop()
        self.gesture.set_enabled(False, cursor_enabled=False)

    async def shutdown(self) -> None:
        """Gracefully release engine resources."""
        self.vision.screen.stop_session()
        self.camera.stop()
        self.gesture.set_enabled(False, cursor_enabled=False)
        await self.ollama.close()

    def _build_system_prompt(
        self,
        session: Session,
        identity: AssistantIdentity,
        memory_context: str = "",
    ) -> str:
        extra_parts = []
        if session.metadata.get("system_context"):
            extra_parts.append(str(session.metadata["system_context"]))

        if memory_context:
            extra_parts.append(memory_context)

        registered = self.capabilities.describe_active()
        if registered:
            extra_parts.append(f"Active subsystems: {', '.join(registered)}")

        extra_context = "\n".join(extra_parts) if extra_parts else None
        return build_system_prompt(identity=identity, extra_context=extra_context)

    async def _post_turn_memory_hooks(
        self,
        *,
        user_text: str,
        session: Session,
        trusted_speaker: bool,
        speaker_id: str,
    ) -> None:
        """Selectively extract memories and summarize long sessions from trusted inputs."""
        if not self.memory.is_enabled or not trusted_speaker:
            return
        if self.settings.memory_auto_extract:
            candidates = extract_candidate_memories(user_text, trusted=trusted_speaker)
            for content, cat, src_type, imp, supersede in candidates:
                await self.memory.remember(
                    content,
                    category=cat,
                    source_type=src_type,
                    source_ref=session.session_id,
                    personality_id=self.active_personality.id,
                    speaker_id=speaker_id,
                    trusted=trusted_speaker,
                    importance=imp,
                    supersede_similar=supersede,
                )
        if session.message_count >= self.settings.memory_summarize_after_messages and session.message_count % 8 == 0:
            summary = summarize_older_turns(session.messages[:-4])
            if summary:
                await self.memory.save_conversation_summary(
                    session_id=session.session_id,
                    personality_id=self.active_personality.id,
                    summary=summary,
                    message_range=f"1-{max(1, session.message_count - 4)}",
                )

    async def _record_verified_tool_outcome(
        self,
        *,
        session_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        success: bool,
        output: str,
    ) -> None:
        if not self.memory.is_enabled:
            return
        status = "completed" if success else "failed"
        await self.memory.record_task(
            session_id=session_id,
            personality_id=self.active_personality.id,
            description=f"{tool_name}({arguments})",
            tool_name=tool_name,
            status=status,
            verified_result=output,
        )
        if success and tool_name in ("open_vscode", "git_status", "run_dev_command"):
            proj_path = arguments.get("project_path") or arguments.get("repo_path") or arguments.get("cwd")
            if proj_path:
                from pathlib import Path

                p = Path(str(proj_path)).expanduser()
                await self.memory.upsert_project(
                    name=p.name or str(p),
                    root_path=str(p),
                    progress_summary=output[:200],
                )

    async def _maybe_handle_pending_approval(
        self,
        cleaned_message: str,
        session_id: str,
    ) -> Optional[str]:
        """Allow voice/text 'approve' or 'cancel' to resolve pending agent tasks or tool approvals."""
        low = cleaned_message.lower().strip(" .,!?")
        is_approve = low in ("approve", "yes", "confirm", "proceed", "go ahead", "yes approve", "do it")
        is_deny = low in ("deny", "cancel", "no", "reject", "abort", "don't")

        if is_approve or is_deny:
            active_agent = await self.agent.get_active_task(session_id=session_id)
            if active_agent is not None and active_agent.state == AgentTaskState.WAITING_FOR_APPROVAL:
                if is_approve:
                    updated = await self.agent.approve_task(active_agent.task_id)
                    return self._format_agent_reply(updated, self.identity.address_user_as)
                cancelled = await self.agent.cancel_task(active_agent.task_id)
                return f"Cancelled task {cancelled.task_id}."

        pending = self.tools.approvals.get_pending(session_id=session_id)
        if not pending:
            return None
        latest = pending[-1]
        if is_approve:
            self.tools.approvals.approve(latest.approval_id)
            res = await self.tools.execute(
                latest.tool_name,
                latest.arguments,
                session_id=session_id,
                personality_id=self.active_personality.id,
                approval_id=latest.approval_id,
            )
            return res.output
        if is_deny:
            self.tools.approvals.deny(latest.approval_id)
            return f"Cancelled pending action: {latest.summary}."
        return None

    @staticmethod
    def _format_agent_reply(task: AgentTask, address_user_as: str) -> str:
        if task.state == AgentTaskState.WAITING_FOR_APPROVAL:
            if task.pending_approval_id:
                return (
                    f"Confirmation required for task {task.task_id} (approval {task.pending_approval_id}), "
                    f"{address_user_as}. Say 'approve' to proceed or 'cancel' to abort."
                )
            steps_txt = "; ".join(s.title for s in (task.plan.steps if task.plan else []))
            return (
                f"Plan ready for '{task.objective}': {steps_txt}. "
                f"Say 'approve' to begin, {address_user_as}."
            )
        return task.final_summary or f"Task {task.task_id} finished with state {task.state.value}."

    async def chat(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        option_overrides: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        use_tools: bool = True,
        approval_id: Optional[str] = None,
        trusted_speaker: bool = True,
        speaker_id: str = "owner",
        force_agent: bool = False,
    ) -> EngineReply:
        """Process a user message with memory retrieval, optional agent planning, and tool calling."""
        cleaned = user_message.strip()
        if not cleaned:
            raise ValueError("User message cannot be empty.")

        current_identity = self.identity
        session = await self.sessions.get_or_create_session(session_id)
        await self.sessions.append_message(
            session.session_id,
            "user",
            cleaned,
            trusted=trusted_speaker,
            speaker_id=speaker_id,
        )

        if use_tools:
            approval_reply = await self._maybe_handle_pending_approval(cleaned, session.session_id)
            if approval_reply is not None:
                await self.sessions.append_message(session.session_id, "assistant", approval_reply)
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=approval_reply,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )

            if force_agent or should_use_agent(cleaned):
                task = await self.agent.create_and_run_task(
                    cleaned,
                    session_id=session.session_id,
                    personality_id=self.active_personality.id,
                )
                reply_text = self._format_agent_reply(task, current_identity.address_user_as)
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                return EngineReply(
                    session_id=session.session_id,
                    assistant_name=current_identity.assistant_name,
                    content=reply_text,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                    pending_approval_id=task.pending_approval_id,
                )

        retrieved = (
            await self.memory.search(cleaned, limit=self.settings.memory_max_retrieved)
            if self.memory.is_enabled
            else []
        )
        memory_context = format_memories_for_prompt(retrieved)
        system_prompt = self._build_system_prompt(session, current_identity, memory_context=memory_context)
        working_messages: List[Dict[str, Any]] = await self.sessions.build_context_messages(
            session.session_id,
            system_prompt=system_prompt,
        )
        options = self.settings.ollama_options(option_overrides)
        ollama_tools = self.tools.get_ollama_tools() if (use_tools and self.tools.list_tools()) else None

        tools_used: List[str] = []
        pending_approval_id: Optional[str] = None
        last_result: Optional[OllamaChatResult] = None

        for _ in range(4):
            result = await self.ollama.chat(
                messages=working_messages,
                options=options,
                think=think,
                tools=ollama_tools,
            )
            last_result = result
            if not result.tool_calls:
                break

            working_messages.append(
                {
                    "role": "assistant",
                    "content": result.content or "",
                    "tool_calls": [
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in result.tool_calls
                    ],
                }
            )
            for tc in result.tool_calls:
                tools_used.append(tc.name)
                try:
                    t_res = await self.tools.execute(
                        tc.name,
                        tc.arguments,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                        approval_id=approval_id,
                    )
                    tool_output = t_res.output
                    await self._record_verified_tool_outcome(
                        session_id=session.session_id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        success=t_res.success,
                        output=t_res.output,
                    )
                except ConfirmationRequiredError as exc:
                    pending_approval_id = exc.approval.approval_id
                    reply_text = (
                        f"Confirmation required to {exc.approval.summary}, "
                        f"{current_identity.address_user_as}. Say 'approve' or confirm ID {pending_approval_id} to proceed."
                    )
                    await self.sessions.append_message(session.session_id, "assistant", reply_text)
                    return EngineReply(
                        session_id=session.session_id,
                        assistant_name=current_identity.assistant_name,
                        content=reply_text,
                        model=result.model,
                        message_count=session.message_count,
                        tools_used=tools_used,
                        pending_approval_id=pending_approval_id,
                    )
                except (BlockedActionError, EmergencyStopActiveError) as exc:
                    tool_output = f"Blocked: {exc}"

                working_messages.append(
                    {
                        "role": "tool",
                        "content": tool_output,
                    }
                )

        assert last_result is not None
        reply_text = last_result.content.strip()
        if reply_text:
            await self.sessions.append_message(session.session_id, "assistant", reply_text)

        await self._post_turn_memory_hooks(
            user_text=cleaned,
            session=session,
            trusted_speaker=trusted_speaker,
            speaker_id=speaker_id,
        )

        return EngineReply(
            session_id=session.session_id,
            assistant_name=current_identity.assistant_name,
            content=reply_text,
            model=last_result.model,
            message_count=session.message_count,
            total_duration_ms=last_result.total_duration_ms,
            prompt_eval_count=last_result.prompt_eval_count,
            eval_count=last_result.eval_count,
            tools_used=tools_used,
            pending_approval_id=pending_approval_id,
        )

    async def chat_stream(
        self,
        user_message: str,
        session_id: Optional[str] = None,
        option_overrides: Optional[Dict[str, Any]] = None,
        think: Optional[bool] = None,
        use_tools: bool = True,
        on_tool_status: Optional[Callable[[str], None]] = None,
        trusted_speaker: bool = True,
        speaker_id: str = "owner",
        force_agent: bool = False,
    ) -> AsyncIterator[EngineStreamEvent]:
        """Process a user message with memory retrieval, optional agent planning, and streaming."""
        cleaned = user_message.strip()
        if not cleaned:
            raise ValueError("User message cannot be empty.")

        current_identity = self.identity
        session = await self.sessions.get_or_create_session(session_id)
        await self.sessions.append_message(
            session.session_id,
            "user",
            cleaned,
            trusted=trusted_speaker,
            speaker_id=speaker_id,
        )

        if use_tools:
            approval_reply = await self._maybe_handle_pending_approval(cleaned, session.session_id)
            if approval_reply is not None:
                await self.sessions.append_message(session.session_id, "assistant", approval_reply)
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=approval_reply,
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )
                return

            if force_agent or should_use_agent(cleaned):
                def _on_agent_ev(ev) -> None:
                    if on_tool_status is not None:
                        on_tool_status(ev.message)

                self.agent.subscribe(_on_agent_ev)
                try:
                    task = await self.agent.create_and_run_task(
                        cleaned,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                    )
                finally:
                    self.agent.unsubscribe(_on_agent_ev)

                reply_text = self._format_agent_reply(task, current_identity.address_user_as)
                await self.sessions.append_message(session.session_id, "assistant", reply_text)
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content=reply_text,
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=self.settings.ollama_model,
                    message_count=session.message_count,
                )
                return

        retrieved = (
            await self.memory.search(cleaned, limit=self.settings.memory_max_retrieved)
            if self.memory.is_enabled
            else []
        )
        memory_context = format_memories_for_prompt(retrieved)
        system_prompt = self._build_system_prompt(session, current_identity, memory_context=memory_context)
        working_messages: List[Dict[str, Any]] = await self.sessions.build_context_messages(
            session.session_id,
            system_prompt=system_prompt,
        )
        options = self.settings.ollama_options(option_overrides)
        ollama_tools = self.tools.get_ollama_tools() if (use_tools and self.tools.list_tools()) else None

        for _ in range(4):
            accumulated: list[str] = []
            collected_calls: List[OllamaToolCall] = []
            final_chunk = None

            async for chunk in self.ollama.chat_stream(
                messages=working_messages,
                options=options,
                think=think,
                tools=ollama_tools,
            ):
                if chunk.tool_calls:
                    collected_calls.extend(chunk.tool_calls)
                if chunk.content and not collected_calls:
                    accumulated.append(chunk.content)
                    yield EngineStreamEvent(
                        session_id=session.session_id,
                        content=chunk.content,
                        done=False,
                        assistant_name=current_identity.assistant_name,
                        model=chunk.model,
                    )
                if chunk.done:
                    final_chunk = chunk

            if not collected_calls:
                full_reply = "".join(accumulated).strip()
                if full_reply:
                    await self.sessions.append_message(session.session_id, "assistant", full_reply)
                await self._post_turn_memory_hooks(
                    user_text=cleaned,
                    session=session,
                    trusted_speaker=trusted_speaker,
                    speaker_id=speaker_id,
                )
                yield EngineStreamEvent(
                    session_id=session.session_id,
                    content="",
                    done=True,
                    assistant_name=current_identity.assistant_name,
                    model=final_chunk.model if final_chunk else self.settings.ollama_model,
                    message_count=session.message_count,
                    total_duration_ms=final_chunk.total_duration_ms if final_chunk else None,
                    prompt_eval_count=final_chunk.prompt_eval_count if final_chunk else None,
                    eval_count=final_chunk.eval_count if final_chunk else None,
                )
                return

            # Execute requested tool calls and loop so the LLM synthesizes verified results
            working_messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": tc.name, "arguments": tc.arguments}}
                        for tc in collected_calls
                    ],
                }
            )
            for tc in collected_calls:
                if on_tool_status is not None:
                    on_tool_status(f"Running {tc.name}...")
                try:
                    t_res = await self.tools.execute(
                        tc.name,
                        tc.arguments,
                        session_id=session.session_id,
                        personality_id=self.active_personality.id,
                    )
                    tool_output = t_res.output
                    await self._record_verified_tool_outcome(
                        session_id=session.session_id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        success=t_res.success,
                        output=t_res.output,
                    )
                except ConfirmationRequiredError as exc:
                    msg = (
                        f"Confirmation required to {exc.approval.summary}, "
                        f"{current_identity.address_user_as}. Say 'approve' or confirm ID {exc.approval.approval_id} to proceed."
                    )
                    await self.sessions.append_message(session.session_id, "assistant", msg)
                    yield EngineStreamEvent(
                        session_id=session.session_id,
                        content=msg,
                        done=True,
                        assistant_name=current_identity.assistant_name,
                        model=self.settings.ollama_model,
                        message_count=session.message_count,
                    )
                    return
                except (BlockedActionError, EmergencyStopActiveError) as exc:
                    tool_output = f"Blocked: {exc}"

                working_messages.append({"role": "tool", "content": tool_output})
