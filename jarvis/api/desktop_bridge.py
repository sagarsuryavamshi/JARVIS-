"""Async Desktop Bridge connecting Tauri/React frontend to the existing Python engine and VoicePipeline."""

from __future__ import annotations

import asyncio
import collections
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional, Set

from fastapi import WebSocket
from pydantic import BaseModel, Field

from jarvis.agent.orchestrator import AgentEvent
from jarvis.core.engine import JarvisEngine
from jarvis.voice.analyzer import AudioAnalysisFrame
from jarvis.voice.audio import InterruptibleAudioPlayer, trim_silence
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.states import VoiceState
from jarvis.voice.text_stream import strip_markdown_for_tts
from jarvis.voice.tts import VoiceSynthesizer

logger = logging.getLogger("jarvis.api.desktop_bridge")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class DesktopEnvelope(BaseModel):
    """Structured message envelope exchanged over `/ws/desktop`."""

    event_type: str
    request_id: Optional[str] = None
    timestamp: str = Field(default_factory=_utc_iso)
    payload: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class DesktopBridge:
    """Single-instance coordinator for desktop WebSocket clients and managed VoicePipeline."""

    def __init__(self, engine: JarvisEngine) -> None:
        self.engine = engine
        self._clients: Set[WebSocket] = set()
        self._voice_pipeline: Optional[VoicePipeline] = None
        self._warm_voice_pipeline: Optional[VoicePipeline] = None
        self._voice_task: Optional[asyncio.Task] = None
        self._prewarm_task: Optional[asyncio.Task] = None
        self._voice_lock = asyncio.Lock()
        self._active_chat_tasks: Dict[str, asyncio.Task] = {}
        self._assistant_state: str = "ready"
        self._voice_state: VoiceState = VoiceState.IDLE
        self._mic_enabled: bool = False
        self._mic_muted: bool = False
        self._wake_word_active: bool = False
        self._last_tool: Optional[str] = None
        self._task_running: bool = False
        self._task_progress: Optional[float] = None
        self._active_task_id: Optional[str] = None
        self._chat_busy: bool = False
        self._active_request_id: Optional[str] = None
        self._active_session_id: str = "desktop"
        self._active_conversation_temporary: bool = False
        self._speaking_message_id: Optional[str] = None
        self._read_aloud_task: Optional[asyncio.Task] = None
        self._read_aloud_player: Optional[InterruptibleAudioPlayer] = None
        self._read_aloud_tts: Optional[VoiceSynthesizer] = None
        self._temporary_sessions: Set[str] = set()
        self._pending_approval: Optional[Dict[str, Any]] = None
        self._error_message: Optional[str] = None
        self._completion_active: bool = False
        self._completion_timer: Optional[asyncio.Task] = None
        self._cancelled_request_ids: Deque[str] = collections.deque(maxlen=128)
        self._cancelled_task_ids: Deque[str] = collections.deque(maxlen=128)
        self._task_snapshots_by_conv: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._seen_agent_seqs: Dict[str, int] = {}
        self._resolving_approvals: Set[str] = set()
        self._active_activity: str = "ready"
        self._last_audio_emit_at: float = 0.0
        self._last_audio_nonzero: bool = False
        self._audio_seq: int = 0
        self._playback_gen: int = 0
        self._ollama_reachable: bool = False
        self._ollama_model: str = engine.settings.ollama_model
        self._personality_seq: int = 0
        self._switch_lock = asyncio.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self.engine.agent.subscribe(self._on_agent_event)
        self.engine.personalities.subscribe(self._on_personality_updated)
        self.engine.timers.subscribe(self._on_timer_alarm_alert)

    async def _on_timer_alarm_alert(self, entry: Any) -> None:
        """Broadcast and announce completed countdown timers or alarms to the desktop UI."""
        profile = self.engine.active_personality
        cid = self._active_session_id or "desktop"
        is_temp = cid in self._temporary_sessions or self._active_conversation_temporary
        kind_word = "Alarm" if getattr(entry, "kind", "timer") == "alarm" else "Timer"
        label = getattr(entry, "label", kind_word)
        msg_text = f"{kind_word} finished: {label}."
        msg_id = f"timer-{uuid.uuid4().hex[:10]}"

        await self.broadcast(
            DesktopEnvelope(
                event_type="transcript",
                payload={
                    "conversation_id": cid,
                    "message_id": msg_id,
                    "role": "assistant",
                    "speaker": profile.assistant_name,
                    "personality_id": profile.id,
                    "text": msg_text,
                    "temporary": is_temp,
                },
            )
        )
        await self.broadcast(
            DesktopEnvelope(
                event_type="timer_completed",
                payload={
                    "kind": kind_word,
                    "label": label,
                    "message": msg_text,
                },
            )
        )
        if not is_temp:
            try:
                await self.engine.conversations.append_message(
                    conversation_id=cid,
                    message_id=msg_id,
                    role="assistant",
                    speaker=profile.assistant_name,
                    personality_id=profile.id,
                    content=msg_text,
                    tools_used=["manage_timer_alarm"],
                )
                summary = await self.engine.conversations.get_conversation(cid)
                if summary is not None:
                    await self.broadcast(
                        DesktopEnvelope(
                            event_type="conversation_updated",
                            payload=summary["conversation"],
                        )
                    )
            except Exception as exc:
                logger.debug("Timer alert conversation persistence skipped: %s", exc)

        if self._voice_state != VoiceState.SPEAKING and not self._mic_muted:
            try:
                await self.speak_message_aloud(msg_text, message_id=msg_id)
            except Exception as exc:
                logger.debug("Timer voice announcement skipped: %s", exc)

    def _on_personality_updated(self, profile: Any) -> None:
        self._personality_seq += 1
        self._playback_gen += 1
        if self._voice_pipeline is not None and getattr(self._voice_pipeline.player, "is_playing", False):
            self._voice_pipeline.player.stop()
        if self._read_aloud_player is not None and self._read_aloud_player.is_playing:
            self._read_aloud_player.stop()
            self._speaking_message_id = None
        if self._read_aloud_tts is not None:
            cfg = self.engine.desktop_settings.get()
            pid = profile.id.lower()
            v_id = cfg.voice.friday_voice if pid == "friday" else cfg.voice.jarvis_voice
            v_spd = cfg.voice.friday_speed if pid == "friday" else cfg.voice.jarvis_speed
            v_vol = cfg.voice.friday_volume if pid == "friday" else cfg.voice.jarvis_volume
            from jarvis.voice.tts import resolve_kokoro_lang, resolve_macos_fallback_voice

            self._read_aloud_tts.voice_override = None
            self._read_aloud_tts.configure_voice(
                v_id,
                resolve_kokoro_lang(profile.language, v_id),
                v_spd,
            )
            self._read_aloud_tts.macos_fallback_voice = resolve_macos_fallback_voice(
                v_id, profile.macos_fallback_voice
            )
            self._read_aloud_tts.set_output_volume(v_vol)
        if self._voice_pipeline is not None:
            try:
                self._voice_pipeline._sync_personality_to_voice(profile)
            except Exception:
                pass
        self._reset_audio_telemetry()
        # Keep any active task tagged with latest personality without restarting/duplicating work
        if self._active_task_id and self._active_task_id in self.engine.agent._active_tasks:
            try:
                self.engine.agent._active_tasks[self._active_task_id].personality_id = profile.id
            except Exception:
                pass
        if self._voice_state == VoiceState.SWITCHING:
            self._voice_state = VoiceState.STANDBY if self.voice_active else VoiceState.IDLE
        self._schedule_state_broadcast()

    def _compute_visual_state(self) -> str:
        if self._pending_approval is not None:
            return "approval"
        if self._mic_muted or self._voice_state == VoiceState.MUTED:
            return "muted"
        if self._voice_state == VoiceState.SPEAKING:
            return "speaking"
        if self._voice_state in (VoiceState.LISTENING, VoiceState.ACTIVATED):
            return "listening"
        if self._task_running or self._last_tool:
            act = (self._active_activity or "").lower()
            if act in (
                "planning",
                "researching",
                "analyzing",
                "generating",
                "recovering",
                "verifying",
                "cancelling",
            ):
                return act
            return "executing"
        if self._chat_busy or self._voice_state == VoiceState.THINKING:
            return "thinking"
        if self._error_message:
            return "error"
        if self._completion_active:
            return "complete"
        return "ready"

    def _cancel_completion_pulse(self) -> None:
        self._completion_active = False
        if self._completion_timer is not None and not self._completion_timer.done():
            self._completion_timer.cancel()
        self._completion_timer = None

    def _schedule_completion_pulse(self, request_id: Optional[str] = None) -> None:
        self._cancel_completion_pulse()
        self._completion_active = True
        self._assistant_state = self._compute_visual_state()
        self._schedule_state_broadcast(request_id)

        def _start_timer() -> None:
            async def _expire() -> None:
                try:
                    await asyncio.sleep(1.05)
                    self._completion_active = False
                    self._assistant_state = self._compute_visual_state()
                    self._schedule_state_broadcast(request_id)
                except asyncio.CancelledError:
                    pass

            self._completion_timer = asyncio.create_task(_expire(), name="desktop-complete-pulse")

        if self._loop is not None:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is self._loop:
                _start_timer()
            else:
                self._loop.call_soon_threadsafe(_start_timer)

    def _lookup_pending_approval(
        self,
        approval_id: Optional[str] = None,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        fallback_summary: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        pending_list = self.engine.tools.approvals.get_pending(session_id=session_id)
        if not pending_list and session_id is not None:
            pending_list = self.engine.tools.approvals.get_pending(session_id=None)
        matched = None
        if approval_id:
            for item in pending_list:
                if item.approval_id == approval_id:
                    matched = item
                    break
        if matched is None and pending_list:
            matched = pending_list[-1]
        if matched is not None:
            from jarvis.tools.security import redact_sensitive_args

            return {
                "approval_id": matched.approval_id,
                "task_id": task_id,
                "tool_name": matched.tool_name,
                "summary": matched.summary,
                "session_id": matched.session_id,
                "arguments": redact_sensitive_args(matched.arguments),
                "risk_level": "CONFIRMATION_REQUIRED",
            }
        if task_id or approval_id:
            return {
                "approval_id": approval_id,
                "task_id": task_id,
                "tool_name": "agent_task",
                "summary": fallback_summary or "Permission required to continue task.",
                "session_id": session_id or self._active_session_id,
            }
        return None

    @property
    def voice_active(self) -> bool:
        return self._voice_task is not None and not self._voice_task.done()

    def snapshot_state(self) -> Dict[str, Any]:
        p = self.engine.active_personality
        self._assistant_state = self._compute_visual_state()
        return {
            "assistant_state": self._assistant_state,
            "personality": {
                "id": p.id,
                "assistant_name": p.assistant_name,
                "address_user_as": p.address_user_as,
                "wake_phrase": p.wake_phrase,
                "ui_accent": p.ui_accent,
                "voice": p.voice,
            },
            "personalities": [
                {
                    "id": item.id,
                    "assistant_name": item.assistant_name,
                    "ui_accent": item.ui_accent,
                    "wake_phrase": item.wake_phrase,
                }
                for item in self.engine.personalities.list_personalities(include_disabled=False)
            ],
            "mic": {
                "enabled": self._mic_enabled,
                "active": self.voice_active,
                "muted": self._mic_muted,
                "wake_word_active": self._wake_word_active,
            },
            "ollama": {
                "reachable": self._ollama_reachable,
                "model": self._ollama_model,
            },
            "active_tool": self._last_tool,
            "active_activity": self._active_activity,
            "task_running": self._task_running,
            "task_progress": self._task_progress,
            "active_task_id": self._active_task_id,
            "active_conversation_id": self._active_session_id,
            "active_conversation_temporary": self._active_conversation_temporary,
            "conversation_tasks": list(self._task_snapshots_by_conv.get(self._active_session_id, {}).values()),
            "all_conversation_tasks": {
                cid: list(tmap.values())
                for cid, tmap in self._task_snapshots_by_conv.items()
            },
            "speaking_message_id": self._speaking_message_id,
            "pending_approval": self._pending_approval,
            "error": self._error_message,
            "personality_seq": self._personality_seq,
            "desktop_settings": self.engine.desktop_settings.as_dict(),
        }

    def _schedule_broadcast(self, envelope: DesktopEnvelope) -> None:
        if self._loop is None:
            try:
                self._loop = asyncio.get_running_loop()
            except RuntimeError:
                return
        self._loop.call_soon_threadsafe(
            lambda: asyncio.create_task(self.broadcast(envelope))
        )

    def _schedule_state_broadcast(self, request_id: Optional[str] = None) -> None:
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="state_update",
                request_id=request_id,
                payload=self.snapshot_state(),
            )
        )

    def _record_task_snapshot(self, conv_id: str, task_id: str, snap: Optional[Dict[str, Any]]) -> None:
        if not isinstance(snap, dict):
            return
        cid = (conv_id or self._active_session_id or "desktop").strip()
        bucket = self._task_snapshots_by_conv.setdefault(cid, {})
        bucket[task_id] = snap
        # Keep per-conversation bucket bounded to 6 most recent tasks without dropping running tasks
        if len(bucket) > 6:
            terminal_keys = [
                k
                for k, v in bucket.items()
                if str(v.get("state", "")).lower()
                in ("completed", "partially_completed", "failed", "cancelled", "waiting_for_clarification")
                and k != task_id
            ]
            for old_k in terminal_keys[: len(bucket) - 6]:
                bucket.pop(old_k, None)
        # Keep total cached conversations and seq tracking bounded across long-running sessions
        if len(self._task_snapshots_by_conv) > 24:
            for old_cid in list(self._task_snapshots_by_conv.keys()):
                if old_cid != cid and old_cid != self._active_session_id:
                    self._task_snapshots_by_conv.pop(old_cid, None)
                    if len(self._task_snapshots_by_conv) <= 24:
                        break
        if len(self._seen_agent_seqs) > 256:
            for old_tid in list(self._seen_agent_seqs.keys())[: len(self._seen_agent_seqs) - 256]:
                if old_tid != task_id:
                    self._seen_agent_seqs.pop(old_tid, None)

    def _on_agent_event(self, ev: AgentEvent) -> None:
        if ev.task_id in self._cancelled_task_ids and ev.event not in ("cancelled", "cancelling"):
            return
        if ev.seq > 0:
            last_seq = self._seen_agent_seqs.get(ev.task_id, 0)
            if ev.seq <= last_seq:
                return
            self._seen_agent_seqs[ev.task_id] = ev.seq

        conv_id = (ev.session_id or self._active_session_id or "desktop").strip()
        progress_val: Optional[float] = ev.progress
        ev_act = (ev.activity or "").lower()
        if ev.event in ("task_created", "planning", "planning_started", "replanned"):
            self._cancel_completion_pulse()
            self._error_message = None
            self._task_running = True
            self._active_task_id = ev.task_id
            self._active_activity = ev_act or "planning"
            self._last_tool = ev.message or ev.step_id
            if ev.event == "replanned":
                self._pending_approval = None
            progress_val = None
            self._task_progress = None
        elif ev.event in ("execution_started", "step_started", "step_completed"):
            self._cancel_completion_pulse()
            self._error_message = None
            self._task_running = True
            self._active_task_id = ev.task_id
            self._active_activity = (
                "executing" if ev_act in ("", "running") else ev_act
            )
            self._last_tool = ev.message or ev.step_id
            self._task_progress = float(ev.progress) if ev.progress is not None else None
            progress_val = self._task_progress
        elif ev.event in ("step_failed", "recovering"):
            self._cancel_completion_pulse()
            self._task_running = True
            self._active_task_id = ev.task_id
            self._active_activity = "recovering" if ev.event == "recovering" else (self._active_activity or "executing")
            self._last_tool = ev.message or ev.step_id
        elif ev.event in ("verifying", "verification_started", "verification_completed"):
            self._cancel_completion_pulse()
            self._task_running = True
            self._active_task_id = ev.task_id
            self._active_activity = "verifying"
            self._last_tool = ev.message or "Verifying results..."
        elif ev.event == "cancelling":
            self._cancel_completion_pulse()
            self._task_running = True
            self._active_task_id = ev.task_id
            self._active_activity = "cancelling"
            self._last_tool = ev.message or "Stopping task..."
        elif ev.event == "waiting_for_approval":
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = ev.task_id
            self._active_activity = "approval"
            self._last_tool = ev.message
            self._pending_approval = self._lookup_pending_approval(
                task_id=ev.task_id,
                session_id=conv_id,
                fallback_summary=ev.message,
            )
            self._schedule_broadcast(
                DesktopEnvelope(
                    event_type="approval_required",
                    request_id=ev.task_id,
                    payload=self._pending_approval or {},
                )
            )
        elif ev.event == "completed":
            self._task_running = False
            self._active_task_id = None
            self._active_activity = "complete"
            self._task_progress = 1.0
            self._last_tool = None
            self._pending_approval = None
            self._schedule_completion_pulse(request_id=ev.task_id)
        elif ev.event == "partially_completed":
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = None
            self._active_activity = "complete"
            self._task_progress = None
            self._last_tool = None
            self._pending_approval = None
        elif ev.event == "clarification_required":
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = None
            self._active_activity = "ready"
            self._task_progress = None
            self._last_tool = None
            self._pending_approval = None
        elif ev.event in ("failed", "emergency_stop"):
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = None
            self._active_activity = "error"
            self._task_progress = None
            self._last_tool = None
            self._pending_approval = None
            self._error_message = ev.message or "Task failed."
        elif ev.event in ("cancelled", "paused"):
            self._cancel_completion_pulse()
            self._task_running = False
            self._task_progress = None
            self._last_tool = None
            self._pending_approval = None
            self._active_activity = "ready"
            if ev.event == "cancelled":
                self._active_task_id = None
                self._cancelled_task_ids.append(ev.task_id)

        snap = dict(ev.task_snapshot) if isinstance(ev.task_snapshot, dict) else None
        if snap is not None and ev.event == "waiting_for_approval" and snap.get("pending_approval") is None:
            snap["pending_approval"] = self._pending_approval
        if snap is not None:
            self._record_task_snapshot(conv_id, ev.task_id, snap)

        self._assistant_state = self._compute_visual_state()
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="task_progress",
                request_id=ev.task_id,
                payload={
                    "event_id": f"{ev.task_id}:{ev.seq or uuid.uuid4().hex[:6]}",
                    "event": ev.progress_event or ev.event,
                    "legacy_event": ev.event,
                    "seq": ev.seq,
                    "task_id": ev.task_id,
                    "conversation_id": conv_id,
                    "activity": self._active_activity,
                    "verification_status": ev.verification_status,
                    "message": ev.message,
                    "step_id": ev.step_id,
                    "task": snap,
                },
            )
        )
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="tool_event",
                request_id=ev.task_id,
                payload={
                    "conversation_id": conv_id,
                    "task_id": ev.task_id,
                    "state": ev.state,
                    "event": ev.event,
                    "message": ev.message,
                    "progress": progress_val,
                    "step_id": ev.step_id,
                },
            )
        )
        self._schedule_state_broadcast(ev.task_id)

    def _reset_audio_telemetry(self) -> None:
        self._playback_gen += 1
        self._on_audio_metrics(
            AudioAnalysisFrame(
                source="idle",
                profile_key=self.engine.active_personality.id,
                timestamp=time.monotonic(),
            ),
            0.0,
        )

    def _on_audio_metrics(self, frame: AudioAnalysisFrame, playback_delay_s: float = 0.0) -> None:
        if not self._clients:
            return
        is_zero = frame.is_silent()
        if is_zero:
            if not self._last_audio_nonzero:
                return
            self._last_audio_nonzero = False
            self._audio_seq += 1
            self._last_audio_emit_at = time.monotonic()
            self._schedule_broadcast(
                DesktopEnvelope(
                    event_type="audio_level",
                    payload=AudioAnalysisFrame(
                        source=frame.source,
                        profile_key=frame.profile_key,
                        silence_duration_ms=frame.silence_duration_ms,
                        timestamp=frame.timestamp,
                    ).to_payload(seq=self._audio_seq),
                )
            )
            return

        if self._mic_muted or self._voice_state == VoiceState.MUTED:
            return
        if frame.source == "mic" and self._voice_state not in (VoiceState.LISTENING, VoiceState.ACTIVATED):
            return
        if frame.source == "tts" and self._voice_state != VoiceState.SPEAKING:
            return

        now = time.monotonic()
        if (now - self._last_audio_emit_at) < 0.024:
            return
        self._last_audio_emit_at = now
        self._last_audio_nonzero = True
        self._audio_seq += 1
        seq = self._audio_seq
        payload = frame.to_payload(seq=seq)
        envelope = DesktopEnvelope(event_type="audio_level", payload=payload)

        # Compensate output audio ring-buffer latency so visuals match speaker emission closely
        effective_delay = 0.0
        if frame.source == "tts" and playback_delay_s > 0.020:
            effective_delay = max(0.0, min(0.095, float(playback_delay_s) - 0.015))

        if effective_delay >= 0.006 and self._loop is not None:
            gen = self._playback_gen

            def _emit_aligned() -> None:
                if (
                    self._playback_gen != gen
                    or self._mic_muted
                    or self._voice_state != VoiceState.SPEAKING
                    or not self._clients
                ):
                    return
                asyncio.create_task(self.broadcast(envelope))

            self._loop.call_later(effective_delay, _emit_aligned)
            return

        self._schedule_broadcast(envelope)

    def _on_audio_level(self, mic_lvl: float, playback_lvl: float, brightness: float = 0.0) -> None:
        if not self._clients:
            return
        m = max(0.0, min(1.0, float(mic_lvl)))
        p = max(0.0, min(1.0, float(playback_lvl)))
        b = max(0.0, min(1.0, float(brightness)))
        is_zero = m <= 0.0 and p <= 0.0
        now = time.monotonic()
        if is_zero:
            if not self._last_audio_nonzero:
                return
            self._last_audio_nonzero = False
        else:
            if (now - self._last_audio_emit_at) < 0.024:
                return
            self._last_audio_nonzero = True
        self._last_audio_emit_at = now
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="audio_level",
                payload={"mic": round(m, 4), "playback": round(p, 4), "brightness": round(b, 4)},
            )
        )

    def _on_voice_state(self, vstate: VoiceState, detail: str) -> None:
        prev = self._voice_state
        self._voice_state = vstate
        self._mic_muted = vstate == VoiceState.MUTED
        hands_free = bool(getattr(self.engine.settings, "hands_free_mode", False))
        self._wake_word_active = (vstate == VoiceState.STANDBY) or (
            self.voice_active
            and not hands_free
            and not self._mic_muted
            and vstate in (VoiceState.LISTENING, VoiceState.ACTIVATED, VoiceState.THINKING, VoiceState.SPEAKING, VoiceState.SWITCHING)
        )
        if vstate in (VoiceState.LISTENING, VoiceState.ACTIVATED, VoiceState.SPEAKING, VoiceState.THINKING):
            self._cancel_completion_pulse()
        if vstate == VoiceState.ERROR:
            self._error_message = detail or "Voice pipeline error."
            self._cancel_completion_pulse()
        elif vstate in (VoiceState.STANDBY, VoiceState.LISTENING, VoiceState.READY if hasattr(VoiceState, "READY") else VoiceState.IDLE):
            self._error_message = None
        if prev != vstate and vstate not in (VoiceState.LISTENING, VoiceState.ACTIVATED, VoiceState.SPEAKING):
            self._reset_audio_telemetry()
        elif prev == VoiceState.SPEAKING and vstate != VoiceState.SPEAKING:
            self._reset_audio_telemetry()
        self._assistant_state = self._compute_visual_state()
        self._schedule_state_broadcast()

    def _on_voice_transcript(self, role: str, text: str) -> None:
        cid = self._active_session_id or "desktop"
        is_temp = cid in self._temporary_sessions or self._active_conversation_temporary
        msg_role = "user" if role == "You" else "assistant"
        personality_id = self.engine.active_personality.id
        msg_id = f"voice-{uuid.uuid4().hex[:12]}"
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="transcript",
                payload={
                    "conversation_id": cid,
                    "message_id": msg_id,
                    "role": msg_role,
                    "speaker": role,
                    "personality_id": personality_id,
                    "text": text,
                    "temporary": is_temp,
                },
            )
        )
        if not is_temp and self._loop is not None:
            async def _persist_voice_turn() -> None:
                try:
                    await self.engine.conversations.append_message(
                        conversation_id=cid,
                        message_id=msg_id,
                        role=msg_role,
                        speaker=role,
                        personality_id=personality_id,
                        content=text,
                    )
                    summary = await self.engine.conversations.get_conversation(cid)
                    if summary is not None:
                        await self.broadcast(
                            DesktopEnvelope(
                                event_type="conversation_updated",
                                payload=summary["conversation"],
                            )
                        )
                except Exception as exc:
                    logger.debug("Voice transcript persistence skipped: %s", exc)

            self._loop.call_soon_threadsafe(lambda: asyncio.create_task(_persist_voice_turn()))

    def _on_voice_stream_chunk(self, message_id: str, speaker: str, chunk: str) -> None:
        if not chunk:
            return
        cid = self._active_session_id or "desktop"
        personality_id = self.engine.active_personality.id
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="chat_chunk",
                payload={
                    "conversation_id": cid,
                    "message_id": message_id,
                    "content": chunk,
                    "assistant_name": speaker,
                    "personality_id": personality_id,
                },
            )
        )

    def _on_voice_stream_done(
        self,
        message_id: str,
        speaker: str,
        final_text: str,
        interrupted: bool,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        cid = self._active_session_id or "desktop"
        is_temp = cid in self._temporary_sessions or self._active_conversation_temporary
        personality_id = self.engine.active_personality.id
        clean_sources = list(sources or [])
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="chat_done",
                payload={
                    "conversation_id": cid,
                    "message_id": message_id,
                    "content": final_text,
                    "assistant_name": speaker,
                    "personality_id": personality_id,
                    "tools_used": ["web_search"] if clean_sources else [],
                    "sources": clean_sources,
                    "spoken": True,
                    "interrupted": interrupted,
                },
            )
        )
        if not is_temp and final_text and self._loop is not None:
            async def _persist_voice_stream() -> None:
                try:
                    await self.engine.conversations.append_message(
                        conversation_id=cid,
                        message_id=message_id,
                        role="assistant",
                        speaker=speaker,
                        personality_id=personality_id,
                        content=final_text,
                        tools_used=["web_search"] if clean_sources else None,
                        sources=clean_sources or None,
                        stopped=interrupted,
                    )
                    summary = await self.engine.conversations.get_conversation(cid)
                    if summary is not None:
                        await self.broadcast(
                            DesktopEnvelope(
                                event_type="conversation_updated",
                                payload=summary["conversation"],
                            )
                        )
                except Exception as exc:
                    logger.debug("Voice streamed turn persistence skipped: %s", exc)

            self._loop.call_soon_threadsafe(lambda: asyncio.create_task(_persist_voice_stream()))

    async def set_active_conversation(
        self,
        conversation_id: str,
        *,
        temporary: bool = False,
    ) -> None:
        cid = (conversation_id or "desktop").strip()
        self._active_session_id = cid
        self._active_conversation_temporary = temporary
        if temporary:
            self._temporary_sessions.add(cid)
        else:
            existing = await self.engine.conversations.get_conversation(cid)
            if existing is not None:
                await self.engine.hydrate_conversation_context(
                    cid,
                    existing.get("messages", []),
                    force_rehydrate=True,
                )
                await self.engine.conversations.update_preferences({"last_conversation_id": cid})
            else:
                self.engine.invalidate_conversation_context(cid)
            if cid not in self._task_snapshots_by_conv:
                try:
                    persisted_tasks = await self.engine.agent.list_tasks(session_id=cid, limit=5)
                    for pt in reversed(persisted_tasks):
                        self._record_task_snapshot(cid, pt.task_id, pt.to_progress_snapshot())
                except Exception as exc:
                    logger.debug("Task snapshot preload skipped for %s: %s", cid, exc)
        await self.broadcast(
            DesktopEnvelope(
                event_type="conversation_selected",
                payload={
                    "conversation_id": cid,
                    "temporary": self._active_conversation_temporary,
                },
            )
        )
        await self.broadcast(
            DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
        )

    async def toggle_mic_state(self) -> Dict[str, Any]:
        """Toggle mute when voice is active, or start voice standby if inactive."""
        if self.voice_active:
            return await self.set_muted(not self._mic_muted)
        return await self.start_voice(session_id=self._active_session_id, hands_free=False)

    async def switch_personality_synced(self, target_id: Optional[str] = None) -> Dict[str, Any]:
        """Switch or cycle active personality across voice, engine, and all desktop windows."""
        async with self._switch_lock:
            enabled = self.engine.personalities.list_personalities(include_disabled=False)
            current_id = self.engine.active_personality.id
            if not target_id:
                ids = [p.id for p in enabled]
                if len(ids) >= 2 and current_id in ids:
                    pid = ids[(ids.index(current_id) + 1) % len(ids)]
                else:
                    pid = current_id
            else:
                pid = target_id.strip().lower()

            if pid == current_id:
                return self.snapshot_state()

            if self.voice_active and self._voice_pipeline is not None:
                profile = await self._voice_pipeline.switch_personality(pid)
                self._on_audio_level(0.0, 0.0, 0.0)
                if self._voice_state in (VoiceState.SPEAKING, VoiceState.SWITCHING):
                    self._voice_state = VoiceState.STANDBY
            else:
                profile = await self.engine.switch_personality(pid)

            payload = {"switched_to": profile.id, **self.snapshot_state()}
            await self.broadcast(DesktopEnvelope(event_type="state_update", payload=payload))
            return payload

    async def stop_speaking_aloud(self) -> None:
        self._playback_gen += 1
        if self._read_aloud_player is not None:
            self._read_aloud_player.stop()
        if self._voice_pipeline is not None and getattr(self._voice_pipeline.player, "is_playing", False):
            self._voice_pipeline.player.stop()
        if self._read_aloud_task is not None and not self._read_aloud_task.done():
            self._read_aloud_task.cancel()
            try:
                await self._read_aloud_task
            except asyncio.CancelledError:
                pass
        self._read_aloud_task = None
        self._speaking_message_id = None
        if self._voice_state == VoiceState.SPEAKING:
            self._voice_state = VoiceState.STANDBY if self.voice_active else VoiceState.IDLE
        self._reset_audio_telemetry()
        await self.broadcast(
            DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
        )

    async def speak_message_aloud(self, text: str, *, message_id: Optional[str] = None) -> None:
        speakable = strip_markdown_for_tts(text)
        if not speakable:
            return
        await self.stop_speaking_aloud()
        profile = self.engine.active_personality
        cfg = self.engine.desktop_settings.get()
        pid = profile.id.lower()
        target_voice = cfg.voice.friday_voice if pid == "friday" else cfg.voice.jarvis_voice
        target_speed = cfg.voice.friday_speed if pid == "friday" else cfg.voice.jarvis_speed
        target_volume = cfg.voice.friday_volume if pid == "friday" else cfg.voice.jarvis_volume
        from jarvis.voice.tts import resolve_kokoro_lang, resolve_macos_fallback_voice

        target_lang = resolve_kokoro_lang(profile.language, target_voice)
        target_fb = resolve_macos_fallback_voice(target_voice, profile.macos_fallback_voice)
        if self._read_aloud_tts is None:
            s = self.engine.settings
            self._read_aloud_tts = VoiceSynthesizer(
                kokoro_model_path=s.kokoro_model_path,
                kokoro_voices_path=s.kokoro_voices_path,
                voice=target_voice,
                language=target_lang,
                speaking_speed=target_speed,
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
            self._read_aloud_tts.personality_id = pid
        else:
            self._read_aloud_tts.voice_override = None
            self._read_aloud_tts.configure_voice(
                target_voice,
                target_lang,
                target_speed,
                personality_id=pid,
            )
            self._read_aloud_tts.configure_speech_options(
                tts_engine=cfg.voice.tts_engine,
                performance_mode=cfg.voice.performance_mode,
                expression_intensity=cfg.voice.expression_intensity,
                natural_expressions=cfg.voice.natural_expressions,
                auto_language_detection=cfg.voice.auto_language_detection,
            )
            self._read_aloud_tts.macos_fallback_voice = target_fb
        self._read_aloud_tts.set_output_volume(target_volume)

        if self._read_aloud_player is None:
            self._read_aloud_player = InterruptibleAudioPlayer(
                output_device=cfg.voice.output_device or self.engine.settings.output_device,
                on_playback_metrics=lambda f, d: self._on_audio_metrics(f, d),
                profile_key=profile.id,
            )
        else:
            self._read_aloud_player.profile_key = profile.id
            self._read_aloud_player.output_device = cfg.voice.output_device or self.engine.settings.output_device
            self._read_aloud_player.reset()

        self._speaking_message_id = message_id or "aloud"
        prev_vstate = self._voice_state
        self._voice_state = VoiceState.SPEAKING
        await self.broadcast(
            DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
        )

        async def _play_worker() -> None:
            try:
                assert self._read_aloud_tts is not None
                assert self._read_aloud_player is not None
                samples, sr = await asyncio.to_thread(self._read_aloud_tts.synthesize, speakable)
                trimmed = trim_silence(samples)
                if trimmed.size > 0 and self._voice_state == VoiceState.SPEAKING:
                    if self._voice_pipeline is not None:
                        self._voice_pipeline.speaker_verifier.echo_suppressor.push_playback_reference(trimmed, sr)
                    await self._read_aloud_player.play(trimmed, sr)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning("Read-aloud TTS failed: %s", exc)
            finally:
                self._speaking_message_id = None
                if self._voice_state == VoiceState.SPEAKING:
                    self._voice_state = VoiceState.STANDBY if self.voice_active else (
                        VoiceState.MUTED if self._mic_muted else (
                            prev_vstate if prev_vstate != VoiceState.SPEAKING else VoiceState.IDLE
                        )
                    )
                self._reset_audio_telemetry()
                await self.broadcast(
                    DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
                )

        self._read_aloud_task = asyncio.create_task(_play_worker(), name="desktop-read-aloud")

    async def refresh_health(self) -> Dict[str, Any]:
        status = await self.engine.ollama.check_health()
        self._ollama_reachable = bool(status.reachable)
        self._ollama_model = status.configured_model
        await self.broadcast(
            DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
        )
        return self.snapshot_state()

    async def connect(self, ws: WebSocket) -> None:
        self._loop = asyncio.get_running_loop()
        await ws.accept()
        self._clients.add(ws)
        await self.refresh_health()

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, envelope: DesktopEnvelope) -> None:
        if not self._clients:
            return
        data = envelope.model_dump_json()
        dead: List[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def schedule_prewarm(self, delay_seconds: float = 0.8) -> None:
        """Preload local STT/KWS/VAD models silently in the background (mic remains OFF)."""
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return

        async def _prewarm() -> None:
            try:
                await asyncio.sleep(delay_seconds)
                async with self._voice_lock:
                    if self._warm_voice_pipeline is not None:
                        vp = self._warm_voice_pipeline
                    else:
                        vp = VoicePipeline(
                            engine=self.engine,
                            settings=self.engine.settings,
                            on_state_change=self._on_voice_state,
                            on_transcript=self._on_voice_transcript,
                            on_stream_chunk=self._on_voice_stream_chunk,
                            on_stream_done=self._on_voice_stream_done,
                            on_audio_level=self._on_audio_level,
                            on_audio_metrics=self._on_audio_metrics,
                            session_id_resolver=lambda: self._active_session_id or "desktop",
                        )
                        setattr(vp, "keep_warm_on_stop", True)
                        self._warm_voice_pipeline = vp
                # Load STT/VAD/KWS off the event loop without touching microphone permissions/stream
                if not vp.stt.is_loaded or not vp.wake_detector.is_available:
                    prev_cb = vp._on_state_change
                    vp._on_state_change = None
                    try:
                        await vp.warmup(load_kws=True)
                    finally:
                        vp._on_state_change = prev_cb
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.debug("Background voice prewarm skipped: %s", exc)

        self._prewarm_task = asyncio.create_task(_prewarm(), name="desktop-voice-prewarm")

    async def start_voice(self, *, session_id: Optional[str] = None, hands_free: bool = False) -> Dict[str, Any]:
        # Wait cleanly if initial startup prewarm is partway through so we never spawn duplicate pipelines
        prewarm = self._prewarm_task
        if prewarm is not None and not prewarm.done() and self._warm_voice_pipeline is not None:
            try:
                await asyncio.wait_for(asyncio.shield(prewarm), timeout=8.0)
            except Exception:
                pass

        async with self._voice_lock:
            if self.voice_active:
                if self._voice_pipeline is not None and self._mic_muted:
                    self._voice_pipeline.set_muted(False)
                    self._mic_muted = False
                await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))
                return self.snapshot_state()

            self.engine.settings.hands_free_mode = hands_free
            effective_sid = session_id or self._active_session_id or "desktop"

            if self._warm_voice_pipeline is not None:
                vp = self._warm_voice_pipeline
                vp.settings = self.engine.settings
                vp._hands_free_mode = hands_free
                vp._stop_requested = False
                vp._muted = False
                vp._on_state_change = self._on_voice_state
                vp._on_stream_chunk = self._on_voice_stream_chunk
                vp._on_stream_done = self._on_voice_stream_done
                vp._session_id_resolver = lambda: self._active_session_id or effective_sid
                vp._sync_personality_to_voice()
                self._voice_pipeline = vp
            else:
                self._voice_pipeline = VoicePipeline(
                    engine=self.engine,
                    settings=self.engine.settings,
                    on_state_change=self._on_voice_state,
                    on_transcript=self._on_voice_transcript,
                    on_stream_chunk=self._on_voice_stream_chunk,
                    on_stream_done=self._on_voice_stream_done,
                    on_audio_level=self._on_audio_level,
                    on_audio_metrics=self._on_audio_metrics,
                    session_id_resolver=lambda: self._active_session_id or effective_sid,
                )
                setattr(self._voice_pipeline, "keep_warm_on_stop", True)
                self._warm_voice_pipeline = self._voice_pipeline

            self.engine.capabilities.speech_output = self._voice_pipeline.tts
            self._mic_enabled = True
            self._mic_muted = False
            is_warm = self._voice_pipeline.stt.is_loaded and (
                hands_free or self._voice_pipeline.wake_detector.is_available
            )
            if is_warm:
                self._voice_state = VoiceState.LISTENING if hands_free else VoiceState.STANDBY
                self._wake_word_active = not hands_free
            else:
                self._wake_word_active = False

            async def _runner() -> None:
                assert self._voice_pipeline is not None
                try:
                    await self._voice_pipeline.run_wake_word_loop(session_id=effective_sid)
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    logger.warning("Managed voice pipeline stopped with error: %s", exc)
                    await self.broadcast(
                        DesktopEnvelope(
                            event_type="error",
                            error=str(exc),
                            payload={"source": "voice"},
                        )
                    )
                finally:
                    self._voice_state = VoiceState.IDLE
                    self._mic_enabled = False
                    self._mic_muted = False
                    self._wake_word_active = False
                    self._on_audio_level(0.0, 0.0, 0.0)
                    self._assistant_state = self._compute_visual_state()
                    await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))

            self._voice_task = asyncio.create_task(_runner(), name="desktop-voice-loop")
            await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))
            return self.snapshot_state()

    async def stop_voice(self) -> Dict[str, Any]:
        async with self._voice_lock:
            if self._voice_pipeline is not None:
                self._voice_pipeline._on_state_change = None
                self._voice_pipeline.request_stop()
            if self._voice_task is not None and not self._voice_task.done():
                self._voice_task.cancel()
                try:
                    await asyncio.wait_for(self._voice_task, timeout=4.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
            if self._voice_pipeline is not None:
                try:
                    await self._voice_pipeline.mic.stop()
                except Exception:
                    pass
                if hasattr(self._voice_pipeline.tts, "cancel"):
                    self._voice_pipeline.tts.cancel()
            self._voice_task = None
            self._voice_pipeline = None
            self._voice_state = VoiceState.IDLE
            self._mic_enabled = False
            self._mic_muted = False
            self._wake_word_active = False
            self._on_audio_level(0.0, 0.0, 0.0)
            self._assistant_state = self._compute_visual_state()
            await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))
            return self.snapshot_state()

    async def set_muted(self, muted: bool) -> Dict[str, Any]:
        self._mic_muted = muted
        if muted:
            self._cancel_completion_pulse()
            self._reset_audio_telemetry()
        if self._voice_pipeline is not None:
            self._voice_pipeline.set_muted(muted)
        else:
            self._voice_state = VoiceState.MUTED if muted else VoiceState.IDLE
        self._assistant_state = self._compute_visual_state()
        await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))
        return self.snapshot_state()

    async def handle_ws_message(self, ws: WebSocket, raw: Dict[str, Any]) -> None:
        ev_type = str(raw.get("event_type", "")).strip()
        req_id = str(raw.get("request_id") or uuid.uuid4().hex[:10])
        payload = raw.get("payload") or {}

        if ev_type == "ping":
            await ws.send_text(
                DesktopEnvelope(
                    event_type="pong",
                    request_id=req_id,
                    payload=self.snapshot_state(),
                ).model_dump_json()
            )
            return

        if ev_type == "health_check":
            state = await self.refresh_health()
            await ws.send_text(
                DesktopEnvelope(event_type="state_update", request_id=req_id, payload=state).model_dump_json()
            )
            return

        if ev_type == "switch_personality":
            pid = str(payload.get("personality_id", "")).strip().lower()
            try:
                async with self._switch_lock:
                    current_id = self.engine.active_personality.id
                    if pid == current_id:
                        await ws.send_text(
                            DesktopEnvelope(
                                event_type="state_update",
                                request_id=req_id,
                                payload=self.snapshot_state(),
                            ).model_dump_json()
                        )
                        return

                    if self.voice_active and self._voice_pipeline is not None:
                        profile = await self._voice_pipeline.switch_personality(pid)
                        self._on_audio_level(0.0, 0.0, 0.0)
                        if self._voice_state in (VoiceState.SPEAKING, VoiceState.SWITCHING):
                            self._voice_state = VoiceState.STANDBY
                    else:
                        profile = await self.engine.switch_personality(pid)

                    await self.broadcast(
                        DesktopEnvelope(
                            event_type="state_update",
                            request_id=req_id,
                            payload={"switched_to": profile.id, **self.snapshot_state()},
                        )
                    )
            except Exception as exc:
                await ws.send_text(
                    DesktopEnvelope(event_type="error", request_id=req_id, error=str(exc)).model_dump_json()
                )
            return

        if ev_type == "toggle_mic":
            action = str(payload.get("action", "toggle")).lower()
            session_id = payload.get("session_id")
            hands_free = bool(payload.get("hands_free", False))
            try:
                if action == "start" or (action == "toggle" and not self.voice_active):
                    await self.start_voice(session_id=session_id, hands_free=hands_free)
                elif action == "stop" or (action == "toggle" and self.voice_active):
                    await self.stop_voice()
                elif action == "mute":
                    await self.set_muted(True)
                elif action == "unmute":
                    await self.set_muted(False)
                elif action == "interrupt" and self._voice_pipeline is not None:
                    self._voice_pipeline.interrupt_speaking()
                    self._reset_audio_telemetry()
                    await self.broadcast(
                        DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                    )
            except Exception as exc:
                await ws.send_text(
                    DesktopEnvelope(event_type="error", request_id=req_id, error=str(exc)).model_dump_json()
                )
            return

        if ev_type == "acknowledge_error":
            self._error_message = None
            await self.broadcast(
                DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
            )
            return

        if ev_type == "set_conversation":
            cid = str(payload.get("conversation_id") or payload.get("session_id") or "desktop").strip()
            is_temp = bool(payload.get("temporary", False))
            await self.set_active_conversation(cid, temporary=is_temp)
            return

        if ev_type == "draft_sync":
            cid = str(payload.get("conversation_id") or self._active_session_id or "desktop").strip()
            draft = str(payload.get("draft") or "")
            for client in list(self._clients):
                if client is ws:
                    continue
                try:
                    await client.send_text(
                        DesktopEnvelope(
                            event_type="draft_sync",
                            request_id=req_id,
                            payload={"conversation_id": cid, "draft": draft},
                        ).model_dump_json()
                    )
                except Exception:
                    pass
            return

        if ev_type == "speak_message":
            text = str(payload.get("text") or "").strip()
            msg_id = str(payload.get("message_id") or "") or None
            if text:
                await self.speak_message_aloud(text, message_id=msg_id)
            return

        if ev_type == "stop_speaking":
            await self.stop_speaking_aloud()
            return

        if ev_type == "resolve_approval":
            decision = str(payload.get("decision", "")).strip().lower()
            approval_id = payload.get("approval_id")
            task_id = payload.get("task_id")
            session_id = str(payload.get("session_id") or self._active_session_id or "desktop")
            dedup_key = f"{task_id or ''}:{approval_id or ''}"
            if dedup_key in self._resolving_approvals:
                return
            self._resolving_approvals.add(dedup_key)
            self._cancel_completion_pulse()
            self._error_message = None
            try:
                if task_id:
                    if decision == "approve":
                        self._pending_approval = None
                        self._task_running = True
                        self._active_task_id = str(task_id)
                        await self.broadcast(
                            DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                        )

                        async def _run_approved_task() -> None:
                            try:
                                task = await self.engine.agent.approve_task(str(task_id), approval_id=approval_id)
                                summary = task.final_summary or f"Task {task.task_id} finished ({task.state.value})."
                                await self.broadcast(
                                    DesktopEnvelope(
                                        event_type="transcript",
                                        request_id=req_id,
                                        payload={
                                            "conversation_id": task.session_id,
                                            "role": "assistant",
                                            "speaker": self.engine.active_personality.assistant_name,
                                            "text": summary,
                                        },
                                    )
                                )
                            except Exception as exc:
                                self._error_message = str(exc)
                                await self.broadcast(
                                    DesktopEnvelope(event_type="error", request_id=req_id, error=str(exc))
                                )
                            finally:
                                self._resolving_approvals.discard(dedup_key)
                                await self.broadcast(
                                    DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                                )

                        asyncio.create_task(_run_approved_task(), name=f"desktop-approve-{task_id}")
                        return
                    else:
                        self._pending_approval = None
                        await self.engine.agent.cancel_task(str(task_id))
                        self._resolving_approvals.discard(dedup_key)
                        await self.broadcast(
                            DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                        )
                        return
                elif approval_id:
                    if decision == "approve":
                        pending = self.engine.tools.approvals.approve(str(approval_id))
                        self._pending_approval = None
                        self._task_running = True
                        self._last_tool = f"Executing {pending.tool_name}..."
                        await self.broadcast(
                            DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                        )
                        res = await self.engine.tools.execute(
                            pending.tool_name,
                            pending.arguments,
                            session_id=pending.session_id,
                            personality_id=self.engine.active_personality.id,
                            approval_id=pending.approval_id,
                        )
                        self._task_running = False
                        self._last_tool = None
                        if res.success:
                            self._schedule_completion_pulse(request_id=req_id)
                        else:
                            self._error_message = res.error or res.output
                        await self.broadcast(
                            DesktopEnvelope(
                                event_type="transcript",
                                request_id=req_id,
                                payload={
                                    "conversation_id": pending.session_id or session_id,
                                    "role": "assistant",
                                    "speaker": self.engine.active_personality.assistant_name,
                                    "text": res.output,
                                },
                            )
                        )
                    else:
                        self.engine.tools.approvals.deny(str(approval_id))
                        self._pending_approval = None
                        self._last_tool = None
                    await self.broadcast(
                        DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                    )
                else:
                    raise ValueError("Missing approval_id or task_id.")
            except Exception as exc:
                self._pending_approval = None
                self._task_running = False
                self._last_tool = None
                self._error_message = str(exc)
                await ws.send_text(
                    DesktopEnvelope(event_type="error", request_id=req_id, error=str(exc)).model_dump_json()
                )
                await self.broadcast(
                    DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                )
            finally:
                self._resolving_approvals.discard(dedup_key)
            return

        if ev_type == "cancel_request":
            target_id = str(payload.get("request_id", req_id))
            explicit_task_id = str(payload.get("task_id") or "").strip() or None
            session_id = str(payload.get("session_id") or payload.get("conversation_id") or self._active_session_id or "desktop")
            self._cancelled_request_ids.append(target_id)
            self._cancel_completion_pulse()
            self._reset_audio_telemetry()
            self.engine.cancel_active_research(session_id)
            task = self._active_chat_tasks.pop(target_id, None)
            if task and not task.done():
                task.cancel()
            cancel_tid = explicit_task_id or self._active_task_id
            if cancel_tid:
                try:
                    await self.engine.agent.cancel_task(cancel_tid)
                except Exception:
                    pass
            else:
                active_agent = await self.engine.agent.get_active_task(session_id=session_id)
                if active_agent is not None:
                    try:
                        await self.engine.agent.cancel_task(active_agent.task_id)
                    except Exception:
                        pass
            if self._pending_approval and self._pending_approval.get("approval_id"):
                self.engine.tools.approvals.deny(str(self._pending_approval["approval_id"]))
            self._chat_busy = False
            self._active_request_id = None
            self._task_running = False
            self._task_progress = None
            self._active_activity = "ready"
            self._last_tool = None
            self._pending_approval = None
            self._error_message = None
            await self.broadcast(
                DesktopEnvelope(
                    event_type="request_cancelled",
                    request_id=target_id,
                    payload=self.snapshot_state(),
                )
            )
            return

        if ev_type == "send_message":
            msg = str(payload.get("message", "")).strip()
            session_id = str(payload.get("conversation_id") or payload.get("session_id") or "desktop").strip()
            attachment_ids = [str(a) for a in (payload.get("attachment_ids") or []) if a]
            is_temp = bool(payload.get("temporary", False)) or (session_id in self._temporary_sessions)
            regenerate = bool(payload.get("regenerate", False))
            edit_message_id = str(payload.get("edit_message_id") or "") or None
            prevent_side_effect_tools = bool(payload.get("prevent_side_effect_tools", False))
            user_message_id = str(payload.get("user_message_id") or f"user-{req_id}")
            assistant_message_id = str(payload.get("assistant_message_id") or f"assistant-{req_id}")

            self._active_session_id = session_id
            self._active_conversation_temporary = is_temp
            if is_temp:
                self._temporary_sessions.add(session_id)

            if not msg and not attachment_ids:
                await ws.send_text(
                    DesktopEnvelope(
                        event_type="error",
                        request_id=req_id,
                        payload={"conversation_id": session_id},
                        error="Message cannot be empty.",
                    ).model_dump_json()
                )
                return

            effective_prompt = msg or "Please inspect and summarize the attached file(s)."

            async def _stream_chat() -> None:
                self._cancel_completion_pulse()
                self._error_message = None
                self._chat_busy = True
                self._active_request_id = req_id
                used_direct_tools: List[str] = []
                used_agent = False
                await self.broadcast(
                    DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                )
                full_content: List[str] = []
                last_session = session_id
                tools_used: List[str] = []
                sources_list: List[Dict[str, Any]] = []
                pending_approval_id: Optional[str] = None
                att_metas: List[Dict[str, Any]] = []
                att_context = ""
                use_tools_for_turn = not prevent_side_effect_tools
                turn_personality_id = self.engine.active_personality.id
                turn_assistant_name = self.engine.active_personality.assistant_name

                try:
                    # Handle edit or regenerate cleanly without mixing conversation contexts
                    if edit_message_id and not is_temp:
                        await self.engine.conversations.rewind_before_or_after(
                            session_id,
                            edit_message_id,
                            inclusive=True,
                        )
                    elif regenerate and not is_temp:
                        conv_data = await self.engine.conversations.get_conversation(session_id)
                        if conv_data and conv_data["messages"]:
                            msgs_list = conv_data["messages"]
                            last_msg = msgs_list[-1]
                            if last_msg["role"] == "assistant":
                                if last_msg.get("toolsUsed"):
                                    use_tools_for_turn = False
                                if len(msgs_list) >= 2 and msgs_list[-2]["role"] == "user":
                                    # Rewind including both user+assistant or replace assistant reply cleanly
                                    await self.engine.conversations.rewind_before_or_after(
                                        session_id,
                                        last_msg["id"],
                                        inclusive=True,
                                    )
                    elif regenerate and prevent_side_effect_tools:
                        use_tools_for_turn = False

                    if not is_temp:
                        existing = await self.engine.conversations.get_conversation(session_id)
                        if existing is not None:
                            await self.engine.hydrate_conversation_context(
                                session_id,
                                existing.get("messages", []),
                            )
                        await self.engine.conversations.update_preferences({"last_conversation_id": session_id})

                    if attachment_ids:
                        att_metas, att_context, att_warnings = await self.engine.attachments.build_prompt_context(
                            attachment_ids,
                            user_query=effective_prompt,
                            context_manager=self.engine.context_manager,
                            conversation_id=session_id,
                        )
                        if att_warnings:
                            await self.broadcast(
                                DesktopEnvelope(
                                    event_type="tool_event",
                                    request_id=req_id,
                                    payload={
                                        "conversation_id": session_id,
                                        "message": "; ".join(att_warnings),
                                        "progress": self._task_progress,
                                    },
                                )
                            )

                    if not regenerate:
                        user_display = msg or f"Attached {len(att_metas)} file(s)"
                        if not is_temp:
                            await self.engine.conversations.append_message(
                                conversation_id=session_id,
                                message_id=user_message_id,
                                role="user",
                                speaker="You",
                                personality_id=turn_personality_id,
                                content=user_display,
                                attachments=att_metas,
                            )
                            updated_conv = await self.engine.conversations.get_conversation(session_id)
                            if updated_conv is not None:
                                await self.broadcast(
                                    DesktopEnvelope(
                                        event_type="conversation_updated",
                                        request_id=req_id,
                                        payload=updated_conv["conversation"],
                                    )
                                )
                        await self.broadcast(
                            DesktopEnvelope(
                                event_type="conversation_message_added",
                                request_id=req_id,
                                payload={
                                    "conversation_id": session_id,
                                    "message_id": user_message_id,
                                    "role": "user",
                                    "speaker": "You",
                                    "personality_id": turn_personality_id,
                                    "content": user_display,
                                    "attachments": att_metas,
                                    "temporary": is_temp,
                                },
                            )
                        )

                    def _on_direct_tool_status(status_msg: str) -> None:
                        if req_id in self._cancelled_request_ids:
                            return
                        nonlocal used_agent
                        if self._active_task_id:
                            used_agent = True
                            self._last_tool = status_msg
                            self._task_running = True
                        elif self._error_message:
                            # Do not revert error/terminal state back to EXECUTING
                            return
                        else:
                            self._last_tool = status_msg
                            self._task_running = True
                            self._task_progress = None
                        self._schedule_broadcast(
                            DesktopEnvelope(
                                event_type="tool_event",
                                request_id=req_id,
                                payload={
                                    "conversation_id": session_id,
                                    "message": status_msg,
                                    "progress": self._task_progress,
                                },
                            )
                        )
                        self._schedule_state_broadcast(req_id)

                    async for ev in self.engine.chat_stream(
                        user_message=effective_prompt,
                        session_id=session_id,
                        use_tools=use_tools_for_turn,
                        on_tool_status=_on_direct_tool_status,
                        temporary=is_temp,
                        attachment_context=att_context or None,
                        attachments_metadata=att_metas,
                    ):
                        if req_id in self._cancelled_request_ids:
                            break
                        last_session = ev.session_id
                        if ev.assistant_name:
                            turn_assistant_name = ev.assistant_name
                        turn_personality_id = self.engine.active_personality.id
                        if ev.content:
                            full_content.append(ev.content)
                            await self.broadcast(
                                DesktopEnvelope(
                                    event_type="chat_chunk",
                                    request_id=req_id,
                                    payload={
                                        "conversation_id": session_id,
                                        "session_id": ev.session_id,
                                        "message_id": assistant_message_id,
                                        "content": ev.content,
                                        "assistant_name": turn_assistant_name,
                                        "personality_id": turn_personality_id,
                                    },
                                )
                            )
                        ev_tools = getattr(ev, "tools_used", None)
                        if ev_tools:
                            tools_used.extend(ev_tools)
                            used_direct_tools.extend(ev_tools)
                        ev_sources = getattr(ev, "sources", None)
                        if ev_sources:
                            sources_list = list(ev_sources)
                        ev_approval = getattr(ev, "pending_approval_id", None)
                        if ev_approval:
                            pending_approval_id = ev_approval
                        if ev.done:
                            if pending_approval_id:
                                self._task_running = False
                                self._task_progress = None
                                self._pending_approval = self._lookup_pending_approval(
                                    approval_id=pending_approval_id,
                                    session_id=last_session,
                                )
                                await self.broadcast(
                                    DesktopEnvelope(
                                        event_type="approval_required",
                                        request_id=req_id,
                                        payload=self._pending_approval or {"approval_id": pending_approval_id},
                                    )
                                )
                            elif used_direct_tools and not used_agent:
                                self._task_running = False
                                self._last_tool = None
                                self._schedule_completion_pulse(request_id=req_id)

                            final_text = "".join(full_content)
                            unique_tools = list(dict.fromkeys(tools_used))
                            if not is_temp and (final_text or ev.content):
                                await self.engine.conversations.append_message(
                                    conversation_id=session_id,
                                    message_id=assistant_message_id,
                                    role="assistant",
                                    speaker=turn_assistant_name,
                                    personality_id=turn_personality_id,
                                    content=final_text,
                                    tools_used=unique_tools,
                                    sources=sources_list or None,
                                    latency_ms=ev.total_duration_ms,
                                )
                                updated_conv = await self.engine.conversations.get_conversation(session_id)
                                if updated_conv is not None:
                                    await self.broadcast(
                                        DesktopEnvelope(
                                            event_type="conversation_updated",
                                            request_id=req_id,
                                            payload=updated_conv["conversation"],
                                        )
                                    )

                            await self.broadcast(
                                DesktopEnvelope(
                                    event_type="chat_done",
                                    request_id=req_id,
                                    payload={
                                        "conversation_id": session_id,
                                        "session_id": last_session,
                                        "message_id": assistant_message_id,
                                        "content": final_text,
                                        "assistant_name": turn_assistant_name,
                                        "personality_id": turn_personality_id,
                                        "tools_used": unique_tools,
                                        "sources": sources_list,
                                        "pending_approval_id": pending_approval_id,
                                        "eval_count": ev.eval_count,
                                        "total_duration_ms": ev.total_duration_ms,
                                    },
                                )
                            )
                except asyncio.CancelledError:
                    partial = "".join(full_content).strip()
                    if not is_temp and partial:
                        await self.engine.conversations.append_message(
                            conversation_id=session_id,
                            message_id=assistant_message_id,
                            role="assistant",
                            speaker=turn_assistant_name,
                            personality_id=turn_personality_id,
                            content=partial,
                            stopped=True,
                        )
                    await self.broadcast(
                        DesktopEnvelope(
                            event_type="request_cancelled",
                            request_id=req_id,
                            payload={"conversation_id": session_id, **self.snapshot_state()},
                        )
                    )
                except Exception as exc:
                    self._cancel_completion_pulse()
                    self._error_message = str(exc)
                    if not is_temp:
                        await self.engine.conversations.append_message(
                            conversation_id=session_id,
                            message_id=assistant_message_id,
                            role="assistant",
                            speaker=turn_assistant_name,
                            personality_id=turn_personality_id,
                            content="".join(full_content).strip(),
                            error=str(exc),
                        )
                    await self.broadcast(
                        DesktopEnvelope(
                            event_type="error",
                            request_id=req_id,
                            payload={"conversation_id": session_id},
                            error=str(exc),
                        )
                    )
                finally:
                    self._active_chat_tasks.pop(req_id, None)
                    self._chat_busy = bool(self._active_chat_tasks)
                    if self._active_request_id == req_id:
                        self._active_request_id = None
                    self._task_running = False
                    self._last_tool = None
                    await self.broadcast(
                        DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                    )

            t = asyncio.create_task(_stream_chat(), name=f"desktop-chat-{req_id}")
            self._active_chat_tasks[req_id] = t
            return

    async def shutdown(self) -> None:
        self.engine.timers.unsubscribe(self._on_timer_alarm_alert)
        self._cancel_completion_pulse()
        await self.stop_speaking_aloud()
        for tid, t in list(self._active_chat_tasks.items()):
            if not t.done():
                t.cancel()
        self._active_chat_tasks.clear()
        self.engine.attachments.cleanup_all_temporary()
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        await self.stop_voice()
        if self._warm_voice_pipeline is not None:
            try:
                self._warm_voice_pipeline.wake_detector.close()
            except Exception:
                pass
            if hasattr(self._warm_voice_pipeline.tts, "shutdown"):
                try:
                    self._warm_voice_pipeline.tts.shutdown()
                except Exception:
                    pass
            self._warm_voice_pipeline = None
        if self._read_aloud_tts is not None and hasattr(self._read_aloud_tts, "shutdown"):
            try:
                self._read_aloud_tts.shutdown()
            except Exception:
                pass
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()
