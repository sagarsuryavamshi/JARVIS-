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
        self._voice_task: Optional[asyncio.Task] = None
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
            self._read_aloud_tts.configure_voice(
                profile.voice,
                profile.language,
                profile.speaking_speed,
            )
            self._read_aloud_tts.macos_fallback_voice = profile.macos_fallback_voice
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
            return {
                "approval_id": matched.approval_id,
                "task_id": task_id,
                "tool_name": matched.tool_name,
                "summary": matched.summary,
                "session_id": matched.session_id,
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
            "task_running": self._task_running,
            "task_progress": self._task_progress,
            "active_task_id": self._active_task_id,
            "active_conversation_id": self._active_session_id,
            "speaking_message_id": self._speaking_message_id,
            "pending_approval": self._pending_approval,
            "error": self._error_message,
            "personality_seq": self._personality_seq,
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

    def _on_agent_event(self, ev: AgentEvent) -> None:
        if ev.task_id in self._cancelled_task_ids and ev.event != "cancelled":
            return

        progress_val: Optional[float] = ev.progress
        if ev.event in ("planning", "replanned"):
            self._cancel_completion_pulse()
            self._error_message = None
            self._task_running = True
            self._active_task_id = ev.task_id
            self._last_tool = ev.message or ev.step_id
            if ev.event == "replanned":
                self._pending_approval = None
            progress_val = None
            self._task_progress = None
        elif ev.event in ("step_started", "step_completed"):
            self._cancel_completion_pulse()
            self._error_message = None
            self._task_running = True
            self._active_task_id = ev.task_id
            self._last_tool = ev.message or ev.step_id
            self._task_progress = float(ev.progress) if ev.progress is not None else None
            progress_val = self._task_progress
        elif ev.event == "waiting_for_approval":
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = ev.task_id
            self._last_tool = ev.message
            self._pending_approval = self._lookup_pending_approval(
                task_id=ev.task_id,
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
            self._task_progress = 1.0
            self._last_tool = None
            self._pending_approval = None
            self._schedule_completion_pulse(request_id=ev.task_id)
        elif ev.event == "partially_completed":
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = None
            self._task_progress = None
            self._last_tool = None
            self._pending_approval = None
        elif ev.event in ("failed", "emergency_stop"):
            self._cancel_completion_pulse()
            self._task_running = False
            self._active_task_id = None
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
            if ev.event == "cancelled":
                self._active_task_id = None
                self._cancelled_task_ids.append(ev.task_id)

        self._assistant_state = self._compute_visual_state()
        self._schedule_broadcast(
            DesktopEnvelope(
                event_type="tool_event",
                request_id=ev.task_id,
                payload={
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
        self._wake_word_active = vstate == VoiceState.STANDBY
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
                turns = [
                    {"role": m["role"], "content": m["content"]}
                    for m in existing.get("messages", [])
                ]
                await self.engine.sessions.hydrate_session(cid, turns)
                await self.engine.conversations.update_preferences({"last_conversation_id": cid})
        await self.broadcast(
            DesktopEnvelope(event_type="state_update", payload=self.snapshot_state())
        )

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
        if self._read_aloud_tts is None:
            s = self.engine.settings
            self._read_aloud_tts = VoiceSynthesizer(
                kokoro_model_path=s.kokoro_model_path,
                kokoro_voices_path=s.kokoro_voices_path,
                voice=profile.voice,
                language=profile.language,
                speaking_speed=profile.speaking_speed,
                voice_override=s.kokoro_voice_override,
                macos_fallback_voice=profile.macos_fallback_voice,
            )
        else:
            self._read_aloud_tts.configure_voice(
                profile.voice,
                profile.language,
                profile.speaking_speed,
            )
            self._read_aloud_tts.macos_fallback_voice = profile.macos_fallback_voice

        if self._read_aloud_player is None:
            self._read_aloud_player = InterruptibleAudioPlayer(
                output_device=self.engine.settings.output_device,
                on_playback_metrics=lambda f, d: self._on_audio_metrics(f, d),
                profile_key=profile.id,
            )
        else:
            self._read_aloud_player.profile_key = profile.id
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

    async def start_voice(self, *, session_id: Optional[str] = None, hands_free: bool = False) -> Dict[str, Any]:
        if self.voice_active:
            if self._voice_pipeline is not None and self._mic_muted:
                self._voice_pipeline.set_muted(False)
                self._mic_muted = False
            await self.broadcast(DesktopEnvelope(event_type="state_update", payload=self.snapshot_state()))
            return self.snapshot_state()

        self.engine.settings.hands_free_mode = hands_free
        effective_sid = session_id or self._active_session_id or "desktop"
        self._voice_pipeline = VoicePipeline(
            engine=self.engine,
            settings=self.engine.settings,
            on_state_change=self._on_voice_state,
            on_transcript=self._on_voice_transcript,
            on_audio_level=self._on_audio_level,
            on_audio_metrics=self._on_audio_metrics,
            session_id_resolver=lambda: self._active_session_id or effective_sid,
        )
        self._mic_enabled = True
        self._mic_muted = False
        self._wake_word_active = not hands_free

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
        if self._voice_pipeline is not None:
            self._voice_pipeline.request_stop()
        if self._voice_task is not None and not self._voice_task.done():
            self._voice_task.cancel()
            try:
                await self._voice_task
            except asyncio.CancelledError:
                pass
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
                                await self.broadcast(
                                    DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                                )

                        asyncio.create_task(_run_approved_task(), name=f"desktop-approve-{task_id}")
                    else:
                        self._pending_approval = None
                        await self.engine.agent.cancel_task(str(task_id))
                        await self.broadcast(
                            DesktopEnvelope(event_type="state_update", request_id=req_id, payload=self.snapshot_state())
                        )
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
            return

        if ev_type == "cancel_request":
            target_id = str(payload.get("request_id", req_id))
            session_id = str(payload.get("session_id") or self._active_session_id or "desktop")
            self._cancelled_request_ids.append(target_id)
            self._cancel_completion_pulse()
            self._reset_audio_telemetry()
            task = self._active_chat_tasks.pop(target_id, None)
            if task and not task.done():
                task.cancel()
            if self._active_task_id:
                try:
                    await self.engine.agent.cancel_task(self._active_task_id)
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
                            turns = [
                                {"role": m["role"], "content": m["content"]}
                                for m in existing.get("messages", [])
                            ]
                            await self.engine.sessions.hydrate_session(session_id, turns)
                        await self.engine.conversations.update_preferences({"last_conversation_id": session_id})

                    if attachment_ids:
                        att_metas, att_context, att_warnings = await self.engine.attachments.build_prompt_context(
                            attachment_ids,
                            user_query=effective_prompt,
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

                    if not is_temp and not regenerate:
                        await self.engine.conversations.append_message(
                            conversation_id=session_id,
                            message_id=user_message_id,
                            role="user",
                            speaker="You",
                            personality_id=turn_personality_id,
                            content=msg or f"Attached {len(att_metas)} file(s)",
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

                    def _on_direct_tool_status(status_msg: str) -> None:
                        if req_id in self._cancelled_request_ids:
                            return
                        self._last_tool = status_msg
                        if not self._active_task_id:
                            self._task_running = True
                            self._task_progress = None
                        else:
                            nonlocal used_agent
                            used_agent = True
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
        await self.stop_voice()
        for ws in list(self._clients):
            try:
                await ws.close()
            except Exception:
                pass
        self._clients.clear()
