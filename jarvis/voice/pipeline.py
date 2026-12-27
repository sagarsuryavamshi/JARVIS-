"""Real-time local voice conversation pipeline (Wake Word -> VAD -> Whisper.cpp -> Qwen3:8b -> Kokoro-82M)."""

from __future__ import annotations

import asyncio
import collections
import logging
import math
import queue as thread_queue
import re
import time
import uuid
from typing import Any, Callable, Optional, Tuple

import numpy as np

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.response_policy import LOCAL_GREETING
from jarvis.personality.registry import PersonalityProfile
from jarvis.personality.switching import detect_personality_switch
from jarvis.voice.analyzer import AudioAnalysisFrame, RealtimeAudioAnalyzer
from jarvis.voice.audio import (
    AudioDeviceError,
    InterruptibleAudioPlayer,
    MicrophoneDisconnectedError,
    MicrophonePermissionError,
    MicrophoneStream,
    trim_silence,
)
from jarvis.voice.speaker import SpeakerVerifier, VerificationResult
from jarvis.voice.states import VoiceState
from jarvis.voice.stt import WhisperSTT
from jarvis.voice.text_stream import ReasoningFilter, SentenceChunker
from jarvis.voice.tts import VoiceSynthesizer
from jarvis.voice.vad import SileroVAD
from jarvis.voice.wakeword import (
    WakeWordDetector,
    WakeWordMatch,
    generate_activation_chime,
    generate_standby_chime,
    generate_thinking_ack_tone,
)

logger = logging.getLogger("jarvis.voice.pipeline")

StateCallback = Callable[[VoiceState, str], None]
TranscriptCallback = Callable[[str, str], None]
StreamChunkCallback = Callable[[str, str, str], None]
StreamDoneCallback = Callable[[str, str, str, bool], None]
AudioLevelCallback = Callable[[float, float, float], None]
AudioMetricsCallback = Callable[[AudioAnalysisFrame, float], None]

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]")

SLEEP_PHRASES = {"go to sleep", "go to sleep now", "stop listening", "goodbye", "bye", "standby"}
STOP_SPEAKING_PHRASES = {"stop speaking", "be quiet", "quiet", "shut up", "silence", "stop"}
CANCEL_TASK_PHRASES = {"cancel task", "cancel", "abort task"}
PAUSE_TASK_PHRASES = {"pause task", "pause the task"}
RESUME_TASK_PHRASES = {"resume task", "resume the task", "continue task"}
TASK_STATUS_PHRASES = {"what are you doing", "show task progress", "task progress", "task status"}
HANDS_FREE_ON_PHRASES = {"hands free mode", "enable hands free", "stay awake", "no wake word"}
HANDS_FREE_OFF_PHRASES = {"require wake word", "disable hands free", "wake word mode"}
SCREEN_VISION_PHRASES = {
    "whats on my screen",
    "what is on my screen",
    "explain this error",
    "explain the diagram",
    "displayed on the screen",
    "on the screen",
    "read this page",
    "analyze this design",
    "what should i click next",
}
CAMERA_ON_PHRASES = {
    "look through my camera",
    "look through the camera",
    "see through my camera",
    "see through the camera",
    "use the camera",
    "turn on the camera",
    "turn on camera",
    "enable the camera",
    "enable camera",
    "open the camera",
    "open camera",
    "start the camera",
    "start camera",
}
CAMERA_OFF_PHRASES = {
    "turn off the camera",
    "turn off camera",
    "disable the camera",
    "disable camera",
    "disable camera mode",
    "disable the camera mode",
    "stop the camera",
    "stop camera",
    "close the camera",
    "close camera",
    "off the camera",
}
CAMERA_QUERY_PHRASES = {
    "what am i holding",
    "what am i wearing",
    "tell me what i am wearing",
    "read this document",
    "what do you see",
    "what can you see",
    "what are you seeing",
    "describe what you see",
    "analyze what you are seeing",
    "through the camera",
    "through my camera",
    "in front of the camera",
}
GESTURE_ON_PHRASES = {"enable gesture control", "turn on gesture control"}
GESTURE_OFF_PHRASES = {"disable gesture control", "turn off gesture control"}
EXIT_VOICE_PHRASES = {
    "switch to text chat",
    "text chat mode",
    "text chart mode",
    "back to terminal",
    "return to chat",
    "return to text",
    "exit voice mode",
}
EMERGENCY_STOP_PHRASES = {"emergency stop", "abort everything", "halt all"}


def _normalize_command(text: str) -> str:
    return " ".join(_PUNCT_STRIP_RE.sub(" ", text.lower()).split())


def _is_shift_key_pressed() -> bool:
    """Return True if either Shift key is currently held via the active PlatformAdapter."""
    from jarvis.platform import get_platform_adapter

    return get_platform_adapter().is_shift_pressed()


def _matches_control_phrase(norm: str, phrases: set) -> bool:
    if norm in phrases:
        return True
    return any(norm.endswith(f" {p}") for p in phrases)


class VoicePipeline:
    """Orchestrates standby wake-word detection, multi-personality switching, and continuous voice chat."""

    def __init__(
        self,
        engine: JarvisEngine,
        settings: Optional[Settings] = None,
        stt: Optional[WhisperSTT] = None,
        tts: Optional[VoiceSynthesizer] = None,
        vad: Optional[SileroVAD] = None,
        mic: Optional[MicrophoneStream] = None,
        player: Optional[InterruptibleAudioPlayer] = None,
        wake_detector: Optional[WakeWordDetector] = None,
        speaker_verifier: Optional[SpeakerVerifier] = None,
        on_state_change: Optional[StateCallback] = None,
        on_transcript: Optional[TranscriptCallback] = None,
        on_stream_chunk: Optional[StreamChunkCallback] = None,
        on_stream_done: Optional[StreamDoneCallback] = None,
        on_audio_level: Optional[AudioLevelCallback] = None,
        on_audio_metrics: Optional[AudioMetricsCallback] = None,
        session_id_resolver: Optional[Callable[[], str]] = None,
    ) -> None:
        self.engine = engine
        self.settings = settings or engine.settings
        profile = self.engine.active_personality

        self.stt = stt or WhisperSTT(
            model_name=self.settings.whisper_model,
            models_dir=self.settings.whisper_models_dir,
            n_threads=self.settings.whisper_threads,
            language=profile.language,
            initial_prompt=self.settings.whisper_initial_prompt,
        )
        self.tts = tts or VoiceSynthesizer(
            kokoro_model_path=self.settings.kokoro_model_path,
            kokoro_voices_path=self.settings.kokoro_voices_path,
            voice=profile.voice,
            language=profile.language,
            speaking_speed=profile.speaking_speed,
            voice_override=None,
            macos_fallback_voice=profile.macos_fallback_voice,
            tts_engine=self.settings.tts_engine,
            performance_mode=self.settings.tts_performance_mode,
            expression_intensity=self.settings.tts_expression_intensity,
            natural_expressions=self.settings.tts_natural_expressions,
            auto_language_detection=self.settings.tts_auto_language,
            qwen3_tts_model_path=self.settings.qwen3_tts_model_path,
            chatterbox_model_path=self.settings.chatterbox_model_path,
            tts_worker_python=self.settings.tts_worker_python,
            tts_idle_unload_seconds=self.settings.tts_idle_unload_seconds,
            tts_refs_dir=self.settings.tts_refs_dir,
        )
        self.vad = vad or SileroVAD(
            model_path=self.settings.silero_vad_model_path,
            threshold=self.settings.vad_threshold,
        )
        auto_fallback = bool(getattr(self.settings, "auto_fallback_device", False))
        self.mic = mic or MicrophoneStream(
            sample_rate=self.settings.voice_sample_rate,
            chunk_samples=self.settings.voice_chunk_samples,
            device=self.settings.mic_device,
            auto_fallback=auto_fallback,
        )
        self.player = player or InterruptibleAudioPlayer(
            output_device=self.settings.output_device,
            auto_fallback=auto_fallback,
        )
        self.wake_detector = wake_detector or WakeWordDetector(
            model_dir=self.settings.kws_model_dir,
            keywords_score=self.settings.kws_keywords_score,
            keywords_threshold=self.settings.kws_keywords_threshold,
            num_threads=self.settings.kws_num_threads,
            cooldown_seconds=self.settings.wake_cooldown_seconds,
        )
        self.speaker_verifier = speaker_verifier or SpeakerVerifier(
            model_path=self.settings.speaker_model_path,
            profile_path=self.settings.speaker_profile_path,
            similarity_threshold=self.settings.speaker_similarity_threshold,
            uncertain_margin=self.settings.speaker_uncertain_margin,
            overlap_threshold=self.settings.speaker_overlap_threshold,
            num_threads=self.settings.speaker_num_threads,
            owner_only_mode=self.settings.owner_only_mode,
            guest_mode=self.settings.guest_mode,
            strict_enrolled_only=self.settings.strict_enrolled_only,
            enable_noise_suppression=self.settings.enable_noise_suppression,
            enable_echo_cancellation=self.settings.enable_echo_cancellation,
        )

        # Register TTS with engine capabilities so runtime identity/personality updates propagate
        self.engine.capabilities.speech_output = self.tts

        self._state = VoiceState.IDLE
        self._on_state_change = on_state_change
        self._on_transcript = on_transcript
        self._on_stream_chunk = on_stream_chunk
        self._on_stream_done = on_stream_done
        self._on_audio_level = on_audio_level
        self._on_audio_metrics = on_audio_metrics
        self._session_id_resolver = session_id_resolver
        self._greetings = collections.OrderedDict()
        self._mic_analyzer = RealtimeAudioAnalyzer()
        self._last_mic_emit_at: float = 0.0
        self._last_mic_nonzero: bool = False
        self._last_playback_emit_at: float = 0.0
        self._sync_personality_to_voice(profile)
        if hasattr(self.player, "on_playback_metrics") and (
            self._on_audio_metrics is not None or self._on_audio_level is not None
        ):
            self.player.on_playback_metrics = self._handle_playback_metrics
        elif self._on_audio_level is not None and hasattr(self.player, "on_playback_level"):
            self.player.on_playback_level = self._handle_playback_level
        self._stop_requested = False
        self._muted = False
        self._hands_free_mode = bool(self.settings.hands_free_mode)
        self._turn_interrupted = False
        self._shift_interrupted = False
        self._pending_wake_switch: Optional[WakeWordMatch] = None
        self._switch_generation: int = 0
        self._stage_latencies_ms: dict[str, float] = {}

    def record_stage_latency(self, stage: str, elapsed_ms: float) -> None:
        """Record scalar latency metrics without retaining raw audio samples."""
        self._stage_latencies_ms[stage] = round(max(0.0, float(elapsed_ms)), 2)

    def get_stage_latencies_ms(self) -> dict[str, float]:
        return dict(self._stage_latencies_ms)
        self._active_sentence_queue: Optional[asyncio.Queue] = None
        self._active_audio_queue: Optional[thread_queue.Queue] = None

    @property
    def state(self) -> VoiceState:
        return self._state

    @property
    def is_muted(self) -> bool:
        return self._muted

    @property
    def hands_free_mode(self) -> bool:
        return self._hands_free_mode

    def set_hands_free(self, enabled: bool) -> bool:
        """Toggle hands-free (no-wake-word) continuous listening mode."""
        self._hands_free_mode = bool(enabled)
        self.settings.hands_free_mode = self._hands_free_mode
        detail = (
            "Hands-free mode enabled (no wake word required)."
            if self._hands_free_mode
            else "Wake-word mode enabled."
        )
        if self._state in (VoiceState.STANDBY, VoiceState.LISTENING, VoiceState.ACTIVATED):
            self._set_state(self._state, detail)
        return self._hands_free_mode

    def set_muted(self, muted: bool) -> None:
        """Mute or unmute standby/listening microphone processing."""
        self._muted = muted
        if muted:
            self.player.stop()
            self.mic.flush()
            self._reset_audio_levels()
            self._set_state(VoiceState.MUTED, "Microphone muted")
        elif self._state == VoiceState.MUTED:
            self._set_state(VoiceState.STANDBY, "Standby")

    def _emit_audio_metrics(self, frame: AudioAnalysisFrame, playback_delay_s: float = 0.0) -> None:
        if self._on_audio_metrics is not None:
            try:
                self._on_audio_metrics(frame, playback_delay_s)
            except Exception as exc:
                logger.debug("Audio metrics callback error: %s", exc)
        if self._on_audio_level is not None:
            mic_lvl = frame.rms if frame.source == "mic" else 0.0
            play_lvl = frame.rms if frame.source == "tts" else 0.0
            try:
                self._on_audio_level(mic_lvl, play_lvl, frame.brightness)
            except Exception as exc:
                logger.debug("Audio level callback error: %s", exc)

    def _emit_audio_level(self, mic_lvl: float, playback_lvl: float, brightness: float = 0.0) -> None:
        src = "mic" if mic_lvl > 0.0 else ("tts" if playback_lvl > 0.0 else "idle")
        rms = mic_lvl if mic_lvl > 0.0 else playback_lvl
        self._emit_audio_metrics(
            AudioAnalysisFrame(
                rms=rms,
                peak=rms,
                low=rms * 0.75,
                mid=rms * 0.85,
                high=brightness,
                brightness=brightness,
                speech_activity=1.0 if rms > 0.0 else 0.0,
                source=src,
                profile_key="user" if src == "mic" else self.engine.active_personality.id,
                timestamp=time.monotonic(),
            ),
            0.0,
        )

    def _reset_audio_levels(self) -> None:
        self._last_mic_nonzero = False
        self._mic_analyzer.reset()
        reset_fn = getattr(self.player, "reset_analyzer", None)
        if callable(reset_fn):
            reset_fn()
        self._emit_audio_metrics(
            AudioAnalysisFrame(
                source="idle",
                profile_key=self.engine.active_personality.id,
                timestamp=time.monotonic(),
            ),
            0.0,
        )

    def _handle_playback_metrics(self, frame: AudioAnalysisFrame, stream_latency_s: float = 0.0) -> None:
        if self._on_audio_metrics is None and self._on_audio_level is None:
            return
        if frame.is_silent():
            self._emit_audio_metrics(frame, 0.0)
            return
        if self._state != VoiceState.SPEAKING or self._muted or self._stop_requested:
            return
        now = time.monotonic()
        if (now - self._last_playback_emit_at) < 0.024:
            return
        self._last_playback_emit_at = now
        self._emit_audio_metrics(frame, stream_latency_s)

    def _handle_playback_level(self, level: float, brightness: float) -> None:
        if self._on_audio_level is None and self._on_audio_metrics is None:
            return
        if level <= 0.0:
            self._emit_audio_level(0.0, 0.0, 0.0)
            return
        if self._state != VoiceState.SPEAKING or self._muted or self._stop_requested:
            return
        now = time.monotonic()
        if (now - self._last_playback_emit_at) < 0.024:
            return
        self._last_playback_emit_at = now
        self._emit_audio_level(0.0, level, brightness)

    def _emit_mic_frame_level(
        self,
        frame: np.ndarray,
        *,
        speech_prob: Optional[float] = None,
        in_speech: bool = False,
    ) -> None:
        if (
            (self._on_audio_metrics is None and self._on_audio_level is None)
            or self._muted
            or self._stop_requested
            or self.player.is_playing
            or self._state not in (VoiceState.LISTENING, VoiceState.ACTIVATED)
        ):
            return
        now = time.monotonic()
        if (now - self._last_mic_emit_at) < 0.024:
            return
        metrics = self._mic_analyzer.analyze_frame(
            frame,
            self.settings.voice_sample_rate,
            source="mic",
            profile_key="user",
            vad_prob=speech_prob,
            in_speech=in_speech,
            now=now,
        )
        if metrics.is_silent():
            if self._last_mic_nonzero:
                self._last_mic_nonzero = False
                self._last_mic_emit_at = now
                self._emit_audio_metrics(metrics, 0.0)
            return
        self._last_mic_nonzero = True
        self._last_mic_emit_at = now
        self._emit_audio_metrics(metrics, 0.0)

    def _set_state(self, state: VoiceState, detail: str = "") -> None:
        prev = self._state
        self._state = state
        if prev in (VoiceState.LISTENING, VoiceState.SPEAKING) and state not in (
            VoiceState.LISTENING,
            VoiceState.SPEAKING,
        ):
            self._reset_audio_levels()
        if self._on_state_change is not None:
            try:
                self._on_state_change(state, detail)
            except Exception as exc:
                logger.debug("State callback error: %s", exc)

    def _emit_transcript(self, role: str, text: str) -> None:
        if self._on_transcript is not None:
            try:
                self._on_transcript(role, text)
            except Exception as exc:
                logger.debug("Transcript callback error: %s", exc)

    def request_stop(self) -> None:
        """Stop the voice loop and any active playback."""
        self._stop_requested = True
        self.player.stop()
        self._reset_audio_levels()

    def interrupt_speaking(self) -> None:
        """Interrupt the current task or spoken response and return to listening."""
        logger.info("Interruption requested.")
        self._turn_interrupted = True
        self.player.stop()
        self._reset_audio_levels()

    async def _watch_shift_interrupt(self) -> None:
        """Watch for a Shift-key rising edge during THINKING or SPEAKING."""
        if not self.settings.enable_shift_interrupt:
            while not self._stop_requested and not self._turn_interrupted and not self.player._stop_event.is_set():
                await asyncio.sleep(0.12)
                if self.settings.enable_shift_interrupt:
                    break
            if not self.settings.enable_shift_interrupt:
                return
        prev_pressed = _is_shift_key_pressed()
        while not self._stop_requested and not self._turn_interrupted and not self.player._stop_event.is_set():
            await asyncio.sleep(0.03)
            if not self.settings.enable_shift_interrupt:
                continue
            pressed = _is_shift_key_pressed()
            if pressed and not prev_pressed:
                if self._state in (VoiceState.THINKING, VoiceState.SPEAKING):
                    logger.info("Shift key pressed — interrupting current turn.")
                    self._shift_interrupted = True
                    self._turn_interrupted = True
                    self.player.stop()
                    return
            prev_pressed = pressed

    def _sync_personality_to_voice(self, profile: Optional[PersonalityProfile] = None) -> PersonalityProfile:
        resolved = profile or self.engine.active_personality
        pid = resolved.id.lower()
        target_voice = resolved.voice
        target_speed = resolved.speaking_speed
        target_vol = 1.0
        ds = getattr(self.engine, "desktop_settings", None)
        if ds is not None:
            cfg = ds.get()
            target_voice = cfg.voice.friday_voice if pid == "friday" else cfg.voice.jarvis_voice
            target_speed = cfg.voice.friday_speed if pid == "friday" else cfg.voice.jarvis_speed
            target_vol = cfg.voice.friday_volume if pid == "friday" else cfg.voice.jarvis_volume
            if hasattr(self.tts, "configure_speech_options"):
                self.tts.configure_speech_options(
                    tts_engine=cfg.voice.tts_engine,
                    performance_mode=cfg.voice.performance_mode,
                    expression_intensity=cfg.voice.expression_intensity,
                    natural_expressions=cfg.voice.natural_expressions,
                    auto_language_detection=cfg.voice.auto_language_detection,
                )
        from jarvis.voice.tts import resolve_kokoro_lang, resolve_macos_fallback_voice

        target_lang = resolve_kokoro_lang(resolved.language, target_voice)
        target_fb = resolve_macos_fallback_voice(target_voice, resolved.macos_fallback_voice)
        if hasattr(self.tts, "voice_override"):
            self.tts.voice_override = None
        try:
            self.tts.configure_voice(
                voice=target_voice,
                language=target_lang,
                speaking_speed=target_speed,
                personality_id=resolved.id,
            )
        except TypeError:
            self.tts.configure_voice(
                voice=target_voice,
                language=target_lang,
                speaking_speed=target_speed,
            )
        self.tts.macos_fallback_voice = target_fb
        if hasattr(self.tts, "set_output_volume"):
            self.tts.set_output_volume(target_vol)
        self.stt.language = "en" if resolved.language.startswith("en") else resolved.language
        if hasattr(self.player, "profile_key"):
            self.player.profile_key = resolved.id
        return resolved

    async def warmup(self, load_kws: bool = False) -> None:
        """Preload Whisper.cpp, TTS, and optionally Sherpa-ONNX KWS (no-op when already warm)."""
        need_stt = not self.stt.is_loaded
        need_kws = load_kws and not self.wake_detector.is_available
        if need_stt or need_kws:
            self._set_state(VoiceState.IDLE, "Loading local speech models...")
        if need_stt:
            await asyncio.to_thread(self.stt.load)
        _ = self.tts.backend_name
        if need_kws:
            enabled = self.engine.personalities.list_personalities(include_disabled=False)
            await asyncio.to_thread(self.wake_detector.load, enabled)
        logger.info(
            "Voice pipeline ready (STT=%s, TTS=%s, VAD=%s, KWS=%s).",
            self.settings.whisper_model,
            self.tts.backend_name,
            self.vad.backend_name,
            self.wake_detector.is_available,
        )

    async def switch_personality(self, personality_id: str) -> PersonalityProfile:
        """Safely cancel ongoing/queued speech and switch to the requested personality."""
        current_id = self.engine.active_personality.id
        target_id = personality_id.strip().lower()
        if current_id == target_id:
            return self.engine.active_personality

        self._switch_generation += 1
        self._turn_interrupted = True
        self.player.stop()
        self._reset_audio_levels()
        self._drain_speech_queues()

        self._set_state(VoiceState.SWITCHING, f"Switching to {personality_id}...")
        profile = await self.engine.switch_personality(personality_id)
        self._sync_personality_to_voice(profile)
        return profile

    def _drain_speech_queues(self) -> None:
        if self._active_audio_queue is not None:
            while not self._active_audio_queue.empty():
                try:
                    self._active_audio_queue.get_nowait()
                except thread_queue.Empty:
                    break
            try:
                self._active_audio_queue.put_nowait(None)
            except thread_queue.Full:
                pass
        if self._active_sentence_queue is not None:
            while not self._active_sentence_queue.empty():
                try:
                    self._active_sentence_queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            try:
                self._active_sentence_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    async def _speak_short(self, text: str) -> None:
        """Speak a short greeting or acknowledgment cleanly, falling back to text if audio output fails."""
        if not text.strip():
            return
        self.player.reset()
        self._set_state(VoiceState.SPEAKING, "Speaking...")
        try:
            t0 = time.perf_counter()
            samples, sr = await asyncio.to_thread(self.tts.synthesize, text)
            self.record_stage_latency("tts_short_ms", (time.perf_counter() - t0) * 1000.0)
            trimmed = trim_silence(samples)
            if trimmed.size > 0:
                self.speaker_verifier.echo_suppressor.push_playback_reference(trimmed, sr)
                await self.player.play(trimmed, sr)
        except Exception as exc:
            logger.warning("Short speech output unavailable (%s); continuing cleanly in text mode.", exc)
        finally:
            self.mic.flush()
            self.vad.reset_states()

    async def _play_standby_cue(self, reason: str) -> None:
        """Emit a visible and optional audible cue when returning to standby or rejecting wake."""
        self._set_state(VoiceState.STANDBY, reason)
        if self.settings.standby_cue_enabled:
            try:
                chime = generate_standby_chime(24000)
                self.player.reset()
                await self.player.play(chime, 24000)
            except Exception as exc:  # pragma: no cover
                logger.debug("Standby cue playback skipped: %s", exc)

    async def _verify_speaker(self, audio: np.ndarray) -> VerificationResult:
        """Run speaker verification + overlap/echo checks off the event loop."""
        start = time.monotonic()
        result = await asyncio.to_thread(self.speaker_verifier.verify, audio, self.settings.voice_sample_rate)
        elapsed_ms = 1000.0 * (time.monotonic() - start)
        self.record_stage_latency("verification_ms", elapsed_ms)
        if self.settings.response_timings:
            logger.info("voice verification_ms=%.1f", elapsed_ms)
        return result

    async def _transcribe(self, audio: np.ndarray) -> str:
        start = time.monotonic()
        result = await asyncio.to_thread(self.stt.transcribe, audio, self.settings.voice_sample_rate)
        elapsed_ms = 1000.0 * (time.monotonic() - start)
        self.record_stage_latency("asr_ms", elapsed_ms)
        if self.settings.response_timings:
            logger.info("voice transcription_ms=%.1f", elapsed_ms)
        return result

    async def capture_utterance(
        self,
        inactivity_timeout: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Listen via VAD until speech starts and ends with configured silence.

        Returns None on inactivity timeout, mute, or stop request.
        """
        chunk_ms = (self.settings.voice_chunk_samples / self.settings.voice_sample_rate) * 1000.0
        pre_speech_len = max(1, int(self.settings.pre_speech_buffer_ms / chunk_ms))
        silence_chunks_needed = max(1, int(self.settings.silence_duration_ms / chunk_ms))
        min_speech_chunks = max(1, int(self.settings.min_speech_duration_ms / chunk_ms))
        max_chunks = max(1, int((self.settings.max_utterance_seconds * 1000.0) / chunk_ms))
        echo_guard_s = self.settings.post_speech_echo_guard_ms / 1000.0

        pre_buffer: collections.deque = collections.deque(maxlen=pre_speech_len)
        speech_frames: list[np.ndarray] = []
        in_speech = False
        speech_chunk_count = 0
        silence_chunk_count = 0
        last_activity = time.monotonic()

        self.vad.reset_states()
        self.mic.flush()
        self._set_state(VoiceState.LISTENING, "Listening...")

        while not self._stop_requested and not self._muted:
            try:
                frame = await self.mic.read_frame(timeout=0.25)
            except AudioDeviceError as exc:
                await self._recover_microphone(exc)
                continue
            if frame is None:
                if (
                    not in_speech
                    and inactivity_timeout is not None
                    and (time.monotonic() - last_activity) >= inactivity_timeout
                ):
                    return None
                continue

            if self.player.is_playing or (time.monotonic() - self.player.last_stopped_at) < echo_guard_s:
                continue

            if hasattr(self.vad, "speech_probability") and callable(getattr(self.vad, "speech_probability")):
                speech_prob = float(self.vad.speech_probability(frame))
                is_speech = speech_prob >= self.settings.vad_threshold
            else:
                is_speech = bool(self.vad.is_speech(frame, threshold=self.settings.vad_threshold))
                speech_prob = 1.0 if is_speech else 0.0

            self._emit_mic_frame_level(frame, speech_prob=speech_prob, in_speech=in_speech)

            if not in_speech:
                pre_buffer.append(frame)
                if is_speech:
                    in_speech = True
                    speech_frames.extend(pre_buffer)
                    speech_chunk_count = 1
                    silence_chunk_count = 0
                    last_activity = time.monotonic()
                elif (
                    inactivity_timeout is not None
                    and (time.monotonic() - last_activity) >= inactivity_timeout
                ):
                    return None
            else:
                speech_frames.append(frame)
                if is_speech:
                    speech_chunk_count += 1
                    silence_chunk_count = 0
                    last_activity = time.monotonic()
                else:
                    silence_chunk_count += 1

                if silence_chunk_count >= silence_chunks_needed or len(speech_frames) >= max_chunks:
                    if speech_chunk_count < min_speech_chunks:
                        in_speech = False
                        speech_frames.clear()
                        pre_buffer.clear()
                        speech_chunk_count = 0
                        silence_chunk_count = 0
                        self.vad.reset_states()
                        continue
                    return np.concatenate(speech_frames).astype(np.float32)

        return None

    async def _monitor_interruption(self) -> None:
        """Watch microphone during playback for intentional user barge-in or wake-word switch."""
        if not self.settings.allow_interruption:
            return

        consecutive = 0
        empty_frame_timeouts = 0
        barge_frames: list[np.ndarray] = []
        needed = self.settings.interruption_consecutive_frames
        vad_thresh = self.settings.interruption_vad_threshold
        rms_thresh = self.settings.interruption_rms_threshold
        playback_started_at: Optional[float] = None

        while not self._stop_requested and not self.player._stop_event.is_set():
            frame = await self.mic.read_frame(timeout=0.05)
            if frame is None:
                empty_frame_timeouts += 1
                if empty_frame_timeouts >= 20:  # ~5s with zero audio frames (e.g. Bluetooth HFP stall)
                    empty_frame_timeouts = 0
                    await self._recover_microphone()
                continue
            empty_frame_timeouts = 0
            if not self.player.is_playing:
                consecutive = 0
                barge_frames.clear()
                playback_started_at = None
                continue
            if playback_started_at is None:
                playback_started_at = time.monotonic()
            if (time.monotonic() - playback_started_at) < 0.30:
                continue

            rms = float(np.sqrt(np.mean(frame * frame)))
            if rms < rms_thresh:
                consecutive = max(0, consecutive - 1)
                if consecutive == 0:
                    barge_frames.clear()
                continue
            prob = self.vad.speech_probability(frame)
            if prob >= vad_thresh:
                consecutive += 1
                barge_frames.append(frame)
                if consecutive >= needed:
                    # Verify speaker identity before allowing voice barge-in if owner is enrolled
                    if self.speaker_verifier.is_enrolled and not self.speaker_verifier.guest_mode:
                        # Ensure at least ~0.35s for reliable speaker embedding
                        while len(barge_frames) < 12 and self.player.is_playing:
                            extra = await self.mic.read_frame(timeout=0.05)
                            if extra is not None:
                                barge_frames.append(extra)
                        ver = await self._verify_speaker(np.concatenate(barge_frames).astype(np.float32))
                        if not ver.authorized:
                            logger.info("Ignored non-owner barge-in (%s, score=%.2f).", ver.reason, ver.score)
                            consecutive = 0
                            barge_frames.clear()
                            continue
                    logger.info(
                        "Verified owner interruption detected (barge-in: vad=%.2f, rms=%.4f).",
                        prob,
                        rms,
                    )
                    self.player.stop()
                    return
            else:
                consecutive = max(0, consecutive - 1)
                if consecutive == 0:
                    barge_frames.clear()

    def _greeting_key(self, sentence: str) -> tuple:
        profile = self.engine.active_personality
        # The desktop build can override profile settings independently of the registry.
        desktop = getattr(self.engine, "desktop_settings", None)
        if desktop is not None:
            prefs = desktop.get().voice
            prefix = "friday" if profile.id.lower() == "friday" else "jarvis"
            voice = getattr(prefs, f"{prefix}_voice")
            speed = getattr(prefs, f"{prefix}_speed")
            volume = getattr(prefs, f"{prefix}_volume")
            engine_mode = getattr(prefs, "tts_engine", "auto")
            perf_mode = getattr(prefs, "performance_mode", "balanced")
            expr_int = getattr(prefs, "expression_intensity", 0.55)
            auto_lang = getattr(prefs, "auto_language_detection", True)
        else:
            voice, speed, volume = profile.voice, profile.speaking_speed, 1.0
            engine_mode = getattr(self.tts, "tts_engine", "auto")
            perf_mode = getattr(self.tts, "performance_mode", "balanced")
            expr_int = getattr(self.tts, "expression_intensity", 0.55)
            auto_lang = getattr(self.tts, "auto_language_detection", True)
        return (
            profile.id,
            engine_mode,
            perf_mode,
            voice,
            profile.language,
            speed,
            volume,
            expr_int,
            auto_lang,
            profile.macos_fallback_voice,
            self.settings.kokoro_voice_override,
            sentence,
        )

    async def _synthesize_sentence(
        self, sentence: str, local_greeting: bool,
    ) -> Tuple[np.ndarray, int]:
        # Only cache deterministic assistant greetings, never conversational or microphone audio.
        if not local_greeting:
            return await asyncio.to_thread(self.tts.synthesize, sentence)
        key = self._greeting_key(sentence)
        if key in self._greetings:
            self._greetings.move_to_end(key)
            return self._greetings[key]
        generation = self._switch_generation
        samples, rate = await asyncio.to_thread(self.tts.synthesize, sentence)
        if (generation == self._switch_generation and key == self._greeting_key(sentence)
                and 0 < samples.size <= rate * 5):
            self._greetings[key] = (samples, rate)
            if len(self._greetings) > 8:
                self._greetings.popitem(last=False)
        return samples, rate

    async def respond_and_speak(self, transcript: str, session_id: str) -> str:
        """Stream LLM response into sentence-level TTS with playback-synced text display."""
        profile = self._sync_personality_to_voice()
        turn_gen = self._switch_generation
        self.player.reset()
        self._turn_interrupted = False
        self._shift_interrupted = False
        self._set_state(VoiceState.THINKING, f"{profile.assistant_name} thinking...")

        turn_msg_id = f"voice-{uuid.uuid4().hex[:12]}"
        reasoning_filter = ReasoningFilter()
        sentence_chunker = SentenceChunker(min_chars=40)
        sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        audio_queue: thread_queue.Queue[Any] = thread_queue.Queue(maxsize=8)
        self._active_sentence_queue = sentence_queue
        self._active_audio_queue = audio_queue
        started = time.monotonic()
        local_greeting = False
        full_visible_reply: list[str] = []
        spoken_displayed: list[str] = []
        turn_sources: list[dict] = []
        first_audio_ready = asyncio.Event()
        interrupted = False

        def _on_playback_chunk_progress(meta: Any, frac: float) -> None:
            if not isinstance(meta, dict) or self._on_stream_chunk is None:
                return
            if self._stop_requested or self._turn_interrupted or self._switch_generation != turn_gen:
                return
            tokens = meta.get("tokens") or []
            if not tokens:
                return
            total = len(tokens)
            emitted = int(meta.get("emitted", 0))
            if emitted >= total:
                return
            target = total if frac >= 0.99 else min(total, max(1, int(math.ceil(frac * total))))
            if target <= emitted:
                return
            piece = "".join(tokens[emitted:target])
            if emitted == 0 and int(meta.get("idx", 0)) > 0:
                piece = f" {piece}"
            meta["emitted"] = target
            if piece:
                spoken_displayed.append(piece)
                try:
                    self._on_stream_chunk(turn_msg_id, profile.assistant_name, piece)
                except Exception as exc:
                    logger.debug("Voice stream chunk callback error: %s", exc)

        async def _producer() -> None:
            nonlocal local_greeting
            try:
                async for event in self.engine.chat_stream(
                    user_message=transcript,
                    session_id=session_id,
                    on_tool_status=lambda msg: self._set_state(VoiceState.THINKING, msg),
                    modality="voice",
                ):
                    if self._stop_requested or self._turn_interrupted or self.player._stop_event.is_set():
                        break
                    if event.content:
                        visible = reasoning_filter.feed(event.content)
                        if visible:
                            if not full_visible_reply:
                                local_greeting = getattr(event, "model", None) == LOCAL_GREETING
                                if self.settings.response_timings:
                                    logger.info("voice first_text_ms=%.1f local_greeting=%s",
                                                1000 * (time.monotonic() - started), local_greeting)
                            full_visible_reply.append(visible)
                            for sentence in sentence_chunker.feed(visible):
                                await sentence_queue.put(sentence)
                    if event.done:
                        tail_visible = reasoning_filter.flush()
                        if tail_visible:
                            full_visible_reply.append(tail_visible)
                            for sentence in sentence_chunker.feed(tail_visible):
                                await sentence_queue.put(sentence)
                        rem = sentence_chunker.flush()
                        if rem:
                            await sentence_queue.put(rem)
                        ev_sources = getattr(event, "sources", None)
                        if ev_sources:
                            turn_sources.extend(ev_sources)
            finally:
                await sentence_queue.put(None)

        async def _synthesizer() -> None:
            first_sentence = True
            chunk_idx = 0
            try:
                while True:
                    sentence = await sentence_queue.get()
                    if sentence is None or self._stop_requested or self.player._stop_event.is_set():
                        break

                    synth_started = time.monotonic()
                    spoken_sentence = sentence
                    if hasattr(self.tts, "maybe_build_spoken_text"):
                        spoken_sentence = self.tts.maybe_build_spoken_text(
                            sentence,
                            is_first_sentence=first_sentence,
                            is_local_greeting=local_greeting,
                        )
                    try:
                        samples, sr = await self._synthesize_sentence(spoken_sentence, local_greeting)
                    except Exception as exc:
                        logger.warning("TTS synthesis failed (%s); preserving text reply without crashing.", exc)
                        first_audio_ready.set()
                        continue
                    trimmed = trim_silence(samples)
                    if trimmed.size == 0:
                        continue
                    self.speaker_verifier.echo_suppressor.push_playback_reference(trimmed, sr)

                    if first_sentence:
                        now = time.monotonic()
                        self.record_stage_latency("tts_first_sentence_ms", 1000.0 * (now - synth_started))
                        if self.settings.response_timings:
                            logger.info("voice first_tts_ms=%.1f audio_ready_ms=%.1f",
                                        1000 * (now - synth_started), 1000 * (now - started))
                        first_audio_ready.set()
                        self._set_state(VoiceState.SPEAKING, f"{profile.assistant_name} speaking...")
                        first_sentence = False

                    chunk_meta = {
                        "idx": chunk_idx,
                        "tokens": re.findall(r"\S+\s*", sentence),
                        "emitted": 0,
                    }
                    chunk_idx += 1

                    while not self._stop_requested and not self.player._stop_event.is_set():
                        try:
                            audio_queue.put((trimmed, sr, chunk_meta), timeout=0.05)
                            break
                        except thread_queue.Full:
                            await asyncio.sleep(0.02)
            finally:
                first_audio_ready.set()
                while True:
                    try:
                        audio_queue.put(None, timeout=0.05)
                        break
                    except thread_queue.Full:
                        try:
                            audio_queue.get_nowait()
                        except thread_queue.Empty:
                            pass

        async def _consumer() -> None:
            nonlocal interrupted
            self.mic.flush()
            self.vad.reset_states()
            monitor_task = asyncio.create_task(self._monitor_interruption())
            try:
                completed = await self.player.play_stream(
                    audio_queue,
                    on_chunk_progress=_on_playback_chunk_progress,
                )
                if not completed:
                    interrupted = True
            except Exception as exc:
                logger.warning("Audio output playback failed (%s); falling back to text-only reply.", exc)
                interrupted = False
            finally:
                if not monitor_task.done():
                    monitor_task.cancel()
                    try:
                        await monitor_task
                    except asyncio.CancelledError:
                        pass

        producer_task = asyncio.create_task(_producer())
        synth_task = asyncio.create_task(_synthesizer())
        shift_task = asyncio.create_task(self._watch_shift_interrupt())

        # Play a soft conversational thinking cue ONLY if first audio takes >220ms (preserves instant greetings).
        if getattr(self.tts, "natural_expressions", True):
            try:
                await asyncio.wait_for(first_audio_ready.wait(), timeout=0.22)
            except asyncio.TimeoutError:
                if not self._stop_requested and not self._turn_interrupted and not local_greeting:
                    try:
                        ack = generate_thinking_ack_tone(24000, profile.id)
                        await self.player.play(ack, 24000)
                        if self._turn_interrupted or self._stop_requested:
                            interrupted = True
                    except Exception:
                        pass

        consumer_task = asyncio.create_task(_consumer())

        # Wait for either playback completion or a Shift-key interruption during thinking/speaking
        done, _ = await asyncio.wait(
            [consumer_task, shift_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        if shift_task in done and self._turn_interrupted:
            interrupted = True
            self.player.stop()
            if not consumer_task.done():
                consumer_task.cancel()
        elif not shift_task.done():
            shift_task.cancel()

        await asyncio.gather(consumer_task, shift_task, return_exceptions=True)

        if interrupted or self._turn_interrupted:
            interrupted = True
            if not producer_task.done():
                producer_task.cancel()
            if not synth_task.done():
                synth_task.cancel()
        await asyncio.gather(producer_task, synth_task, return_exceptions=True)
        if self._active_sentence_queue is sentence_queue:
            self._active_sentence_queue = None
        if self._active_audio_queue is audio_queue:
            self._active_audio_queue = None
        self.mic.flush()

        # Re-read active profile in case engine switched mid-turn; suppress stale transcripts after switch
        active_name = self.engine.active_personality.assistant_name
        reply_text = "".join(full_visible_reply).strip()
        spoken_text = "".join(spoken_displayed).strip()
        if self._switch_generation == turn_gen:
            if self._on_stream_done is not None:
                final_out = spoken_text if interrupted else (reply_text or spoken_text)
                if final_out:
                    try:
                        self._on_stream_done(
                            turn_msg_id,
                            active_name,
                            final_out,
                            bool(interrupted),
                            turn_sources,
                        )
                    except TypeError:
                        self._on_stream_done(turn_msg_id, active_name, final_out, bool(interrupted))
            elif reply_text:
                self._emit_transcript(active_name, reply_text)

        if (
            self._shift_interrupted
            and not self._stop_requested
            and not self._muted
            and self._switch_generation == turn_gen
        ):
            self._set_state(VoiceState.LISTENING, "Listening...")
        return reply_text

    def _detect_inline_personality_switch(
        self,
        transcript: str,
    ) -> Optional[Tuple[PersonalityProfile, str]]:
        """Check if a spoken transcript starts with a switch/wake command or mid-sentence wake phrase."""
        match = detect_personality_switch(
            transcript,
            self.engine.personalities.list_personalities(include_disabled=False),
            allow_mid_sentence_wake=True,
        )
        if match is None:
            return None
        return match.profile, match.remainder

    async def _wait_for_wake_word(self) -> Optional[WakeWordMatch]:
        """Low-CPU standby loop: Sherpa-ONNX KWS primary + VAD-gated short-burst check."""
        echo_guard_s = self.settings.post_speech_echo_guard_ms / 1000.0
        chunk_ms = (self.settings.voice_chunk_samples / self.settings.voice_sample_rate) * 1000.0
        pre_buf: collections.deque = collections.deque(maxlen=max(1, int(300 / chunk_ms)))
        wake_ring_buf: collections.deque = collections.deque(maxlen=max(1, int(1500 / chunk_ms)))
        silence_needed = max(1, int(450 / chunk_ms))
        min_speech_chunks = max(1, int(250 / chunk_ms))
        max_burst_chunks = max(1, int(3000 / chunk_ms))

        speech_frames: list[np.ndarray] = []
        in_speech = False
        speech_count = 0
        silence_count = 0
        empty_frame_timeouts = 0

        self.wake_detector.reset()
        self.vad.reset_states()
        self.mic.flush()

        if self._muted:
            self._set_state(VoiceState.MUTED, "Microphone muted")
        else:
            self._set_state(VoiceState.STANDBY, "Standby (listening for wake phrase)...")

        while not self._stop_requested:
            if self._muted:
                if self._state != VoiceState.MUTED:
                    self._set_state(VoiceState.MUTED, "Microphone muted")
                await asyncio.sleep(0.1)
                continue

            if self._state == VoiceState.MUTED:
                self._set_state(VoiceState.STANDBY, "Standby (listening for wake phrase)...")

            try:
                frame = await self.mic.read_frame(timeout=0.25)
            except AudioDeviceError as exc:
                await self._recover_microphone(exc)
                continue

            if frame is None:
                empty_frame_timeouts += 1
                if empty_frame_timeouts >= 20:  # ~5s with zero audio frames (e.g. Bluetooth HFP stall)
                    empty_frame_timeouts = 0
                    await self._recover_microphone()
                continue
            empty_frame_timeouts = 0

            if self.player.is_playing or (time.monotonic() - self.player.last_stopped_at) < echo_guard_s:
                continue

            wake_ring_buf.append(frame)

            # 1. Primary: instant streaming Sherpa-ONNX KWS
            match = self.wake_detector.process_frame(frame, self.settings.voice_sample_rate)
            if match is not None:
                speech_frames.clear()
                if len(wake_ring_buf) >= 10:
                    wake_audio = np.concatenate(list(wake_ring_buf)).astype(np.float32)
                    ver = await self._verify_speaker(wake_audio)
                    if not ver.authorized:
                        logger.info(
                            "Rejected unauthorized wake phrase '%s' (%s, score=%.2f).",
                            match.wake_phrase,
                            ver.reason,
                            ver.score,
                        )
                        await self._play_standby_cue(
                            f"Wake phrase ignored ({ver.reason}); say wake phrase clearly."
                        )
                        self.wake_detector.reset()
                        wake_ring_buf.clear()
                        continue
                return match

            # 2. Secondary: VAD-gated short speech burst confirmation (runs only after a brief utterance)
            is_speech = self.vad.is_speech(frame, threshold=self.settings.vad_threshold)
            if not in_speech:
                pre_buf.append(frame)
                if is_speech:
                    in_speech = True
                    speech_frames.extend(pre_buf)
                    speech_count = 1
                    silence_count = 0
            else:
                speech_frames.append(frame)
                if is_speech:
                    speech_count += 1
                    silence_count = 0
                else:
                    silence_count += 1

                if silence_count >= silence_needed or len(speech_frames) >= max_burst_chunks:
                    if speech_count >= min_speech_chunks:
                        burst = np.concatenate(speech_frames).astype(np.float32)
                        speech_frames.clear()
                        in_speech = False
                        self.vad.reset_states()

                        ver = await self._verify_speaker(burst)
                        if not ver.authorized:
                            logger.info(
                                "Ignored unauthorized standby speech (%s, score=%.2f).",
                                ver.reason,
                                ver.score,
                            )
                            continue

                        transcript = await self._transcribe(burst)
                        if transcript:
                            inline = self._detect_inline_personality_switch(transcript)
                            if inline is not None:
                                profile, remainder = inline
                                return WakeWordMatch(
                                    personality_id=profile.id,
                                    wake_phrase=profile.wake_phrase,
                                    keyword=transcript,
                                    timestamp=time.monotonic(),
                                    pre_captured_command=remainder,
                                )
                    else:
                        speech_frames.clear()
                        in_speech = False
                        self.vad.reset_states()

        return None

    async def _recover_microphone(self, error: Optional[Exception] = None) -> None:
        """Bounded recovery for transient device drops; exits cleanly when device/permission stays unavailable."""
        if isinstance(error, MicrophonePermissionError):
            self._set_state(VoiceState.ERROR, str(error))
            raise error

        self._set_state(VoiceState.ERROR, "Audio device interrupted; attempting recovery...")
        await self.mic.stop()
        last_exc: Optional[Exception] = error
        for attempt, delay_s in enumerate((0.25, 0.5, 1.0), start=1):
            if self._stop_requested:
                return
            await asyncio.sleep(delay_s)
            try:
                await self.mic.start()
                notice = getattr(self.mic, "last_selection_notice", None)
                self._set_state(VoiceState.STANDBY, notice or "Audio recovered; standby active.")
                return
            except MicrophonePermissionError as exc:
                self._set_state(VoiceState.ERROR, str(exc))
                raise
            except (MicrophoneDisconnectedError, AudioDeviceError) as exc:
                last_exc = exc
                logger.warning("Mic recovery attempt %d/3 failed: %s", attempt, exc)

        msg = str(last_exc) if last_exc else "Microphone disconnected or unavailable."
        self._set_state(VoiceState.ERROR, msg)
        raise MicrophoneDisconnectedError(msg)

    async def shutdown_resources(self) -> None:
        """Release microphone, playback, wake detector, and TTS memory when voice mode is disabled."""
        self._stop_requested = True
        await self.mic.stop()
        self.player.stop()
        self._reset_audio_levels()
        try:
            self.wake_detector.close()
        except Exception:
            pass
        release_fn = getattr(self.tts, "release_memory", None)
        if callable(release_fn):
            try:
                release_fn()
            except Exception:
                pass

    def _ensure_voice_session_context(self, session) -> None:
        if "system_context" not in session.metadata:
            session.metadata["system_context"] = (
                "Voice mode is active: respond in natural, flowing spoken prose. "
                "Do not use markdown headings (###), horizontal rules (---), emojis, "
                "backticks, or bullet symbols."
            )

    async def run_loop(self, session_id: Optional[str] = None) -> None:
        """Run Phase 2 continuous voice conversation loop (no wake word required)."""
        self._stop_requested = False
        session = await self.engine.sessions.get_or_create_session(session_id)
        self._ensure_voice_session_context(session)

        try:
            await self.warmup(load_kws=False)
            await self.mic.start()

            while not self._stop_requested:
                audio = await self.capture_utterance()
                if audio is None or self._stop_requested:
                    break

                ver = await self._verify_speaker(audio)
                if not ver.authorized:
                    logger.info(
                        "Rejected unauthorized speech (%s, score=%.2f).",
                        ver.reason,
                        ver.score,
                    )
                    continue

                self._set_state(VoiceState.THINKING, "Transcribing...")
                transcript = await self._transcribe(audio)
                if not transcript:
                    continue

                self._emit_transcript("You", transcript)
                norm = _normalize_command(transcript)
                if any(p in norm for p in EXIT_VOICE_PHRASES):
                    addr = self.engine.active_personality.address_user_as
                    await self._speak_short(f"Returning to text chat, {addr}.")
                    self.request_stop()
                    break
                await self.respond_and_speak(transcript, session.session_id)

        except AudioDeviceError as exc:
            self._set_state(VoiceState.ERROR, str(exc))
            raise
        except Exception as exc:
            self._set_state(VoiceState.ERROR, str(exc))
            raise
        finally:
            await self.mic.stop()
            self.player.stop()
            if self._state != VoiceState.ERROR:
                self._set_state(VoiceState.IDLE, "Stopped" if self._stop_requested else "Idle")

    async def run_wake_word_loop(self, session_id: Optional[str] = None) -> None:
        """Run Phase 3 always-ready standby loop with multi-personality wake-word activation."""
        self._stop_requested = False
        session = await self.engine.sessions.get_or_create_session(session_id)
        self._ensure_voice_session_context(session)

        def _current_session_id() -> str:
            if self._session_id_resolver is not None:
                try:
                    resolved_sid = self._session_id_resolver()
                    if resolved_sid:
                        return resolved_sid
                except Exception:
                    pass
            return session.session_id

        try:
            if not self.stt.is_loaded or not self.wake_detector.is_available:
                await self.warmup(load_kws=True)
            if not self._hands_free_mode and not self._muted:
                self._set_state(VoiceState.STANDBY, "Standby (listening for wake phrase)...")
            await self.mic.start()

            while not self._stop_requested:
                if self._hands_free_mode:
                    immediate_audio = None
                else:
                    match = await self._wait_for_wake_word()
                    if match is None or self._stop_requested:
                        break

                    current = self.engine.active_personality
                    if match.personality_id != current.id:
                        profile = await self.switch_personality(match.personality_id)
                    else:
                        profile = current

                    self._set_state(
                        VoiceState.ACTIVATED,
                        f"{profile.assistant_name} activated ({profile.wake_phrase})",
                    )

                    if self.settings.play_activation_chime:
                        chime = generate_activation_chime(is_secondary=(profile.id != "jarvis"))
                        self.player.reset()
                        await self.player.play(chime, 24000)

                    if match.pre_captured_command:
                        self._emit_transcript("You", match.pre_captured_command)
                        await self.respond_and_speak(match.pre_captured_command, _current_session_id())
                        immediate_audio = None
                    else:
                        # Check briefly (~0.65s) if the user is already speaking an immediate command
                        immediate_audio = await self.capture_utterance(inactivity_timeout=0.65)
                        if immediate_audio is None and not self._stop_requested and not self._muted:
                            if self.settings.speak_wake_greeting:
                                await self._speak_short(profile.greeting)

                # Continuous follow-up conversation until inactivity timeout, sleep command, or hands-free off
                pending_audio = immediate_audio
                while not self._stop_requested and not self._muted:
                    timeout_s = None if self._hands_free_mode else self.settings.standby_timeout_seconds
                    audio = (
                        pending_audio
                        if pending_audio is not None
                        else await self.capture_utterance(inactivity_timeout=timeout_s)
                    )
                    pending_audio = None

                    if audio is None:
                        logger.info("Inactivity timeout reached; returning to standby.")
                        if not self._stop_requested and not self._muted:
                            await self._play_standby_cue(
                                "Inactivity timeout — returning to standby (say wake phrase to resume)."
                            )
                        break

                    ver = await self._verify_speaker(audio)
                    if not ver.authorized:
                        logger.info(
                            "Rejected unverified command/follow-up (%s, score=%.2f).",
                            ver.reason,
                            ver.score,
                        )
                        if ver.overlap_detected or ver.is_uncertain:
                            active_p = self.engine.active_personality
                            await self._speak_short(
                                f"Sorry {active_p.address_user_as}, could you repeat that clearly?"
                            )
                        continue

                    self._set_state(VoiceState.THINKING, "Transcribing...")
                    transcript = await self._transcribe(audio)
                    if not transcript:
                        continue

                    self._emit_transcript("You", transcript)
                    norm = _normalize_command(transcript)

                    if _matches_control_phrase(norm, SLEEP_PHRASES):
                        self.set_hands_free(False)
                        active_p = self.engine.active_personality
                        await self._speak_short(f"Standing by, {active_p.address_user_as}.")
                        break

                    if any(p in norm for p in EXIT_VOICE_PHRASES):
                        self.set_hands_free(False)
                        addr = self.engine.active_personality.address_user_as
                        await self._speak_short(f"Returning to text chat, {addr}.")
                        self.request_stop()
                        break

                    if _matches_control_phrase(norm, HANDS_FREE_ON_PHRASES):
                        self.set_hands_free(True)
                        addr = self.engine.active_personality.address_user_as
                        await self._speak_short(f"Hands-free mode enabled, {addr}. I will stay listening.")
                        continue

                    if _matches_control_phrase(norm, HANDS_FREE_OFF_PHRASES):
                        self.set_hands_free(False)
                        addr = self.engine.active_personality.address_user_as
                        await self._speak_short(f"Wake-word mode enabled, {addr}.")
                        continue

                    if any(p in norm for p in CAMERA_OFF_PHRASES):
                        self.engine.camera.stop()
                        addr = self.engine.active_personality.address_user_as
                        await self._speak_short(f"Camera turned off, {addr}.")
                        continue

                    if any(p in norm for p in CAMERA_ON_PHRASES):
                        addr = self.engine.active_personality.address_user_as
                        try:
                            if not self.engine.camera.is_active:
                                self.engine.camera.start()
                            if any(q in norm for q in CAMERA_QUERY_PHRASES) or any(
                                q in norm
                                for q in ("tell me", "analyze", "describe", "seeing", "holding", "read", "wearing")
                            ):
                                self._set_state(VoiceState.THINKING, "Analyzing camera frame...")
                                frame_path = await self.engine.camera.capture_frame()
                                try:
                                    obs = await self.engine.vision.analyze_image(frame_path, prompt=transcript)
                                finally:
                                    try:
                                        from pathlib import Path as _Path

                                        _Path(frame_path).unlink(missing_ok=True)
                                    except OSError:
                                        pass
                                self._emit_transcript(self.engine.active_personality.assistant_name, obs.summary)
                                await self._speak_short(obs.summary[:500])
                            else:
                                await self._speak_short(f"Camera enabled, {addr}.")
                        except Exception as exc:
                            await self._speak_short(f"Unable to start camera, {addr}: {exc}")
                        continue

                    if any(p in norm for p in CAMERA_QUERY_PHRASES):
                        addr = self.engine.active_personality.address_user_as
                        was_active = self.engine.camera.is_active
                        try:
                            if not was_active:
                                self.engine.camera.start()
                            self._set_state(VoiceState.THINKING, "Analyzing camera frame...")
                            frame_path = await self.engine.camera.capture_frame()
                            try:
                                obs = await self.engine.vision.analyze_image(frame_path, prompt=transcript)
                            finally:
                                try:
                                    from pathlib import Path as _Path

                                    _Path(frame_path).unlink(missing_ok=True)
                                except OSError:
                                    pass
                            self._emit_transcript(self.engine.active_personality.assistant_name, obs.summary)
                            await self._speak_short(obs.summary[:500])
                        except Exception as exc:
                            await self._speak_short(f"Unable to inspect camera, {addr}: {exc}")
                        finally:
                            if not was_active and self.engine.camera.is_active:
                                self.engine.camera.stop()
                        continue

                    if any(p in norm for p in SCREEN_VISION_PHRASES):
                        self._set_state(VoiceState.THINKING, "Inspecting screen...")
                        obs = await self.engine.vision.observe_screen(prompt=transcript)
                        self._emit_transcript(self.engine.active_personality.assistant_name, obs.summary)
                        await self._speak_short(obs.summary[:500])
                        continue

                    if _matches_control_phrase(norm, GESTURE_ON_PHRASES):
                        self.engine.gesture.set_enabled(True)
                        await self._speak_short(
                            f"Gesture control enabled, {self.engine.active_personality.address_user_as}."
                        )
                        continue

                    if _matches_control_phrase(norm, GESTURE_OFF_PHRASES):
                        self.engine.gesture.set_enabled(False, cursor_enabled=False)
                        await self._speak_short(
                            f"Gesture control disabled, {self.engine.active_personality.address_user_as}."
                        )
                        continue

                    if norm in EMERGENCY_STOP_PHRASES:
                        self.engine.tools.emergency_stop.trigger("Voice emergency stop")
                        self.player.stop()
                        active_p = self.engine.active_personality
                        await self._speak_short(f"Emergency stop engaged, {active_p.address_user_as}.")
                        break

                    if norm in CANCEL_TASK_PHRASES or norm in STOP_SPEAKING_PHRASES:
                        self.player.stop()
                        if norm in CANCEL_TASK_PHRASES:
                            active_task = await self.engine.agent.get_active_task(session_id=session.session_id)
                            if active_task is not None:
                                await self.engine.agent.cancel_task(active_task.task_id)
                                await self._speak_short(f"Task cancelled, {self.engine.active_personality.address_user_as}.")
                        continue

                    if norm in TASK_STATUS_PHRASES:
                        active_task = await self.engine.agent.get_active_task(session_id=session.session_id)
                        addr = self.engine.active_personality.address_user_as
                        if active_task is None:
                            await self._speak_short(f"No active multi-step tasks right now, {addr}.")
                        else:
                            pct = int(round(active_task.progress * 100))
                            await self._speak_short(
                                f"Task {active_task.task_id} is {active_task.state.value.lower()} at {pct} percent, {addr}."
                            )
                        continue

                    if norm in PAUSE_TASK_PHRASES:
                        active_task = await self.engine.agent.get_active_task(session_id=session.session_id)
                        addr = self.engine.active_personality.address_user_as
                        if active_task is not None:
                            await self.engine.agent.pause_task(active_task.task_id)
                            await self._speak_short(f"Task paused, {addr}.")
                        else:
                            await self._speak_short(f"No active task to pause, {addr}.")
                        continue

                    if norm in RESUME_TASK_PHRASES:
                        active_task = await self.engine.agent.get_active_task(session_id=session.session_id)
                        addr = self.engine.active_personality.address_user_as
                        if active_task is not None:
                            resumed = await self.engine.agent.resume_task(
                                active_task.task_id,
                                personality_id=self.engine.active_personality.id,
                            )
                            await self._speak_short(f"Task {resumed.state.value.lower()}, {addr}.")
                        else:
                            await self._speak_short(f"No paused task to resume, {addr}.")
                        continue

                    # Allow switching personalities mid-conversation by saying e.g. "Hey Friday..."
                    inline = self._detect_inline_personality_switch(transcript)
                    if inline is not None:
                        target_profile, remainder = inline
                        if target_profile.id != self.engine.active_personality.id:
                            target_profile = await self.switch_personality(target_profile.id)
                        if not remainder:
                            await self._speak_short(target_profile.greeting)
                            continue
                        transcript = remainder

                    await self.respond_and_speak(transcript, _current_session_id())

        except AudioDeviceError as exc:
            self._set_state(VoiceState.ERROR, str(exc))
            raise
        except Exception as exc:
            self._set_state(VoiceState.ERROR, str(exc))
            raise
        finally:
            await self.mic.stop()
            self.player.stop()
            if not getattr(self, "keep_warm_on_stop", False):
                self.wake_detector.close()
            if self._state != VoiceState.ERROR:
                self._set_state(VoiceState.IDLE, "Stopped" if self._stop_requested else "Idle")
