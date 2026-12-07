"""Unit tests for Phase 2 voice components (filters, chunking, VAD fallback, TTS fallback, API)."""

from pathlib import Path

import asyncio
import httpx
import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.main import create_app
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.states import VoiceState
from jarvis.voice.text_stream import ReasoningFilter, SentenceChunker, clean_for_speech
from jarvis.voice.tts import VoiceSynthesizer, resolve_kokoro_lang, resolve_kokoro_voice
from jarvis.voice.vad import SileroVAD


def test_reasoning_filter_strips_split_think_tags() -> None:
    rf = ReasoningFilter()
    chunks = [
        "Hello ",
        "<thi",
        "nk>internal secret reasoning",
        " more thought</thi",
        "nk>Sir, all systems ",
        "are ready.",
    ]
    visible = "".join(rf.feed(c) for c in chunks) + rf.flush()
    assert visible == "Hello Sir, all systems are ready."
    assert "secret" not in visible
    assert "<think>" not in visible


def test_sentence_chunker_and_markdown_cleaning() -> None:
    chunker = SentenceChunker(min_chars=12)
    out1 = chunker.feed("**Systems** are `online` now. ")
    assert out1 == ["Systems are online now."]

    out2 = chunker.feed("All checks passed! Ready for ")
    assert out2 == ["All checks passed!"]

    tail = chunker.flush()
    assert tail == "Ready for"
    assert clean_for_speech("### Heading\n- **Item one**") == "Heading Item one"
    assert clean_for_speech("---\n### 📌 1. **Data Model**") == "1. Data Model"
    assert clean_for_speech("---") == ""


def test_voice_profile_resolution_and_macos_fallback(tmp_path: Path) -> None:
    assert resolve_kokoro_voice("British male") == "bm_george"
    assert resolve_kokoro_voice("American female") == "af_heart"
    assert resolve_kokoro_voice("bm_daniel") == "bm_daniel"
    assert resolve_kokoro_lang("en", "bm_george") == "en-gb"
    assert resolve_kokoro_lang("en", "af_heart") == "en-us"

    # When Kokoro model files are absent, VoiceSynthesizer falls back to macOS `say`
    tts = VoiceSynthesizer(
        kokoro_model_path=str(tmp_path / "missing.onnx"),
        kokoro_voices_path=str(tmp_path / "missing.bin"),
        speaking_speed=1.1,
    )
    assert tts.backend_name == "macos-say"
    samples, sr = tts.synthesize("Systems online.")
    assert sr == 24000
    assert samples.dtype == np.float32
    assert samples.size > 1000


def test_vad_energy_fallback_when_model_missing(tmp_path: Path) -> None:
    vad = SileroVAD(model_path=str(tmp_path / "missing_vad.onnx"), threshold=0.5)
    assert vad.backend_name == "rms-fallback"

    silence = np.zeros(512, dtype=np.float32)
    loud = np.full(512, 0.2, dtype=np.float32)
    assert vad.is_speech(silence) is False
    assert vad.is_speech(loud) is True


@pytest.mark.asyncio
async def test_voice_status_endpoint() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/voice/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["whisper_model"] == "base.en"
        assert "vad_threshold" in data
        assert "silence_duration_ms" in data
        assert VoiceState.LISTENING.value == "listening"
    await app.state.engine.shutdown()


@pytest.mark.asyncio
async def test_voice_interruption_monitor_stops_playback(tmp_path: Path) -> None:
    """Verify `_monitor_interruption` stays active and triggers `player.stop()` on sustained speech."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        silero_vad_model_path=str(tmp_path / "missing_vad.onnx"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        allow_interruption=True,
        interruption_consecutive_frames=3,
        interruption_vad_threshold=0.5,
        interruption_rms_threshold=0.01,
    )
    app = create_app(settings)
    engine = app.state.engine

    class FakeMic:
        def __init__(self) -> None:
            self.frames = [np.full(512, 0.08, dtype=np.float32) for _ in range(30)]

        async def read_frame(self, timeout: float = 0.1):
            await asyncio.sleep(0.025)
            return self.frames.pop(0) if self.frames else None

        def flush(self) -> None:
            pass

    class FakePlayer:
        def __init__(self) -> None:
            import threading

            self.is_playing = False
            self.last_stopped_at = 0.0
            self._stop_event = threading.Event()

        def stop(self) -> None:
            self._stop_event.set()
            self.is_playing = False

        def reset(self) -> None:
            self._stop_event.clear()

    player = FakePlayer()
    pipeline = VoicePipeline(
        engine=engine,
        settings=settings,
        mic=FakeMic(),
        player=player,
    )

    monitor = asyncio.create_task(pipeline._monitor_interruption())
    # Simulate thread startup delay before `player.is_playing` becomes True
    await asyncio.sleep(0.03)
    assert not monitor.done(), "Monitor exited early before playback started"

    player.is_playing = True
    await asyncio.wait_for(monitor, timeout=1.0)
    assert player._stop_event.is_set() is True

    await engine.shutdown()


@pytest.mark.asyncio
async def test_shift_key_interrupt_triggers_on_rising_edge(tmp_path: Path, monkeypatch) -> None:
    """Verify Shift-key rising edge interrupts THINKING/SPEAKING cleanly."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        silero_vad_model_path=str(tmp_path / "missing_vad.onnx"),
        enable_shift_interrupt=True,
    )
    app = create_app(settings)
    engine = app.state.engine

    import threading

    class DummyPlayer:
        def __init__(self) -> None:
            self.is_playing = True
            self.last_stopped_at = 0.0
            self._stop_event = threading.Event()

        def stop(self) -> None:
            self._stop_event.set()
            self.is_playing = False

        def reset(self) -> None:
            self._stop_event.clear()

    player = DummyPlayer()
    pipeline = VoicePipeline(engine=engine, settings=settings, player=player)
    pipeline._state = VoiceState.THINKING

    states = [False, False, True]
    monkeypatch.setattr(
        "jarvis.voice.pipeline._is_shift_key_pressed",
        lambda: states.pop(0) if states else True,
    )

    await asyncio.wait_for(pipeline._watch_shift_interrupt(), timeout=1.0)
    assert pipeline._turn_interrupted is True
    assert player._stop_event.is_set() is True
    await engine.shutdown()
