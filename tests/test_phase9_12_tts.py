"""Focused Phase 9.12 tests — multi-engine expressive TTS, Hindi/Hinglish routing, caching & settings."""

from __future__ import annotations

import json
import time
from unittest.mock import Mock

import numpy as np
import pytest

from jarvis.api.routes import _collect_tts_engines_safe, _collect_voices_safe
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.preferences import DesktopSettingsStore
from jarvis.voice.expression import (
    ConversationalCueManager,
    build_expression_directive,
    detect_speech_language,
)
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.tts import (
    VoiceSynthesizer,
    resolve_kokoro_lang,
    resolve_qwen_speaker,
)


def test_language_detection_english_hindi_and_hinglish():
    assert detect_speech_language("Good morning, Sir. How can I help you today?") == "en"
    assert detect_speech_language("हाँ, बताइए। मैं आपकी क्या मदद कर सकता हूँ?") == "hi"
    assert detect_speech_language("Sir, आपकी PDF file Downloads folder में मिल गई है।") == "hinglish"
    assert detect_speech_language("Bluetooth chalu karo abhi.") == "hinglish"
    assert detect_speech_language("हाँ बताइए", auto_detect=False, fallback="en") == "en"


def test_expression_directives_and_sparing_cues():
    j_dir = build_expression_directive("All systems are operating normally.", personality_id="jarvis", intensity=0.6)
    f_dir = build_expression_directive("All systems are operating normally!", personality_id="friday", intensity=0.6)
    assert j_dir.style == "calm"
    assert f_dir.style == "friendly"
    assert j_dir.exaggeration < f_dir.exaggeration
    assert "male" in j_dir.qwen_instruct.lower()
    assert "female" in f_dir.qwen_instruct.lower()

    hi_dir = build_expression_directive("हाँ, बताइए। मैं आपकी क्या मदद कर सकता हूँ?", personality_id="jarvis")
    assert hi_dir.language == "hi"
    assert hi_dir.cfg_weight <= 0.35

    cues = ConversationalCueManager(cooldown_seconds=60.0)
    # Must never fire on greetings, short phrases, or errors
    assert cues.maybe_prefix_cue("Good morning, Sir.", "jarvis", True, True, is_local_greeting=True) is None
    assert cues.maybe_prefix_cue("Short reply.", "jarvis", True, True) is None
    assert cues.maybe_prefix_cue("Error occurred while opening Safari on your Mac right now.", "jarvis", True, True) is None
    long_ok = "Your Python traceback points directly to a zero division bug inside the helper module."
    first = cues.maybe_prefix_cue(long_ok, "jarvis", True, True)
    assert first is not None
    # Rate-limited immediately afterward
    assert cues.maybe_prefix_cue(long_ok, "jarvis", True, True) is None


def test_speaker_resolution_and_voice_catalog():
    assert resolve_qwen_speaker("bm_george", "jarvis") == "Ryan"
    assert resolve_qwen_speaker("af_heart", "friday") == "Sohee"
    assert resolve_qwen_speaker("aiden", "jarvis") == "Aiden"
    assert resolve_kokoro_lang("en", "hm_omega") == "hi"
    assert resolve_kokoro_lang("en", "bm_george") == "en-gb"

    voices = _collect_voices_safe(None)
    ids = {v["id"] for v in voices}
    assert {"bm_george", "af_heart", "hm_omega", "hf_alpha", "ryan", "sohee"}.issubset(ids)


def test_provider_selection_routing_and_fallback(tmp_path):
    synth = VoiceSynthesizer(
        qwen3_tts_model_path=str(tmp_path / "missing_qwen"),
        chatterbox_model_path=str(tmp_path / "missing_cb"),
        kokoro_model_path="models/kokoro/kokoro-v1.0.onnx",
        kokoro_voices_path="models/kokoro/voices-v1.0.bin",
        tts_engine="auto",
        performance_mode="balanced",
    )
    en_dir = build_expression_directive("Hello Sir, ready.", personality_id="jarvis")
    hi_dir = build_expression_directive("हाँ, बताइए।", personality_id="jarvis")
    # Missing neural dirs fall back gracefully to Kokoro
    assert synth._select_candidate_chain(en_dir)[0].name == "kokoro-82m"
    assert synth._select_candidate_chain(hi_dir)[0].name == "kokoro-82m"

    # Mock available neural providers to verify exact Phase 9.12 routing
    synth.qwen_provider.is_available = lambda: True  # type: ignore[method-assign]
    synth.chatterbox_provider.is_available = lambda: True  # type: ignore[method-assign]
    assert synth._select_candidate_chain(en_dir)[0].name == "qwen3-tts"
    assert synth._select_candidate_chain(hi_dir)[0].name == "chatterbox"

    synth.configure_speech_options(performance_mode="low_latency")
    assert synth._select_candidate_chain(en_dir)[0].name == "kokoro-82m"

    # Engine failure triggers automatic cooldown & fallback without crash
    synth.configure_speech_options(performance_mode="balanced", tts_engine="auto")
    synth.qwen_provider.synthesize = Mock(side_effect=RuntimeError("mock qwen failure"))  # type: ignore[method-assign]
    synth.kokoro_provider.synthesize = Mock(return_value=(np.ones(800, dtype=np.float32), 24000))  # type: ignore[method-assign]
    res = synth.synthesize_with_details("Systems are nominal, Sir.")
    assert res.engine == "kokoro-82m"
    assert res.samples.size == 800
    assert synth._disabled_until["qwen3-tts"] > time.monotonic()


async def test_settings_migration_and_runtime_status(tmp_path):
    cfg_path = tmp_path / "desktop_settings.json"
    # Legacy Phase 9.10 file without new Phase 9.12 voice keys
    cfg_path.write_text(
        json.dumps({"voice": {"jarvis_voice": "bm_daniel", "friday_voice": "af_heart", "jarvis_speed": 1.15}}),
        encoding="utf-8",
    )
    store = DesktopSettingsStore(cfg_path)
    loaded = store.get()
    assert loaded.voice.jarvis_voice == "bm_daniel"
    assert loaded.voice.jarvis_speed == 1.15
    assert loaded.voice.tts_engine == "auto"
    assert loaded.voice.performance_mode == "balanced"
    assert loaded.voice.auto_language_detection is True

    updated = await store.patch({"voice": {"tts_engine": "kokoro", "expression_intensity": 0.8}})
    assert updated.voice.tts_engine == "kokoro"
    assert updated.voice.expression_intensity == 0.8
    assert DesktopSettingsStore(cfg_path).get().voice.tts_engine == "kokoro"

    settings = Settings(
        _env_file=None,
        memory_enabled=False,
        desktop_settings_path=str(cfg_path),
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "tasks.db"),
        conversations_db_path=str(tmp_path / "chat.db"),
        attachments_dir=str(tmp_path / "files"),
        identity_config_path=str(tmp_path / "id.json"),
        personalities_config_path=str(tmp_path / "pers.json"),
        speaker_profile_path=str(tmp_path / "spk.json"),
    )
    engine = JarvisEngine(settings)
    try:
        status = _collect_tts_engines_safe(engine)
        assert set(status.keys()) == {"qwen3-tts", "chatterbox", "kokoro", "macos"}
        assert status["kokoro"]["available"] is True
        assert status["macos"]["available"] is True
    finally:
        await engine.shutdown()


async def test_greeting_cache_accounts_for_engine_and_cancellation(tmp_path):
    cfg_path = tmp_path / "desktop_settings.json"
    cfg_path.write_text(json.dumps({"privacy": {"memory_enabled": False}}), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        memory_enabled=False,
        desktop_settings_path=str(cfg_path),
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "tasks.db"),
        conversations_db_path=str(tmp_path / "chat.db"),
        attachments_dir=str(tmp_path / "files"),
        identity_config_path=str(tmp_path / "id.json"),
        personalities_config_path=str(tmp_path / "pers.json"),
        speaker_profile_path=str(tmp_path / "spk.json"),
    )
    engine = JarvisEngine(settings)
    try:
        tts = Mock()
        tts.synthesize.return_value = (np.ones(1200, dtype=np.float32), 24000)
        pipe = VoicePipeline(engine, tts=tts, stt=Mock(), speaker_verifier=Mock())

        k1 = pipe._greeting_key("Good morning, Sir.")
        await engine.desktop_settings.patch({"voice": {"tts_engine": "kokoro", "expression_intensity": 0.9}})
        k2 = pipe._greeting_key("Good morning, Sir.")
        assert k1 != k2
    finally:
        await engine.shutdown()


async def test_voice_respond_and_speak_streams_text_synced_to_playback(tmp_path):
    import asyncio
    from types import SimpleNamespace

    cfg_path = tmp_path / "desktop_settings.json"
    cfg_path.write_text(json.dumps({"privacy": {"memory_enabled": False}}), encoding="utf-8")
    settings = Settings(
        _env_file=None,
        memory_enabled=False,
        desktop_settings_path=str(cfg_path),
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "tasks.db"),
        conversations_db_path=str(tmp_path / "chat.db"),
        attachments_dir=str(tmp_path / "files"),
        identity_config_path=str(tmp_path / "id.json"),
        personalities_config_path=str(tmp_path / "pers.json"),
        speaker_profile_path=str(tmp_path / "spk.json"),
    )
    engine = JarvisEngine(settings)
    try:
        async def _fake_chat_stream(**_kwargs):
            yield SimpleNamespace(content="Artificial intelligence simulates human reasoning. ", done=False, model=None)
            yield SimpleNamespace(content="Machine learning is a subset that learns from data.", done=True, model=None)

        engine.chat_stream = _fake_chat_stream  # type: ignore[method-assign]

        tts = Mock()
        tts.natural_expressions = False
        tts.synthesize.return_value = (np.ones(2400, dtype=np.float32), 24000)

        verifier = Mock()
        verifier.echo_suppressor = Mock()

        player = Mock()
        player._stop_event = Mock(is_set=Mock(return_value=False))

        async def _fake_play_stream(audio_q, on_chunk_progress=None):
            chunks_seen = 0
            while True:
                item = await asyncio.to_thread(audio_q.get)
                if item is None:
                    break
                chunks_seen += 1
                _samples, _sr, meta = item
                if on_chunk_progress is not None:
                    on_chunk_progress(meta, 0.5)
                    on_chunk_progress(meta, 1.0)
            assert chunks_seen == 2
            return True

        player.play_stream = _fake_play_stream

        chunks_emitted = []
        done_emitted = []
        pipe = VoicePipeline(
            engine,
            tts=tts,
            stt=Mock(),
            speaker_verifier=verifier,
            player=player,
            on_stream_chunk=lambda mid, spk, txt: chunks_emitted.append((mid, spk, txt)),
            on_stream_done=lambda mid, spk, txt, intr: done_emitted.append((mid, spk, txt, intr)),
        )
        pipe._sync_personality_to_voice = lambda: engine.active_personality  # type: ignore[method-assign]
        pipe.mic = Mock()
        pipe.vad = Mock()

        async def _noop_monitor():
            return None

        pipe._monitor_interruption = _noop_monitor  # type: ignore[method-assign]
        pipe._watch_shift_interrupt = _noop_monitor  # type: ignore[method-assign]

        reply = await pipe.respond_and_speak("What is AI?", "test-session")
        assert "Artificial intelligence" in reply
        assert len(chunks_emitted) >= 2
        assert "".join(c[2] for c in chunks_emitted).strip() == reply
        assert len(done_emitted) == 1
        assert done_emitted[0][2] == reply
        assert done_emitted[0][3] is False
    finally:
        await engine.shutdown()
