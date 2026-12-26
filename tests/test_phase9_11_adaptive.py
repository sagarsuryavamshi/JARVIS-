"""Phase 9.11 only. No live models, microphone, macOS commands or network."""
import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.response_policy import LOCAL_GREETING, choose_response
from jarvis.voice.pipeline import VoicePipeline


@pytest.fixture
async def app(tmp_path):
    desktop_cfg = tmp_path / "desktop_settings.json"
    desktop_cfg.write_text(
        json.dumps({"privacy": {"memory_enabled": False, "autonomy_mode": "assisted"}}),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None, memory_enabled=False, autonomy_mode="assisted",
        adaptive_thinking=True, response_timings=True, ollama_model="qwen3:8b",
        memory_db_path=str(tmp_path / "mem.db"), agent_db_path=str(tmp_path / "tasks.db"),
        conversations_db_path=str(tmp_path / "chat.db"), attachments_dir=str(tmp_path / "files"),
        desktop_settings_path=str(desktop_cfg),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
    )
    engine = JarvisEngine(settings)
    requests = []

    def respond(req):
        assert req.url.path == "/api/chat"
        body = json.loads(req.content)
        requests.append(body)
        text = "OK"
        if "execution plan" in body["messages"][0]["content"]:
            text = json.dumps({"objective": "plan", "steps": [{"step_id": "1", "title": "Test"}]})
        result = {"done": True, "model": "qwen3:8b", "load_duration": 2_000_000,
                  "message": {"content": text, "thinking": "hidden reasoning"}}
        if body["stream"]:
            first = {"done": False, "message": {"thinking": "private"}}
            return httpx.Response(200, text=json.dumps(first) + "\n" + json.dumps(result))
        return httpx.Response(200, json=result)

    engine.ollama._client = httpx.AsyncClient(
        base_url="http://localhost", transport=httpx.MockTransport(respond)
    )
    try:
        yield engine, requests
    finally:
        await engine.shutdown()


@pytest.mark.parametrize("stream", [False, True])
async def test_instant_no_model_or_retrieval_and_one_history_pair(app, stream):
    engine, requests = app
    engine.memory.search = AsyncMock(side_effect=AssertionError("unneeded retrieval"))
    await engine.memory.set_enabled(True)
    for name, address in (("Jarvis", "Sir"), ("Friday", "Boss")):
        message = f"Hey {name}, good morning!"
        if stream:
            events = [e async for e in engine.chat_stream(message, session_id=name)]
            assert [e.done for e in events] == [False, True]
            assert "".join(e.content for e in events) == f"Good morning, {address}."
            reply = events[-1]
        else:
            reply = await engine.chat(message, session_id=name)
            assert reply.content == f"Good morning, {address}."
        assert reply.model == LOCAL_GREETING
        session = await engine.sessions.get_or_create_session(name)
        assert [(m.role, m.content) for m in session.messages] == [
            ("user", message), ("assistant", f"Good morning, {address}.")
        ]
    assert requests == []


@pytest.mark.parametrize("stream", [False, True])
async def test_request_local_flags_and_overrides(app, stream, caplog):
    caplog.set_level("INFO", logger="jarvis.ollama")
    engine, requests = app
    for text, override, expected in [
        ("Debug this Python traceback", None, True),
        ("What is a stack?", None, False),
        ("Good morning, what is a tree?", None, False),
        ("Compare BFS and DFS", None, True),
        ("Write a Python script", False, False),
        ("What is a queue?", True, True),
        ("Hi", True, True),
    ]:
        kw = dict(use_tools=False, think=override, session_id="one")
        if stream:
            events = [e async for e in engine.chat_stream(text, **kw)]
            assert "".join(e.content for e in events) == "OK"
            assert sum(e.done for e in events) == 1
        else:
            assert (await engine.chat(text, **kw)).content == "OK"
        assert requests[-1]["think"] is expected
        assert "think" not in requests[-1]["options"]
    assert len(requests) == 7
    assert "load_ms=2.0" in caplog.text
    assert "hidden reasoning" not in caplog.text


async def test_attachments_and_legacy_setting(app):
    engine, requests = app
    events = [e async for e in engine.chat_stream("Hello", attachment_context="file-123")]
    assert "file-123" in requests[-1]["messages"][-1]["content"]
    assert events[-1].model != LOCAL_GREETING
    engine.settings.adaptive_thinking = False
    engine.ollama.default_think = True
    assert (await engine.chat("Good morning")).content == "OK"
    assert requests[-1]["think"] is True


@pytest.mark.parametrize("stream", [True, False])
async def test_direct_and_approval_are_preserved(app, stream):
    engine, requests = app
    engine._maybe_handle_direct_system_action = AsyncMock(return_value=("Opened", ["app"], None))
    msg = "Good morning, open Safari"
    if stream:
        parts = [e.content async for e in engine.chat_stream(msg)]
        assert "".join(parts) == "Opened"
    else:
        assert (await engine.chat(msg)).content == "Opened"
    assert engine._maybe_handle_direct_system_action.await_args.args == (msg,)
    engine._maybe_handle_pending_approval = AsyncMock(return_value="confirmed")
    assert (await engine.chat("approve")).content == "confirmed"
    assert requests == []


async def test_assisted_plan_uses_thinking_without_execution(app):
    engine, requests = app
    engine.tools.execute = AsyncMock(side_effect=AssertionError("unapproved tool"))
    reply = await engine.chat("Find the report and then read it")
    assert "Plan ready" in reply.content
    assert len(requests) == 1 and requests[0]["think"] is True
    engine.tools.execute.assert_not_awaited()


@pytest.mark.parametrize("text,deep", [
    ("namaste", False), ("अभी समय क्या है?", False), ("कोड लिखो", True),
    ("yeh bug theek karo", True), ("Explain this in detail", True),
    ("Open VS Code", False), ("What is a Python list?", False),
    ("Plan my revision schedule", True), ("What is a deadlock?", False),
])
def test_language_and_task_signals(text, deep):
    result = choose_response(text, model="qwen3:8b", address="Sir",
                             enabled=True, agent=False, override=None)
    assert result.think is deep


async def test_voice_cache_and_latency(app, caplog):
    engine, requests = app
    caplog.set_level("INFO", logger="jarvis.voice.pipeline")
    fake_tts = Mock()
    fake_tts.synthesize.return_value = (np.ones(1600, dtype=np.float32) * .1, 16000)
    pipe = VoicePipeline(engine, tts=fake_tts, speaker_verifier=Mock(),
                         mic=Mock(), vad=Mock(), stt=Mock())

    async def playback(q):
        while await asyncio.to_thread(q.get, True, 2) is not None:
            pass
        return True

    async def idle():
        await asyncio.Event().wait()

    pipe._monitor_interruption = idle
    pipe._watch_shift_interrupt = idle
    pipe.player.play_stream = playback
    for _ in range(2):
        reply = await asyncio.wait_for(pipe.respond_and_speak("Good morning", "voice"), 4)
        assert reply == "Good morning, Sir."
    assert fake_tts.synthesize.call_count == 1
    assert requests == []
    assert "first_text_ms=" in caplog.text and "audio_ready_ms=" in caplog.text
    assert "Good morning" not in caplog.text
    await engine.switch_personality("friday")
    await pipe._synthesize_sentence("Good morning, Sir.", True)
    assert fake_tts.synthesize.call_count == 2
    for _ in range(2):
        await pipe._synthesize_sentence("Private reply", False)
    assert fake_tts.synthesize.call_count == 4


async def test_desktop_voice_cache_changes(app):
    engine, _ = app
    tts = Mock()
    tts.synthesize.return_value = (np.ones(1200, np.float32), 16000)
    pipe = VoicePipeline(engine, tts=tts, stt=Mock(), speaker_verifier=Mock())
    prefs = Mock(jarvis_volume=0.9, jarvis_voice="bm_george", jarvis_speed=1.0)
    engine.desktop_settings = Mock()
    engine.desktop_settings.get.return_value.voice = prefs
    for key, value in [("jarvis_volume", 0.9), ("jarvis_volume", 0.2),
                       ("jarvis_voice", "bm_daniel"), ("jarvis_speed", 1.2)]:
        setattr(prefs, key, value)
        await pipe._synthesize_sentence("Good morning, Sir.", True)
        await pipe._synthesize_sentence("Good morning, Sir.", True)
    assert tts.synthesize.call_count == 4
    for i in range(12):
        await pipe._synthesize_sentence(f"Hello, user {i}.", True)
    assert len(pipe._greetings) == 8


async def test_timing_wrappers_keep_existing_voice_providers(app, caplog):
    engine, _ = app
    caplog.set_level("INFO", logger="jarvis.voice.pipeline")
    stt, verifier = Mock(), Mock()
    stt.transcribe.return_value = "sensitive transcript"
    pipe = VoicePipeline(engine, stt=stt, speaker_verifier=verifier)
    audio = np.ones(256, np.float32)
    assert await pipe._verify_speaker(audio) is verifier.verify.return_value
    assert await pipe._transcribe(audio) == "sensitive transcript"
    stt.transcribe.assert_called_once_with(audio, engine.settings.voice_sample_rate)
    assert "transcription_ms=" in caplog.text and "verification_ms=" in caplog.text
    assert "sensitive transcript" not in caplog.text
