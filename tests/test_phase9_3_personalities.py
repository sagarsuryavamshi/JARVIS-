"""Phase 9.3 tests for dual personality refinement, seamless switching, continuity, and synchronization."""

from __future__ import annotations

import asyncio
import queue as thread_queue
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from jarvis.agent.models import AgentTask, AgentTaskState, AutonomyMode
from jarvis.agent.orchestrator import AgentEvent
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.ollama_client import OllamaChatResult
from jarvis.main import create_app
from jarvis.personality import build_system_prompt
from jarvis.personality.registry import PersonalityRegistry
from jarvis.personality.switching import detect_personality_switch
from jarvis.voice.pipeline import VoicePipeline


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def test_switch_parser_commands_and_incidental_rejection(tmp_path: Path) -> None:
    reg = PersonalityRegistry(config_path=tmp_path / "personalities.json")
    profiles = reg.list_personalities(include_disabled=False)

    # Explicit voice and typed switch triggers
    for text, expected_id, expected_rem in [
        ("Hey Jarvis", "jarvis", ""),
        ("Hey Friday", "friday", ""),
        ("Switch to Friday", "friday", ""),
        ("Switch to Jarvis", "jarvis", ""),
        ("Please switch to Friday, what project did I just mention?", "friday", "what project did I just mention?"),
        ("Hey Friday, remember my project is FleetCargex.", "friday", "remember my project is FleetCargex."),
    ]:
        match = detect_personality_switch(text, profiles, allow_mid_sentence_wake=False)
        assert match is not None, f"Expected match for {text!r}"
        assert match.profile.id == expected_id
        assert match.remainder == expected_rem

    # Incidental mentions must NOT trigger personality switches
    for non_switch in [
        "I have a meeting on Friday",
        "Tell me about the Jarvis project",
        "See you next Friday at 5pm",
        "Compare Jarvis and Friday capabilities",
        "Who built Friday?",
    ]:
        assert (
            detect_personality_switch(non_switch, profiles, allow_mid_sentence_wake=True) is None
        ), f"False trigger on {non_switch!r}"


def test_system_prompt_reflects_jarvis_vs_friday_style(tmp_path: Path) -> None:
    reg = PersonalityRegistry(config_path=tmp_path / "personalities.json")
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings=settings, personality_registry=reg)
    jarvis_prompt = build_system_prompt(engine.identity)
    assert "J.A.R.V.I.S." in jarvis_prompt
    assert "Sir" in jarvis_prompt
    assert "composure" in jarvis_prompt.lower()


@pytest.mark.asyncio
async def test_switching_during_speech_clears_queue_and_updates_voice(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)

    class _FakePlayer:
        def __init__(self):
            self.stopped = False
            self.on_playback_level = None

        @property
        def is_playing(self) -> bool:
            return not self.stopped

        def stop(self) -> None:
            self.stopped = True

        def reset(self) -> None:
            self.stopped = False

    levels: list[tuple[float, float, float]] = []
    player = _FakePlayer()
    pipeline = VoicePipeline(
        engine=engine,
        settings=settings,
        player=player,
        on_audio_level=lambda m, p, b: levels.append((m, p, b)),
    )

    sq: asyncio.Queue = asyncio.Queue()
    aq: thread_queue.Queue = thread_queue.Queue()
    await sq.put("obsolete queued sentence")
    aq.put(("obsolete audio", 24000))
    pipeline._active_sentence_queue = sq
    pipeline._active_audio_queue = aq

    switched = await pipeline.switch_personality("friday")
    assert switched.id == "friday"
    assert player.stopped is True
    assert pipeline.tts.voice == "af_heart"
    assert pipeline.tts.macos_fallback_voice == "Samantha"
    assert levels[-1] == (0.0, 0.0, 0.0)
    # Queued speech cleared cleanly
    assert aq.get_nowait() is None
    assert sq.get_nowait() is None

    # Idempotent no-op when already active
    prev_gen = pipeline._switch_generation
    same = await pipeline.switch_personality("friday")
    assert same.id == "friday"
    assert pipeline._switch_generation == prev_gen

    await engine.shutdown()


@pytest.mark.asyncio
async def test_shared_session_memory_and_typed_switching_mocked_ollama(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    class _FakeOllama:
        model = "qwen3:8b"

        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def check_health(self):
            from jarvis.core.ollama_client import OllamaStatus
            return OllamaStatus(reachable=True, model_available=True, configured_model="qwen3:8b", base_url="http://127.0.0.1:11434")

        async def chat(self, messages, **_kwargs):
            self.calls.append({"messages": messages})
            system = messages[0]["content"]
            history_text = "\n".join(m["content"] for m in messages)
            assert "FleetCargex" in history_text
            reply = "Your project is FleetCargex, Boss." if "FRIDAY" in system else "Noted, Sir."
            return OllamaChatResult(content=reply, model="qwen3:8b")

        async def embed(self, text, **_kwargs):
            return [0.1] * 384

        async def close(self):
            pass

    fake_ollama = _FakeOllama()
    engine = JarvisEngine(settings=settings, ollama_client=fake_ollama)

    # Start on JARVIS, record fact in shared session
    sess = await engine.sessions.get_or_create_session("shared-1")
    await engine.sessions.append_message("shared-1", "user", "My project is FleetCargex.")
    await engine.sessions.append_message("shared-1", "assistant", "Noted, Sir.")

    # Typed standalone switch -> replies with FRIDAY greeting in same session, zero LLM call
    r1 = await engine.chat("Switch to Friday", session_id="shared-1")
    assert engine.active_personality.id == "friday"
    assert r1.assistant_name == "FRIDAY"
    assert len(fake_ollama.calls) == 0
    assert sess.session_id == r1.session_id

    # Typed switch back + trailing question -> switches back AND answers in JARVIS voice using same history
    r2 = await engine.chat("Hey Jarvis, verify FleetCargex", session_id="shared-1", use_tools=False)
    assert engine.active_personality.id == "jarvis"
    assert r2.assistant_name == "J.A.R.V.I.S."
    assert len(fake_ollama.calls) == 1

    # Switch to FRIDAY with question -> continues same session with FRIDAY prompt
    r3 = await engine.chat("Hey Friday, what project did I just mention?", session_id="shared-1", use_tools=False)
    assert engine.active_personality.id == "friday"
    assert "FleetCargex" in r3.content

    # Persistence across restart: re-create PersonalityRegistry pointing to same file
    reloaded = PersonalityRegistry(config_path=settings.personalities_config_path)
    assert reloaded.get_active().id == "friday"
    await engine.shutdown()


def test_desktop_bridge_preserves_tasks_and_handles_rapid_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase93-token")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        bridge = app.state.desktop_bridge
        task = AgentTask(
            task_id="task-active-1",
            session_id="desktop",
            personality_id="jarvis",
            objective="Inspect workspace",
            autonomy_mode=AutonomyMode.INTELLIGENT,
            state=AgentTaskState.RUNNING,
            progress=0.4,
        )
        bridge.engine.agent._active_tasks[task.task_id] = task
        bridge._on_agent_event(
            AgentEvent(
                task_id=task.task_id,
                state=AgentTaskState.RUNNING.value,
                event="step_started",
                message="Step 2 active",
                progress=0.4,
                step_id="s2",
            )
        )

        with client.websocket_connect("/ws/desktop?token=phase93-token") as ws:
            init_ev = ws.receive_json()
            assert init_ev["payload"]["assistant_state"] == "executing"
            assert init_ev["payload"]["task_progress"] == 0.4

            # Rapid repeated switching: friday -> jarvis -> friday
            for i, target in enumerate(("friday", "jarvis", "friday"), start=1):
                ws.send_json(
                    {
                        "event_type": "switch_personality",
                        "request_id": f"sw-{i}",
                        "payload": {"personality_id": target},
                    }
                )

            seqs: list[int] = []
            final_pid = ""
            final_payload = {}
            for _ in range(12):
                pkt = ws.receive_json()
                if pkt["event_type"] == "state_update" and "personality" in pkt["payload"]:
                    seqs.append(pkt["payload"]["personality_seq"])
                    final_pid = pkt["payload"]["personality"]["id"]
                    final_payload = pkt["payload"]
                    if pkt.get("request_id") == "sw-3":
                        break

            assert final_pid == "friday"
            assert seqs == sorted(seqs)
            assert final_payload["assistant_state"] == "executing"
            assert final_payload["task_progress"] == 0.4
            assert task.personality_id == "friday"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_ollama_continuity_between_jarvis_and_friday(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)
    health = await engine.ollama.check_health()
    if not health.reachable:
        await engine.shutdown()
        pytest.skip("Ollama not running locally")

    r1 = await engine.chat(
        "Hey Jarvis, remember that my project is FleetCargex.",
        session_id="live-93",
        use_tools=False,
    )
    assert engine.active_personality.id == "jarvis"
    assert r1.assistant_name == "J.A.R.V.I.S."

    r2 = await engine.chat(
        "Hey Friday, what project did I just mention? Reply with its exact name.",
        session_id="live-93",
        use_tools=False,
    )
    assert engine.active_personality.id == "friday"
    assert r2.assistant_name == "FRIDAY"
    assert "fleetcargex" in r2.content.lower()
    await engine.shutdown()
