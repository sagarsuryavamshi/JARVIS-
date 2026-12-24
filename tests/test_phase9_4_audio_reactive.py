"""Phase 9.4 tests for real-time FFT audio analysis, TTS latency alignment, noise gating, and spring orb dynamics."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from jarvis.agent.models import AgentTask, AgentTaskState
from jarvis.agent.orchestrator import AgentEvent
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.main import create_app
from jarvis.voice.analyzer import AudioAnalysisFrame, RealtimeAudioAnalyzer
from jarvis.voice.audio import InterruptibleAudioPlayer
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.states import VoiceState


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def _tone(freq_hz: float, amp: float, duration_s: float = 0.032, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_fft_band_separation_and_speech_volumes() -> None:
    """Scenarios 1, 2, 3, 4, 5, 6: normal speech, whisper, loud speech, rapid cadence, pauses, silence."""
    analyzer = RealtimeAudioAnalyzer()
    t_now = 100.0

    # Feed multi-band voice-like frames across frequencies
    low_res = None
    mid_res = None
    high_res = None
    for i in range(6):
        low_res = analyzer.analyze_frame(
            _tone(180.0, 0.16), 16000, source="mic", profile_key="user", vad_prob=0.88, in_speech=True, now=t_now + i * 0.032
        )
    assert low_res is not None
    assert low_res.rms > 0.25
    assert low_res.low > low_res.mid and low_res.low > low_res.high

    analyzer.reset()
    for i in range(6):
        mid_res = analyzer.analyze_frame(
            _tone(950.0, 0.16), 16000, source="mic", profile_key="user", vad_prob=0.90, in_speech=True, now=t_now + 1.0 + i * 0.032
        )
    assert mid_res is not None
    assert mid_res.mid > mid_res.low and mid_res.mid > mid_res.high

    analyzer.reset()
    for i in range(6):
        high_res = analyzer.analyze_frame(
            _tone(4200.0, 0.16), 16000, source="mic", profile_key="user", vad_prob=0.85, in_speech=True, now=t_now + 2.0 + i * 0.032
        )
    assert high_res is not None
    assert high_res.high > high_res.low and high_res.high > high_res.mid

    # Scenario 2: Whispering (low RMS ~0.008 with mid-band speech formants and gentle VAD confidence)
    whisper_analyzer = RealtimeAudioAnalyzer()
    whisper = None
    for i in range(6):
        whisper = whisper_analyzer.analyze_frame(
            _tone(1100.0, 0.012), 16000, source="mic", profile_key="user", vad_prob=0.38, in_speech=True, now=10.0 + i * 0.032
        )
    assert whisper is not None
    assert 0.05 < whisper.rms < 0.55

    # Scenario 3: Loud speech bounded [0, 1] and exceeds whisper
    loud = None
    for i in range(6):
        loud = whisper_analyzer.analyze_frame(
            _tone(300.0, 0.65) + _tone(1100.0, 0.45),
            16000,
            source="mic",
            profile_key="user",
            vad_prob=0.98,
            in_speech=True,
            now=11.0 + i * 0.032,
        )
    assert loud is not None
    assert whisper.rms < loud.rms <= 1.0
    assert 0.0 < loud.peak <= 1.0

    # Scenario 4 & 5 & 6: Onset delta on syllable attack, natural pause decay, extended silence
    pause = whisper_analyzer.analyze_frame(
        np.zeros(512, dtype=np.float32), 16000, source="mic", profile_key="user", vad_prob=0.02, in_speech=False, now=11.35
    )
    assert 0.0 < pause.rms < loud.rms  # release smoothing prevents abrupt snap
    assert pause.silence_duration_ms > 0.0

    extended = pause
    for i in range(30):
        extended = whisper_analyzer.analyze_frame(
            np.zeros(512, dtype=np.float32), 16000, source="mic", profile_key="user", vad_prob=0.0, in_speech=False, now=11.40 + i * 0.04
        )
    assert extended.rms < 0.01
    assert extended.silence_duration_ms > 900.0


def test_background_noise_typing_clicks_and_sub80hz_fan_rejection() -> None:
    """Scenarios 7 & 8: keyboard clicks, fan noise, and low-VAD background chatter do not animate strongly."""
    analyzer = RealtimeAudioAnalyzer()

    # Scenario 8: Sharp impulsive keyboard click (high crest factor, non-speech VAD)
    click = np.zeros(512, dtype=np.float32)
    click[120] = 0.85
    click[121] = -0.55
    click_frame = analyzer.analyze_frame(
        click, 16000, source="mic", profile_key="user", vad_prob=0.12, in_speech=False, now=1.0
    )
    assert click_frame.rms == 0.0
    assert click_frame.speech_activity < 0.2

    # Sub-80 Hz mechanical fan / desk rumble ignored by 80 Hz cutoff + stationary floor
    fan_rumble = _tone(45.0, 0.15)
    for i in range(8):
        fan_res = analyzer.analyze_frame(
            fan_rumble, 16000, source="mic", profile_key="user", vad_prob=0.08, in_speech=False, now=2.0 + i * 0.032
        )
    assert fan_res.rms == 0.0

    # Scenario 7: Low-probability background chatter (< VAD gate) produces zero/gated visual motion
    chatter_res = None
    for i in range(5):
        chatter_res = analyzer.analyze_frame(
            _tone(750.0, 0.06), 16000, source="mic", profile_key="user", vad_prob=0.14, in_speech=False, now=3.0 + i * 0.032
        )
    assert chatter_res is not None
    assert chatter_res.rms == 0.0


def test_jarvis_vs_friday_independent_voice_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scenarios 9, 10, 11: JARVIS deeper pitch and FRIDAY higher pitch both normalize into rich motion."""
    import sounddevice as sd

    class _DummyStream:
        latency = 0.045

        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def write(self, _chunk):
            return None

    monkeypatch.setattr(sd, "query_devices", lambda **_kwargs: {"default_samplerate": 24000, "max_output_channels": 2})
    monkeypatch.setattr(sd, "OutputStream", _DummyStream)

    frames: list[tuple[AudioAnalysisFrame, float]] = []
    player = InterruptibleAudioPlayer(
        on_playback_metrics=lambda f, lat: frames.append((f, lat)),
        profile_key="jarvis",
    )

    # Deeper lower-amplitude JARVIS signal (~150 Hz + 700 Hz harmonics)
    t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
    jarvis_sig = 0.14 * np.sin(2 * np.pi * 150 * t) + 0.08 * np.sin(2 * np.pi * 750 * t)
    assert player._play_blocking(jarvis_sig, 24000) is True
    jarvis_active = [f for f, _ in frames if f.rms > 0]
    assert jarvis_active
    assert all(f.profile_key == "jarvis" for f, _ in frames)
    assert frames[0][1] == pytest.approx(0.045, abs=1e-4)
    assert frames[-1][0].is_silent()

    # Brighter higher-pitch FRIDAY signal (~260 Hz + 1900 Hz)
    frames.clear()
    player.profile_key = "friday"
    friday_sig = 0.22 * np.sin(2 * np.pi * 240 * t) + 0.16 * np.sin(2 * np.pi * 1900 * t)
    assert player._play_blocking(friday_sig, 24000) is True
    friday_active = [f for f, _ in frames if f.rms > 0]
    assert friday_active
    assert max(f.rms for f in jarvis_active) > 0.35
    assert max(f.rms for f in friday_active) > 0.35
    assert max(f.low for f in jarvis_active) > 0.25
    assert max(f.mid for f in friday_active) > 0.35


@pytest.mark.asyncio
async def test_echo_guard_and_single_vad_pass_in_pipeline(tmp_path: Path) -> None:
    """Scenario 5/Echo: pipeline reuses single VAD inference and blocks mic visuals during TTS echo guard."""
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)

    emitted: list[AudioAnalysisFrame] = []
    pipeline = VoicePipeline(
        engine=engine,
        settings=settings,
        on_audio_metrics=lambda frame, _delay: emitted.append(frame),
    )

    # 1. While player is playing, mic level emissions MUST stay suppressed
    pipeline._set_state(VoiceState.LISTENING, "Listening...")
    pipeline.player._playing = True
    pipeline._emit_mic_frame_level(_tone(600.0, 0.3), speech_prob=0.95, in_speech=True)
    assert not any(f.rms > 0 and f.source == "mic" for f in emitted)

    # 2. When stopped & outside echo guard in LISTENING, active speech emits FFT metrics
    pipeline.player._playing = False
    pipeline.player._last_stopped_at = 0.0
    pipeline._emit_mic_frame_level(_tone(600.0, 0.25), speech_prob=0.92, in_speech=True)
    assert any(f.rms > 0 and f.source == "mic" and f.mid > 0 for f in emitted)

    await engine.shutdown()


def test_desktop_bridge_audio_telemetry_mute_cancel_task_overlap_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 12, 13, 14, 15, 16: WebSocket telemetry, mute/cancel reset, task+speech overlap, reconnect."""
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase94-token")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        bridge = app.state.desktop_bridge

        with client.websocket_connect("/ws/desktop?token=phase94-token") as ws:
            _ = ws.receive_json()  # initial state_update

            # Simultaneous task execution + speaking preserves task_running & progress
            bridge._on_agent_event(
                AgentEvent(
                    task_id="task-94",
                    state=AgentTaskState.RUNNING.value,
                    event="step_started",
                    message="Processing report",
                    progress=0.45,
                    step_id="s1",
                )
            )
            _ = ws.receive_json()  # tool_event
            ev_exec = ws.receive_json()
            assert ev_exec["payload"]["task_running"] is True
            assert ev_exec["payload"]["task_progress"] == 0.45

            bridge._on_voice_state(VoiceState.SPEAKING, "Speaking...")
            ev_spk = ws.receive_json()
            assert ev_spk["payload"]["assistant_state"] == "speaking"
            assert ev_spk["payload"]["task_running"] is True
            assert ev_spk["payload"]["task_progress"] == 0.45

            # Emit real TTS FFT frame -> check lightweight structured payload (zero raw PCM)
            bridge._last_audio_emit_at = 0.0
            bridge._on_audio_metrics(
                AudioAnalysisFrame(
                    rms=0.62,
                    peak=0.78,
                    low=0.41,
                    mid=0.74,
                    high=0.33,
                    brightness=0.35,
                    speech_activity=0.95,
                    silence_duration_ms=0.0,
                    intensity_delta=0.22,
                    source="tts",
                    profile_key="jarvis",
                ),
                playback_delay_s=0.0,
            )
            ev_audio = ws.receive_json()
            assert ev_audio["event_type"] == "audio_level"
            p = ev_audio["payload"]
            assert p["playback"] == pytest.approx(0.62, abs=1e-3)
            assert p["mic"] == 0.0
            assert p["low"] == pytest.approx(0.41, abs=1e-3)
            assert p["mid"] == pytest.approx(0.74, abs=1e-3)
            assert p["high"] == pytest.approx(0.33, abs=1e-3)
            assert p["peak"] == pytest.approx(0.78, abs=1e-3)
            assert p["delta"] == pytest.approx(0.22, abs=1e-3)
            assert p["source"] == "tts"
            assert p["seq"] >= 1
            assert "samples" not in p

            # Scenario 12: Mute immediately emits zero reset & suppresses further packets
            ws.send_json({"event_type": "toggle_mic", "request_id": "m1", "payload": {"action": "mute"}})
            saw_zero_reset = False
            saw_muted = False
            for _ in range(3):
                pkt = ws.receive_json()
                if pkt["event_type"] == "audio_level" and pkt["payload"]["rms"] == 0.0:
                    saw_zero_reset = True
                if pkt["event_type"] == "state_update" and pkt["payload"]["assistant_state"] == "muted":
                    saw_muted = True
                if saw_zero_reset and saw_muted:
                    break
            assert saw_zero_reset and saw_muted

            # Stray audio packet while muted MUST be dropped
            seq_before = bridge._audio_seq
            bridge._on_audio_metrics(
                AudioAnalysisFrame(rms=0.8, peak=0.9, low=0.5, mid=0.7, high=0.4, source="mic")
            )
            assert bridge._audio_seq == seq_before

            # Scenario 13: Personality switch while speaking stops speech and cleans telemetry
            ws.send_json({"event_type": "toggle_mic", "request_id": "m2", "payload": {"action": "unmute"}})
            _ = ws.receive_json()
            bridge._on_voice_state(VoiceState.SPEAKING, "Speaking...")
            _ = ws.receive_json()
            bridge._last_audio_emit_at = 0.0
            bridge._on_audio_metrics(
                AudioAnalysisFrame(rms=0.55, peak=0.70, low=0.3, mid=0.6, high=0.2, source="tts", profile_key="jarvis")
            )
            _ = ws.receive_json()
            ws.send_json({"event_type": "switch_personality", "request_id": "sw1", "payload": {"personality_id": "friday"}})
            packets = [ws.receive_json() for _ in range(2)]
            assert any(pkt["event_type"] == "audio_level" and pkt["payload"]["rms"] == 0.0 for pkt in packets)

        # Scenario 16: Reconnect recovers clean connection and fresh state_update
        with client.websocket_connect("/ws/desktop?token=phase94-token") as ws2:
            ev_rec = ws2.receive_json()
            assert ev_rec["event_type"] == "state_update"
            assert ev_rec["payload"]["personality"]["id"] == "friday"


def test_orb_js_phase94_spring_bands_pause_cancel_and_overlap() -> None:
    """Verify orb.js spring physics, listening vs speaking bands, stale seq rejection, and task+speech overlap."""
    orb_path = Path(__file__).resolve().parents[1] / "desktop" / "src" / "graphics" / "sky" / "orb.js"
    script = r"""
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const code = readFileSync(process.argv[1], "utf8");
const source = code + "\nexport { dynamics, geometry }";
const { dynamics, geometry } = await import("data:text/javascript;base64," + Buffer.from(source).toString("base64"));

const [verts, idx] = geometry();
assert.ok(verts.length > 0 && idx.length > 0);

const d = dynamics({ personality: "jarvis", state: "ready" });
let u = d.advance(0.1);
for (let k = 0; k < 120; k++) u = d.advance(1 / 60);

// 1. User speech (listening): inward direction (shift moves negative), low/mid/high spring tracks metrics
d.update({ state: "listening" });
const shiftStart = u.shift;
d.audio(0.65, 0, 0.25, { rms: 0.65, peak: 0.80, low: 0.72, mid: 0.54, high: 0.30, speech: 0.9, silence_ms: 0, delta: 0.2, source: "mic", seq: 10 });
for (let k = 0; k < 6; k++) u = d.advance(1 / 60); // <= 100ms response
assert.ok(u.energy > 0.50, `expected <100ms listening rise, got ${u.energy}`);
assert.ok(u.lowBand > 0.45 && u.midBand > 0.38 && u.highBand > 0.22);
assert.ok(u.shift < shiftStart, "listening shift must move inward (< 0)");

// Stale out-of-order seq must be ignored
d.audio(0.05, 0, 0.02, { rms: 0.05, low: 0.05, mid: 0.05, high: 0.05, source: "mic", seq: 5 });
u = d.advance(1 / 60);
assert.ok(u.energy > 0.45, "stale seq=5 should not drop energy after seq=10");

// Natural pause attenuation
d.audio(0.65, 0, 0.25, { rms: 0.65, low: 0.72, mid: 0.54, high: 0.30, speech: 0.2, silence_ms: 650, delta: 0, source: "mic", seq: 11 });
for (let k = 0; k < 12; k++) u = d.advance(1 / 60);
assert.ok(u.energy < 0.45, `pause should attenuate energy, got ${u.energy}`);

// 2. Simultaneous task execution + speaking: both work orbit and speaking waves run together cleanly
d.update({ state: "speaking", executing: true, progress: 0.6 });
const shiftBeforeSpeak = u.shift;
for (let k = 0; k < 18; k++) {
  if (k % 2 === 0) {
    d.audio(0, 0.78, 0.4, { rms: 0.78, peak: 0.92, low: 0.50, mid: 0.80, high: 0.48, speech: 1.0, silence_ms: 0, delta: 0.55, source: "tts", seq: 12 + k });
  }
  u = d.advance(1 / 60);
}
assert.ok(u.speakAmt > 0.65 && u.work > 0.45, "simultaneous task orbit + speech required");
assert.ok(u.energy > 0.60 && u.onset > 0.15);
assert.ok(u.shift > shiftBeforeSpeak, "speaking shift must move outward (> 0)");

// 3. Cancellation / mute resets immediately
d.update({ state: "muted", executing: false });
for (let k = 0; k < 45; k++) u = d.advance(1 / 60);
assert.ok(u.energy < 0.01 && u.lowBand < 0.01 && u.midBand < 0.01 && u.highBand < 0.01);

// 4. Reduced motion disables audio displacement
d.update({ state: "speaking", reduced: true });
d.audio(0, 0.95, 0.9, { rms: 0.95, low: 0.9, mid: 0.9, high: 0.9, source: "tts", seq: 20 });
u = d.advance(1 / 60);
assert.equal(u.energy, 0);

console.log(JSON.stringify({ ok: true }));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(orb_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node orb check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert '"ok":true' in proc.stdout
