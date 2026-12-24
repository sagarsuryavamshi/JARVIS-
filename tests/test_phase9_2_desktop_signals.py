"""Phase 9.2 tests for DesktopBridge visual signals, normalized audio metering, approvals, and cancellation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from starlette.testclient import TestClient

from jarvis.agent.models import AgentTask, AgentTaskState, AutonomyMode
from jarvis.agent.orchestrator import AgentEvent
from jarvis.config import Settings
from jarvis.main import create_app
from jarvis.voice.audio import InterruptibleAudioPlayer, compute_normalized_level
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


def test_normalized_level_gates_silence_and_scales_signal() -> None:
    silent = np.zeros(512, dtype=np.float32)
    assert compute_normalized_level(silent) == (0.0, 0.0)

    noise_floor = np.full(512, 1e-4, dtype=np.float32)  # -80 dBFS -> gated to zero
    assert compute_normalized_level(noise_floor) == (0.0, 0.0)

    t = np.linspace(0, 0.032, 512, endpoint=False, dtype=np.float32)
    tone_low = 0.04 * np.sin(2 * np.pi * 440 * t)
    tone_high = 0.25 * np.sin(2 * np.pi * 3200 * t)
    lvl_low, bright_low = compute_normalized_level(tone_low)
    lvl_high, bright_high = compute_normalized_level(tone_high)

    assert 0.0 < lvl_low < lvl_high <= 1.0
    assert 0.0 <= bright_low < bright_high <= 1.0


def test_playback_level_resets_immediately_on_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    import sounddevice as sd

    class _DummyStream:
        def __init__(self, **_kwargs):
            self.writes = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def write(self, _chunk):
            self.writes += 1

    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda **_kwargs: {"default_samplerate": 24000, "max_output_channels": 2},
    )
    monkeypatch.setattr(sd, "OutputStream", _DummyStream)

    levels: list[tuple[float, float]] = []
    player = InterruptibleAudioPlayer(on_playback_level=lambda l, b: levels.append((l, b)))
    t = np.linspace(0, 0.12, 2880, endpoint=False, dtype=np.float32)
    samples = 0.3 * np.sin(2 * np.pi * 440 * t)
    assert player._play_blocking(samples, 24000) is True
    assert any(l > 0.0 for l, _ in levels)
    assert levels[-1] == (0.0, 0.0)

    levels.clear()
    player.stop()
    assert levels[-1] == (0.0, 0.0)


def test_bridge_state_priorities_approvals_completion_and_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "phase92-token")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        bridge = app.state.desktop_bridge

        with client.websocket_connect("/ws/desktop?token=phase92-token") as ws:
            init_ev = ws.receive_json()
            assert init_ev["event_type"] == "state_update"
            assert init_ev["payload"]["assistant_state"] == "ready"
            assert init_ev["payload"]["task_progress"] is None

            # 1. Agent planning sets executing + indeterminate progress (None)
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t1",
                    state=AgentTaskState.PLANNING.value,
                    event="planning",
                    message="Building plan",
                    progress=0.0,
                )
            )
            _ = ws.receive_json()  # tool_event
            ev_state = ws.receive_json()
            assert ev_state["payload"]["assistant_state"] == "executing"
            assert ev_state["payload"]["task_progress"] is None

            # 2. Step progress fraction preserved & speech overlaps executing
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t1",
                    state=AgentTaskState.RUNNING.value,
                    event="step_started",
                    message="Running step 2",
                    progress=0.5,
                    step_id="s2",
                )
            )
            _ = ws.receive_json()
            ev_step = ws.receive_json()
            assert ev_step["payload"]["assistant_state"] == "executing"
            assert ev_step["payload"]["task_progress"] == 0.5

            bridge._on_voice_state(VoiceState.SPEAKING, "Speaking...")
            ev_spk = ws.receive_json()
            assert ev_spk["payload"]["assistant_state"] == "speaking"
            assert ev_spk["payload"]["active_tool"] == "Running step 2"
            assert ev_spk["payload"]["task_progress"] == 0.5

            # When speech finishes, unfinished task resumes 'executing'
            bridge._on_voice_state(VoiceState.IDLE, "Done speaking")
            ev_res = ws.receive_json()
            assert ev_res["payload"]["assistant_state"] == "executing"

            # 3. Partial completion must NOT trigger celebratory 'complete'
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t1",
                    state=AgentTaskState.PARTIALLY_COMPLETED.value,
                    event="partially_completed",
                    message="Partial",
                    progress=0.5,
                )
            )
            _ = ws.receive_json()
            ev_part = ws.receive_json()
            assert ev_part["payload"]["assistant_state"] == "ready"

            # 4. Confirmed completion triggers transient 'complete', then returns to 'ready'
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t2",
                    state=AgentTaskState.COMPLETED.value,
                    event="completed",
                    message="All done",
                    progress=1.0,
                )
            )
            # Drain until state_update with 'complete'
            got_complete = False
            for _ in range(5):
                pkt = ws.receive_json()
                if pkt["event_type"] == "state_update" and pkt["payload"].get("assistant_state") == "complete":
                    got_complete = True
                    break
            assert got_complete is True

            # Muting immediately cancels completion pulse & resets audio levels
            ws.send_json({"event_type": "toggle_mic", "request_id": "m1", "payload": {"action": "mute"}})
            got_muted = False
            for _ in range(4):
                pkt = ws.receive_json()
                if pkt["event_type"] == "state_update" and pkt["payload"].get("assistant_state") == "muted":
                    got_muted = True
                    break
            assert got_muted is True
            ws.send_json({"event_type": "toggle_mic", "request_id": "m2", "payload": {"action": "unmute"}})
            _ = ws.receive_json()

            # 5. Failure sets 'error', cleared by acknowledge_error
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t3",
                    state=AgentTaskState.FAILED.value,
                    event="failed",
                    message="Tool failed",
                    progress=0.0,
                )
            )
            _ = ws.receive_json()
            ev_err = ws.receive_json()
            assert ev_err["payload"]["assistant_state"] == "error"
            assert ev_err["payload"]["error"] == "Tool failed"

            ws.send_json({"event_type": "acknowledge_error", "request_id": "ack1", "payload": {}})
            ev_ack = ws.receive_json()
            assert ev_ack["payload"]["assistant_state"] == "ready"
            assert ev_ack["payload"]["error"] is None

            # 6. Pending approval triggers 'approval' and deny resolves it safely
            pending = bridge.engine.tools.approvals.create_pending(
                tool_name="run_shell_readonly",
                arguments={"cmd": "ls"},
                session_id="desktop",
                summary="List files",
            )
            bridge._on_agent_event(
                AgentEvent(
                    task_id="t4",
                    state=AgentTaskState.WAITING_FOR_APPROVAL.value,
                    event="waiting_for_approval",
                    message="Approval required",
                    progress=0.0,
                )
            )
            got_approval = False
            got_approval_state = False
            for _ in range(5):
                pkt = ws.receive_json()
                if pkt["event_type"] == "approval_required":
                    assert pkt["payload"]["approval_id"] == pending.approval_id
                    got_approval = True
                elif pkt["event_type"] == "state_update" and pkt["payload"].get("assistant_state") == "approval":
                    got_approval_state = True
                    break
            assert got_approval is True
            assert got_approval_state is True

            # Cancel task / request cleans state and marks late events ignored
            ws.send_json(
                {
                    "event_type": "cancel_request",
                    "request_id": "req-late",
                    "payload": {"request_id": "req-late", "session_id": "desktop"},
                }
            )
            got_cancelled = False
            for _ in range(6):
                pkt = ws.receive_json()
                if pkt["event_type"] == "request_cancelled":
                    got_cancelled = True
                    break
            assert got_cancelled is True
            assert "req-late" in bridge._cancelled_request_ids

            # 7. Audio level emission & reset on mute/stop without raw PCM
            bridge._on_audio_level(0.75, 0.0, 0.42)
            lvl_ev = ws.receive_json()
            assert lvl_ev["event_type"] == "audio_level"
            assert lvl_ev["payload"] == {"mic": 0.75, "playback": 0.0, "brightness": 0.42}

            # Zero reset emission propagates immediately after non-zero level
            bridge._on_audio_level(0.0, 0.0, 0.0)
            zero_ev = ws.receive_json()
            assert zero_ev["event_type"] == "audio_level"
            assert zero_ev["payload"] == {"mic": 0.0, "playback": 0.0, "brightness": 0.0}

            # 8. Resolve direct tool approval via WS 'deny' preserves safeguards & resets state
            pending2 = bridge.engine.tools.approvals.create_pending(
                tool_name="run_shell_readonly",
                arguments={"cmd": "pwd"},
                session_id="desktop",
                summary="Print working dir",
            )
            bridge._pending_approval = bridge._lookup_pending_approval(
                approval_id=pending2.approval_id, session_id="desktop"
            )
            ws.send_json(
                {
                    "event_type": "resolve_approval",
                    "request_id": "res1",
                    "payload": {
                        "decision": "deny",
                        "approval_id": pending2.approval_id,
                        "session_id": "desktop",
                    },
                }
            )
            res_ev = ws.receive_json()
            assert res_ev["event_type"] == "state_update"
            assert res_ev["payload"]["pending_approval"] is None
            assert res_ev["payload"]["assistant_state"] == "ready"
            assert bridge.engine.tools.approvals.get_pending(session_id="desktop") == []
