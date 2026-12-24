"""Tests for standby timeout, standby/rejection cues, mic recovery, and hands-free mode."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.voice.audio import AudioDeviceError
from jarvis.voice.pipeline import (
    EXIT_VOICE_PHRASES,
    HANDS_FREE_OFF_PHRASES,
    HANDS_FREE_ON_PHRASES,
    VoicePipeline,
    _matches_control_phrase,
    _normalize_command,
)
from jarvis.voice.states import VoiceState
from jarvis.voice.wakeword import generate_standby_chime


class _FakePlayer:
    def __init__(self) -> None:
        self.is_playing = False
        self.last_stopped_at = 0.0
        self.played: List[Tuple[np.ndarray, int]] = []

    def reset(self) -> None:
        pass

    def stop(self) -> None:
        pass

    async def play(self, samples: np.ndarray, sample_rate: int = 24000) -> None:
        self.played.append((samples, sample_rate))


class _FakeMic:
    def __init__(self, fail_once: bool = False) -> None:
        self.fail_once = fail_once
        self.started = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    def flush(self) -> None:
        pass

    async def read_frame(self, timeout: float = 0.25):
        if self.fail_once:
            self.fail_once = False
            raise AudioDeviceError("Simulated transient mic disconnect")
        return None


class _DummyVAD:
    def reset_states(self) -> None:
        pass

    def is_speech(self, frame: np.ndarray, threshold: float = 0.5) -> bool:
        return False


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        silero_vad_model_path=str(tmp_path / "missing_vad.onnx"),
    )


def test_default_standby_timeout_and_standby_chime(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    assert s.standby_timeout_seconds == 120.0
    assert s.hands_free_mode is False
    assert s.standby_cue_enabled is True

    chime = generate_standby_chime(24000)
    assert chime.dtype == np.float32
    assert chime.size > 0


def test_hands_free_toggle_and_phrases(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    engine = JarvisEngine(s)
    states: List[Tuple[VoiceState, str]] = []
    pipeline = VoicePipeline(
        engine=engine,
        settings=s,
        vad=_DummyVAD(),  # type: ignore[arg-type]
        mic=_FakeMic(),  # type: ignore[arg-type]
        player=_FakePlayer(),  # type: ignore[arg-type]
        on_state_change=lambda st, msg: states.append((st, msg)),
    )

    assert pipeline.hands_free_mode is False
    assert pipeline.set_hands_free(True) is True
    assert pipeline.hands_free_mode is True
    assert s.hands_free_mode is True
    assert pipeline.set_hands_free(False) is False
    assert pipeline.hands_free_mode is False

    assert _matches_control_phrase(_normalize_command("Jarvis, hands free mode"), HANDS_FREE_ON_PHRASES)
    assert _matches_control_phrase(_normalize_command("stay awake"), HANDS_FREE_ON_PHRASES)
    assert _matches_control_phrase(_normalize_command("require wake word"), HANDS_FREE_OFF_PHRASES)
    assert any(p in _normalize_command("switch to text chat") for p in EXIT_VOICE_PHRASES)
    assert any(p in _normalize_command("back to terminal") for p in EXIT_VOICE_PHRASES)


@pytest.mark.asyncio
async def test_standby_cue_and_capture_utterance_mic_recovery(tmp_path: Path) -> None:
    s = _make_settings(tmp_path)
    engine = JarvisEngine(s)
    states: List[Tuple[VoiceState, str]] = []
    player = _FakePlayer()
    mic = _FakeMic(fail_once=True)

    pipeline = VoicePipeline(
        engine=engine,
        settings=s,
        vad=_DummyVAD(),  # type: ignore[arg-type]
        mic=mic,  # type: ignore[arg-type]
        player=player,  # type: ignore[arg-type]
        on_state_change=lambda st, msg: states.append((st, msg)),
    )

    recovered = {"called": False}

    async def _fake_recover() -> None:
        recovered["called"] = True

    pipeline._recover_microphone = _fake_recover  # type: ignore[method-assign]

    res = await pipeline.capture_utterance(inactivity_timeout=0.05)
    assert res is None
    assert recovered["called"] is True

    await pipeline._play_standby_cue("Returning to standby.")
    assert any(st == VoiceState.STANDBY and "Returning to standby" in msg for st, msg in states)
    assert len(player.played) == 1
