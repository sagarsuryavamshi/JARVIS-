"""Real local audio & LLM integration tests for Phase 3 wake-word and multi-personality."""

from pathlib import Path
import time

import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.personality.registry import PersonalityRegistry
from jarvis.voice.tts import VoiceSynthesizer
from jarvis.voice.wakeword import WakeWordDetector


def _resample_to_16k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    if orig_sr == 16000 or samples.size == 0:
        return samples.astype(np.float32)
    target_len = int(samples.shape[0] * (16000.0 / orig_sr))
    x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


@pytest.mark.integration
def test_real_wake_word_detection_jarvis_friday_and_no_false_trigger(tmp_path: Path) -> None:
    """Verify Sherpa-ONNX detects both 'Hey Jarvis' and 'Hey Friday' from real audio and ignores unrelated speech."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    registry = PersonalityRegistry(config_path=settings.personalities_config_path)
    detector = WakeWordDetector(
        model_dir=settings.kws_model_dir,
        keywords_score=1.5,
        keywords_threshold=0.25,
        cooldown_seconds=0.1,
    )
    detector.load(registry.list_personalities(include_disabled=False))

    tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice="af_heart",
        language="en-us",
    )

    try:
        # 1. Verify "Hey Jarvis"
        samples_j, sr_j = tts.synthesize("Hey Jarvis.")
        audio_j = np.concatenate([
            _resample_to_16k(samples_j, sr_j),
            np.zeros(4800, dtype=np.float32),
        ])
        t0 = time.perf_counter()
        match_j = None
        for i in range(0, len(audio_j), 512):
            m = detector.process_frame(audio_j[i : i + 512], 16000)
            if m is not None:
                match_j = m
                break
        assert match_j is not None, "Failed to detect 'Hey Jarvis' wake phrase"
        assert match_j.personality_id == "jarvis"
        latency_j_ms = (time.perf_counter() - t0) * 1000.0
        assert latency_j_ms < 2000.0

        detector.reset()

        # 2. Verify "Hey Friday"
        samples_f, sr_f = tts.synthesize("Hey Friday.")
        audio_f = np.concatenate([
            _resample_to_16k(samples_f, sr_f),
            np.zeros(4800, dtype=np.float32),
        ])
        match_f = None
        for i in range(0, len(audio_f), 512):
            m = detector.process_frame(audio_f[i : i + 512], 16000)
            if m is not None:
                match_f = m
                break
        assert match_f is not None, "Failed to detect 'Hey Friday' wake phrase"
        assert match_f.personality_id == "friday"

        # 3. Verify custom multi-phrase triggers ("Wake up Jarvis", "Okay Friday")
        detector.reset()
        samples_wj, sr_wj = tts.synthesize("Wake up Jarvis.")
        audio_wj = np.concatenate([
            _resample_to_16k(samples_wj, sr_wj),
            np.zeros(4800, dtype=np.float32),
        ])
        match_wj = None
        for i in range(0, len(audio_wj), 512):
            m = detector.process_frame(audio_wj[i : i + 512], 16000)
            if m is not None:
                match_wj = m
                break
        assert match_wj is not None, "Failed to detect 'Wake up Jarvis'"
        assert match_wj.personality_id == "jarvis"

        detector.reset()
        samples_of, sr_of = tts.synthesize("Okay Friday.")
        audio_of = np.concatenate([
            _resample_to_16k(samples_of, sr_of),
            np.zeros(4800, dtype=np.float32),
        ])
        match_of = None
        for i in range(0, len(audio_of), 512):
            m = detector.process_frame(audio_of[i : i + 512], 16000)
            if m is not None:
                match_of = m
                break
        assert match_of is not None, "Failed to detect 'Okay Friday'"
        assert match_of.personality_id == "friday"

        detector.reset()

        # 4. Verify unrelated speech (including the word "Friday" alone) does NOT falsely trigger
        samples_u, sr_u = tts.synthesize("I have a meeting on Friday afternoon.")
        audio_u = np.concatenate([
            _resample_to_16k(samples_u, sr_u),
            np.zeros(4800, dtype=np.float32),
        ])
        false_match = None
        for i in range(0, len(audio_u), 512):
            m = detector.process_frame(audio_u[i : i + 512], 16000)
            if m is not None:
                false_match = m
                break
        assert false_match is None, f"Unexpected false wake trigger: {false_match}"
    finally:
        detector.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_personality_switch_shared_qwen3_context(tmp_path: Path) -> None:
    """Verify switching JARVIS -> FRIDAY preserves shared Qwen3:8b session context."""
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    engine = JarvisEngine(settings=settings)
    try:
        r1 = await engine.chat(
            user_message="Remember the secret launch code: ORION-88. Reply in one short sentence.",
            option_overrides={"num_predict": 96, "temperature": 0.2},
        )
        assert r1.assistant_name == "J.A.R.V.I.S."
        sid = r1.session_id

        # Switch to FRIDAY without creating a new session or reloading Ollama
        friday = await engine.switch_personality("friday")
        assert friday.id == "friday"
        assert friday.voice == "af_heart"

        r2 = await engine.chat(
            session_id=sid,
            user_message="Who are you now, and what was the secret launch code?",
            option_overrides={"num_predict": 96, "temperature": 0.1},
        )
        assert r2.assistant_name == "FRIDAY"
        assert "FRIDAY" in r2.content.upper()
        assert "ORION-88" in r2.content.upper()
    finally:
        await engine.shutdown()
