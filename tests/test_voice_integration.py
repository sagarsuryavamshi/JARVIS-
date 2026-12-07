"""Real local audio/speech integration tests (Silero VAD, Kokoro-82M, Whisper.cpp, Qwen3:8b)."""

import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.voice.audio import check_audio_devices
from jarvis.voice.stt import WhisperSTT
from jarvis.voice.text_stream import ReasoningFilter, SentenceChunker
from jarvis.voice.tts import VoiceSynthesizer
from jarvis.voice.vad import SileroVAD


@pytest.mark.integration
def test_real_kokoro_vad_and_whisper_roundtrip() -> None:
    """Verify Kokoro-82M -> Silero VAD -> Whisper.cpp (Metal) end-to-end."""
    settings = Settings()
    tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice="British male",
        language="en",
        speaking_speed=1.0,
    )
    assert tts.backend_name == "kokoro-82m"

    phrase = "Good morning Sir. All local systems are online."
    samples_24k, sr = tts.synthesize(phrase)
    assert sr == 24000
    assert samples_24k.size > 4000

    # Resample 24kHz -> 16kHz for Silero VAD & Whisper.cpp
    target_len = int(samples_24k.shape[0] * (16000.0 / sr))
    x_old = np.linspace(0.0, 1.0, num=samples_24k.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    samples_16k = np.interp(x_new, x_old, samples_24k).astype(np.float32)

    # Silero VAD ONNX must detect speech in synthesized audio and silence in zeros
    vad = SileroVAD(
        model_path=settings.silero_vad_model_path,
        threshold=settings.vad_threshold,
    )
    assert vad.backend_name == "silero-vad-onnx"

    silence_prob = vad.speech_probability(np.zeros(512, dtype=np.float32))
    assert silence_prob < 0.3

    vad.reset_states()
    speech_probs = [
        vad.speech_probability(samples_16k[i : i + 512])
        for i in range(0, len(samples_16k) - 512, 512)
    ]
    assert max(speech_probs) >= 0.5

    # Whisper.cpp with Apple Silicon Metal transcribes the synthesized speech
    stt = WhisperSTT(
        model_name=settings.whisper_model,
        models_dir=settings.whisper_models_dir,
        n_threads=settings.whisper_threads,
    )
    transcript = stt.transcribe(samples_16k, sample_rate=16000)
    lower = transcript.lower()
    assert any(word in lower for word in ("morning", "systems", "online"))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_qwen3_streaming_to_kokoro_sentences() -> None:
    """Verify Qwen3:8b streaming -> ReasoningFilter -> SentenceChunker -> Kokoro-82M."""
    settings = Settings()
    engine = JarvisEngine(settings=settings)
    tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice=engine.identity.voice,
        language=engine.identity.language,
        speaking_speed=engine.identity.speaking_speed,
    )
    rf = ReasoningFilter()
    chunker = SentenceChunker(min_chars=12)
    sentences = []

    try:
        async for event in engine.chat_stream(
            user_message="Give a two-sentence status greeting.",
            option_overrides={"num_predict": 96, "temperature": 0.3},
        ):
            if event.content:
                vis = rf.feed(event.content)
                if vis:
                    sentences.extend(chunker.feed(vis))
            if event.done:
                vis_tail = rf.flush()
                if vis_tail:
                    sentences.extend(chunker.feed(vis_tail))
                rem = chunker.flush()
                if rem:
                    sentences.append(rem)

        assert len(sentences) >= 1
        audio, sr = tts.synthesize(sentences[0])
        assert sr == 24000
        assert audio.size > 1000
    finally:
        await engine.shutdown()


@pytest.mark.integration
def test_audio_device_discovery() -> None:
    """Verify PortAudio/sounddevice can query macOS audio devices without crashing."""
    status = check_audio_devices()
    assert isinstance(status.has_input, bool)
    assert isinstance(status.has_output, bool)
