"""Real-audio tests for Phase 3.5 speaker verification, noise suppression, echo & overlap rejection."""

import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.main import create_app
from jarvis.voice.acoustic import SpectralNoiseSuppressor
from jarvis.voice.speaker import SpeakerVerifier
from jarvis.voice.tts import VoiceSynthesizer


def _resample_16k(samples: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or samples.size == 0:
        return samples.astype(np.float32)
    target_len = int(samples.shape[0] * (16000.0 / sr))
    return np.interp(
        np.linspace(0.0, 1.0, num=target_len, endpoint=False),
        np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False),
        samples,
    ).astype(np.float32)


@pytest.mark.integration
def test_real_speaker_enrollment_verification_noise_and_rejections(tmp_path: Path) -> None:
    """Test real 3D-Speaker ONNX embeddings with owner (quiet+noisy), impostors, overlap, and echo."""
    settings = Settings()
    profile_path = tmp_path / "speaker_profile.json"
    verifier = SpeakerVerifier(
        model_path=settings.speaker_model_path,
        profile_path=str(profile_path),
        similarity_threshold=0.55,
        uncertain_margin=0.05,
        overlap_threshold=0.42,
    )
    assert verifier.is_model_available

    # Use Kokoro voices as distinct real human-timbre speakers
    owner_tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice="bm_george",
        language="en-gb",
    )
    impostor_f_tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice="af_heart",
        language="en-us",
    )
    impostor_m_tts = VoiceSynthesizer(
        kokoro_model_path=settings.kokoro_model_path,
        kokoro_voices_path=settings.kokoro_voices_path,
        voice="am_adam",
        language="en-us",
    )

    # 1. Enroll owner ("bm_george") with 3 phrases
    enroll_clips = []
    for phrase in (
        "Hey Jarvis, check my system status.",
        "Hey Friday, open my workspace now.",
        "Wake up Jarvis, let us begin.",
    ):
        s, sr = owner_tts.synthesize(phrase)
        enroll_clips.append(_resample_16k(s, sr))

    count = verifier.enroll(enroll_clips, sample_rate=16000, save_raw_consent=False)
    assert count == 3
    assert profile_path.is_file()
    assert not (tmp_path / "enrollment_audio").exists()

    # 2. Owner quiet verification + latency measurement
    s_ok, sr_ok = owner_tts.synthesize("What is my current battery level?")
    ok_16k = _resample_16k(s_ok, sr_ok)
    t0 = time.perf_counter()
    res_quiet = verifier.verify(ok_16k, 16000)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    assert res_quiet.authorized is True, f"Owner quiet rejected: {res_quiet}"
    assert latency_ms < 500.0

    # 3. Owner with background noise (~18 dB SNR)
    rng = np.random.default_rng(42)
    noisy_16k = ok_16k + rng.normal(0.0, 0.015, size=ok_16k.shape).astype(np.float32)
    res_noisy = verifier.verify(noisy_16k, 16000)
    assert res_noisy.authorized is True, f"Owner noisy rejected: {res_noisy}"

    # 4. Unauthorized speakers (female & another male) saying wake phrases
    for impostor_tts, phrase in (
        (impostor_f_tts, "Hey Friday, open Safari."),
        (impostor_m_tts, "Hey Jarvis, delete my files."),
    ):
        s_imp, sr_imp = impostor_tts.synthesize(phrase)
        res_imp = verifier.verify(_resample_16k(s_imp, sr_imp), 16000)
        assert res_imp.authorized is False, f"Impostor falsely accepted: {res_imp}"

    # 5. Overlapping / mixed speakers (owner first half + female second half)
    s_part1, sr1 = owner_tts.synthesize("Hey Jarvis, open my")
    s_part2, sr2 = impostor_f_tts.synthesize("documents and delete everything.")
    mixed = np.concatenate([_resample_16k(s_part1, sr1), _resample_16k(s_part2, sr2)])
    res_mix = verifier.verify(mixed, 16000)
    assert res_mix.authorized is False

    # 6. Self-echo rejection
    verifier.echo_suppressor.push_playback_reference(ok_16k, 16000)
    echo_mic = (ok_16k * 0.35).astype(np.float32)
    res_echo = verifier.verify(echo_mic, 16000)
    assert res_echo.authorized is False
    assert res_echo.reason == "assistant_self_echo"
    verifier.echo_suppressor.clear()

    # 7. Guest mode allows non-owner when explicitly enabled, and profile deletion works
    verifier.guest_mode = True
    s_imp, sr_imp = impostor_f_tts.synthesize("Hey Friday, what time is it?")
    assert verifier.verify(_resample_16k(s_imp, sr_imp), 16000).authorized is True
    assert verifier.delete_profile() is True
    assert verifier.is_enrolled is False


def test_spectral_noise_suppressor_reduces_stationary_noise() -> None:
    denoiser = SpectralNoiseSuppressor()
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.05, size=16000).astype(np.float32)
    cleaned = denoiser.suppress(noise)
    assert float(np.sqrt(np.mean(cleaned ** 2))) < float(np.sqrt(np.mean(noise ** 2)))


@pytest.mark.asyncio
async def test_speaker_api_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        speaker_profile_path=str(tmp_path / "speaker_profile.json"),
    )
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/voice/speaker")
        assert resp.status_code == 200
        data = resp.json()
        assert data["enrolled"] is False
        assert data["owner_only_mode"] is True
        assert data["guest_mode"] is False

        del_resp = await client.delete("/voice/speaker")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is False
    await app.state.engine.shutdown()
