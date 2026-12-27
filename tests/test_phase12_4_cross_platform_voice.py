"""Phase 12.4 — Cross-Platform Voice Intelligence tests (no downloads, no real hardware required)."""

from __future__ import annotations

import asyncio
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from jarvis.core.preferences import MicWakeWordSettings, VoiceAudioSettings
from jarvis.platform.adapters import LinuxPlatformAdapter, MacOSPlatformAdapter, WindowsPlatformAdapter
from jarvis.platform.audio_backend import (
    AudioDeviceDescriptor,
    MicrophoneOwnerCoordinator,
    check_audio_permission_status,
    enumerate_portaudio_devices,
    get_microphone_coordinator,
    preferred_host_api_order,
    prepare_pcm_for_asr,
    resolve_preferred_audio_device,
)
from jarvis.platform.detection import build_platform_info
from jarvis.voice.audio import (
    AudioDeviceError,
    InterruptibleAudioPlayer,
    MicrophoneBusyError,
    MicrophoneDisconnectedError,
    MicrophonePermissionError,
    MicrophoneStream,
    check_audio_devices,
)
from jarvis.voice.stt import ASRBackendDescriptor, WhisperSTT, WhisperSTTError, inspect_asr_runtime_compatibility
from jarvis.voice.tts import (
    KokoroTTSProvider,
    MacOSSayTTSProvider,
    VoiceSynthesizer,
    WindowsSapiTTSProvider,
)
from jarvis.voice.vad import SileroVAD
from jarvis.voice.wakeword import WakeWordDetector


def _make_fake_sd(devices_list, hostapis_list, default_in=0, default_out=1):
    sd = MagicMock()
    sd.default = SimpleNamespace(device=(default_in, default_out))
    sd.query_hostapis.return_value = hostapis_list
    sd.query_devices.side_effect = (
        lambda device=None, kind=None: (
            devices_list[device]
            if isinstance(device, int) and 0 <= device < len(devices_list)
            else (
                devices_list[default_in]
                if kind == "input" and default_in is not None
                else (devices_list[default_out] if kind == "output" and default_out is not None else devices_list)
            )
        )
    )
    return sd


def test_01_platform_adapters_expose_audio_interfaces() -> None:
    mac = MacOSPlatformAdapter(build_platform_info(os_name="Darwin", machine="arm64"))
    win = WindowsPlatformAdapter(build_platform_info(os_name="Windows", machine="AMD64"))
    lin = LinuxPlatformAdapter(build_platform_info(os_name="Linux", machine="x86_64"))

    assert mac.get_preferred_audio_backends() == ("core audio",)
    assert win.get_preferred_audio_backends()[0] == "windows wasapi"
    assert "pipewire" in lin.get_preferred_audio_backends()
    assert "microphone" in win.check_all_permissions()
    assert "microphone" in lin.check_all_permissions()


def test_02_windows_wasapi_preferred_over_mme_for_same_device() -> None:
    hostapis = [{"name": "MME"}, {"name": "Windows WASAPI"}]
    devs = [
        {"name": "Blue Yeti USB Mic", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 44100.0},
        {"name": "Blue Yeti USB Mic", "hostapi": 1, "max_input_channels": 2, "max_output_channels": 0, "default_samplerate": 48000.0},
    ]
    sd = _make_fake_sd(devs, hostapis, default_in=0, default_out=None)
    enumerated = enumerate_portaudio_devices(kind="input", sd_module=sd)
    res = resolve_preferred_audio_device(
        enumerated,
        kind="input",
        preferred="Blue Yeti USB Mic",
        os_family="windows",
    )
    assert res.device is not None
    assert res.source == "user_selected"
    assert res.device.index == 1
    assert res.device.host_api == "Windows WASAPI"
    assert res.device.device_category == "usb"


def test_03_never_blindly_picks_first_virtual_device() -> None:
    devs = [
        AudioDeviceDescriptor(0, "input:blackhole:2", "BlackHole 2ch", "input", "Core Audio", 2, 48000, False, "virtual"),
        AudioDeviceDescriptor(1, "input:macbook_pro_microphone:1", "MacBook Pro Microphone", "input", "Core Audio", 1, 48000, True, "builtin"),
    ]
    res = resolve_preferred_audio_device(devs, kind="input", preferred=None, auto_fallback=False, os_family="macos")
    assert res.device is not None
    assert res.source == "system_default"
    assert res.device.name == "MacBook Pro Microphone"


def test_04_unplugged_explicit_mic_blocks_silent_switch_when_autofallback_disabled() -> None:
    devs = [
        AudioDeviceDescriptor(0, "input:realtek:1", "Realtek Microphone Array", "input", "Windows WASAPI", 1, 48000, True, "builtin"),
    ]
    res = resolve_preferred_audio_device(
        devs,
        kind="input",
        preferred="AirPods Pro Hands-Free",
        auto_fallback=False,
        os_family="windows",
    )
    assert res.device is None
    assert res.source == "unavailable"
    assert res.requires_user_notice is True
    assert "AirPods Pro" in res.reason


def test_05_unplugged_explicit_mic_uses_default_when_autofallback_enabled() -> None:
    devs = [
        AudioDeviceDescriptor(0, "input:realtek:1", "Realtek Microphone Array", "input", "Windows WASAPI", 1, 48000, True, "builtin"),
    ]
    res = resolve_preferred_audio_device(
        devs,
        kind="input",
        preferred="AirPods Pro Hands-Free",
        auto_fallback=True,
        os_family="windows",
    )
    assert res.device is not None
    assert res.source == "auto_fallback"
    assert res.requires_user_notice is True
    assert res.device.name == "Realtek Microphone Array"


def test_06_device_hotplug_reconnect_restores_explicit_selection() -> None:
    before = [
        AudioDeviceDescriptor(0, "input:builtin:1", "Built-in Mic", "input", "Windows WASAPI", 1, 48000, True, "builtin"),
    ]
    res_disconnected = resolve_preferred_audio_device(before, kind="input", preferred="WH-1000XM5", auto_fallback=False)
    assert res_disconnected.source == "unavailable"

    reconnected = before + [
        AudioDeviceDescriptor(2, "input:wh_1000xm5:1", "WH-1000XM5", "input", "Windows WASAPI", 1, 16000, False, "bluetooth"),
    ]
    res_reconnected = resolve_preferred_audio_device(reconnected, kind="input", preferred="WH-1000XM5", auto_fallback=False)
    assert res_reconnected.source == "user_selected"
    assert res_reconnected.device is not None
    assert res_reconnected.device.device_category == "bluetooth"


def test_07_device_categories_cover_usb_wired_bluetooth_builtin() -> None:
    hostapis = [{"name": "Windows WASAPI"}]
    devs = [
        {"name": "MacBook Built-in Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000},
        {"name": "Logitech Wired Headset", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 44100},
        {"name": "AirPods Pro Bluetooth", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000},
        {"name": "Shure MV7 USB", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 48000},
    ]
    sd = _make_fake_sd(devs, hostapis, default_in=0, default_out=None)
    items = enumerate_portaudio_devices(kind="input", sd_module=sd)
    cats = {d.name: d.device_category for d in items}
    assert cats["MacBook Built-in Mic"] == "builtin"
    assert cats["Logitech Wired Headset"] == "wired"
    assert cats["AirPods Pro Bluetooth"] == "bluetooth"
    assert cats["Shure MV7 USB"] == "usb"


@pytest.mark.asyncio
async def test_08_single_mic_owner_coordinator_prevents_duplicate_capture() -> None:
    coord = MicrophoneOwnerCoordinator()
    ok1, _ = coord.acquire("voice_pipeline")
    ok2, reason2 = coord.acquire("settings_mic_test")
    assert ok1 is True
    assert ok2 is False
    assert "voice_pipeline" in (reason2 or "")
    coord.release("voice_pipeline")
    ok3, _ = coord.acquire("settings_mic_test")
    assert ok3 is True
    coord.release("settings_mic_test")


def test_09_prepare_pcm_for_asr_stereo_resampling_and_safety() -> None:
    # 48kHz stereo sine -> 16kHz mono exact factor decimation + clipping guard
    t = np.linspace(0.0, 0.1, 4800, endpoint=False, dtype=np.float32)
    stereo = np.column_stack([np.sin(2 * np.pi * 440 * t) * 1.5, np.sin(2 * np.pi * 440 * t) * 0.5]).astype(np.float32)
    stereo[10, 0] = np.nan
    out = prepare_pcm_for_asr(stereo, src_sample_rate=48000, target_sample_rate=16000, clip_peak=True)
    assert out.ndim == 1
    assert out.shape[0] == 1600
    assert np.all(np.isfinite(out))
    assert float(np.max(np.abs(out))) <= 1.0001

    # 44.1kHz -> 16kHz non-integer resample
    in_44 = np.ones(4410, dtype=np.float32) * 0.25
    out_44 = prepare_pcm_for_asr(in_44, src_sample_rate=44100, target_sample_rate=16000)
    assert abs(out_44.shape[0] - 1600) <= 1


def test_10_asr_runtime_compatibility_matrix() -> None:
    mac_desc = inspect_asr_runtime_compatibility(os_family="macos", architecture="arm64")
    assert isinstance(mac_desc, ASRBackendDescriptor)
    assert mac_desc.preferred_compute_backend == "apple_metal"
    assert "hinglish" in mac_desc.supported_languages

    win_cpu = inspect_asr_runtime_compatibility(os_family="windows", architecture="x64", gpu_vendor="")
    assert win_cpu.preferred_compute_backend == "cpu"

    with patch("jarvis.voice.stt.importlib.util.find_spec", return_value=object()):
        win_nv = inspect_asr_runtime_compatibility(os_family="windows", architecture="x64", gpu_vendor="nvidia")
        assert win_nv.preferred_compute_backend == "cuda"
        win_amd = inspect_asr_runtime_compatibility(os_family="windows", architecture="x64", gpu_vendor="amd")
        assert win_amd.preferred_compute_backend == "vulkan"


def test_11_vaani_asr_preserves_english_hindi_hinglish_transcripts() -> None:
    stt = WhisperSTT(model_name="vaani-1-asr", models_dir="models/whisper", language="en")
    fake_model = MagicMock()
    captured_kwargs = {}

    def _fake_transcribe(samples, **kwargs):
        captured_kwargs.update(kwargs)
        return [SimpleNamespace(text="Chrome open karo aur Python search karo [BLANK_AUDIO]")]

    fake_model.transcribe.side_effect = _fake_transcribe
    stt._model = fake_model

    res = stt.transcribe_with_details(np.ones(1600, dtype=np.float32) * 0.1, sample_rate=16000)
    # Vaani-1 must keep auto-detection ("") rather than forcing English translation
    assert captured_kwargs["language"] == ""
    assert res["raw_text"] == "Chrome open karo aur Python search karo [BLANK_AUDIO]"
    assert res["text"] == "Chrome open karo aur Python search karo"


def test_12_stt_missing_model_raises_portable_error(tmp_path: Path) -> None:
    stt = WhisperSTT(model_name="vaani-1-asr", models_dir=str(tmp_path))
    with patch.dict(sys.modules, {"pywhispercpp": SimpleNamespace(model=SimpleNamespace(Model=MagicMock())), "pywhispercpp.model": SimpleNamespace(Model=MagicMock())}):
        with pytest.raises(WhisperSTTError) as exc_info:
            stt.load()
        assert "not found" in str(exc_info.value).lower()


def test_13_mlx_tts_providers_gated_to_apple_silicon(tmp_path: Path) -> None:
    fake_py = tmp_path / "python"
    fake_py.write_text("", encoding="utf-8")
    qwen_dir = tmp_path / "qwen3"
    qwen_dir.mkdir()
    cb_dir = tmp_path / "cb"
    cb_dir.mkdir()

    synth = VoiceSynthesizer(
        qwen3_tts_model_path=str(qwen_dir),
        chatterbox_model_path=str(cb_dir),
        tts_worker_python=str(fake_py),
    )
    with patch("jarvis.voice.tts.sys.platform", "win32"), patch("jarvis.voice.tts._platform.machine", return_value="AMD64"):
        assert synth.qwen_provider.is_available() is False
        assert synth.chatterbox_provider.is_available() is False
        assert synth.macos_provider.is_available() is False
        assert synth.windows_provider.is_available() is True

    with patch("jarvis.voice.tts.sys.platform", "linux"), patch("jarvis.voice.tts._platform.machine", return_value="x86_64"):
        assert synth.qwen_provider.is_available() is False
        assert synth.chatterbox_provider.is_available() is False
        assert synth.windows_provider.is_available() is False


def test_14_windows_selects_kokoro_primary_preserving_jarvis_friday_voices(tmp_path: Path) -> None:
    k_model = tmp_path / "kokoro.onnx"
    k_voices = tmp_path / "voices.bin"
    k_model.write_bytes(b"onnx")
    k_voices.write_bytes(b"bin")

    synth = VoiceSynthesizer(
        kokoro_model_path=str(k_model),
        kokoro_voices_path=str(k_voices),
        tts_engine="auto",
    )
    synth.kokoro_provider.is_available = lambda: True  # type: ignore[method-assign]
    synth.kokoro_provider._kokoro = MagicMock()
    synth.kokoro_provider._loaded = True
    synth.kokoro_provider._kokoro.create.return_value = (np.ones(2400, dtype=np.float32) * 0.2, 24000)

    with patch("jarvis.voice.tts.sys.platform", "win32"), patch("jarvis.voice.tts._platform.machine", return_value="AMD64"):
        synth.configure_voice("bm_george", "en", 1.0, personality_id="jarvis")
        res_j = synth.synthesize_with_details("Good morning Sir, systems online.")
        assert res_j.engine == "kokoro-82m"
        assert synth.kokoro_provider._kokoro.create.call_args.kwargs["voice"] == "bm_george"

        synth.configure_voice("af_heart", "en", 1.0, personality_id="friday")
        res_f = synth.synthesize_with_details("Systems ready.")
        assert res_f.engine == "kokoro-82m"
        assert synth.kokoro_provider._kokoro.create.call_args.kwargs["voice"] == "af_heart"


def test_15_windows_sapi_provider_synthesizes_clean_pcm(tmp_path: Path) -> None:
    provider = WindowsSapiTTSProvider()
    assert provider.is_available() is (sys.platform == "win32")

    def _fake_ps_run(cmd, capture_output=False, text=False, check=False):
        # Extract temp wav path referenced inside PowerShell command
        ps_cmd = cmd[-1]
        marker = "SetOutputToWaveFile('"
        start = ps_cmd.index(marker) + len(marker)
        wav_path = ps_cmd[start : ps_cmd.index("'", start)]
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            wf.writeframes((np.ones(2205, dtype=np.int16) * 1000).tobytes())
        return SimpleNamespace(returncode=0, stderr="")

    with (
        patch("jarvis.voice.tts.sys.platform", "win32"),
        patch.dict(sys.modules, {"win32com": None, "win32com.client": None}),
        patch("jarvis.voice.tts.shutil.which", return_value="powershell.exe"),
        patch("jarvis.voice.tts.subprocess.run", side_effect=_fake_ps_run),
    ):
        assert provider.is_available() is True
        pcm, sr = provider.synthesize("Windows systems ready", voice="jarvis", language="en", speed=1.0, volume=1.0)
        assert sr == 22050
        assert pcm.dtype == np.float32
        assert pcm.shape[0] == 2205


def test_16_audio_player_prevents_bluetooth_speaker_leakage_and_afplay_on_windows() -> None:
    devs = [
        {"name": "Realtek Speakers", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2, "default_samplerate": 48000},
    ]
    sd = _make_fake_sd(devs, [{"name": "Windows WASAPI"}], default_in=None, default_out=0)
    player = InterruptibleAudioPlayer(output_device="Sony WH-1000XM5", auto_fallback=False)
    with patch.dict(sys.modules, {"sounddevice": sd}), patch("jarvis.voice.audio.sys.platform", "win32"):
        with pytest.raises(AudioDeviceError) as exc_info:
            player._resolve_target_output_device(sd)
        assert "Sony WH-1000XM5" in str(exc_info.value)

        # Even if fallback is called directly on win32 with auto_fallback=False, never leak to speaker or invoke afplay
        with pytest.raises(AudioDeviceError):
            player._play_via_platform_fallback(np.ones(100, dtype=np.float32), 16000)


def test_17_wakeword_vad_portable_and_self_activation_protected() -> None:
    # Verify WakeWordDetector and SileroVAD never hardcode macOS-only imports on Windows
    with patch("jarvis.platform.detection.detect_platform_info", return_value=build_platform_info(os_name="Windows", machine="AMD64")):
        vad = SileroVAD(model_path="models/vad/silero_vad.onnx")
        kws = WakeWordDetector(model_dir="models/kws/missing")
        assert vad is not None
        assert kws.is_available is False

    # Verify VoicePipeline.capture_utterance skips frames during player playback (echo / self-activation guard)
    from jarvis.config import Settings
    from jarvis.voice.pipeline import VoicePipeline

    fake_engine = MagicMock()
    fake_engine.active_personality = SimpleNamespace(
        id="jarvis", assistant_name="J.A.R.V.I.S.", voice="bm_george", language="en",
        speaking_speed=1.0, macos_fallback_voice="Daniel", greeting="Hello.", wake_phrase="Hey Jarvis",
    )
    fake_engine.capabilities = SimpleNamespace(speech_output=None)

    fake_mic = MagicMock()
    frames = iter([np.ones(512, dtype=np.float32) * 0.5, None])

    async def _read_frame(timeout=0.25):
        return next(frames, None)

    fake_mic.read_frame = _read_frame
    fake_mic.flush = MagicMock()

    fake_player = MagicMock()
    fake_player.is_playing = True
    fake_player.last_stopped_at = 0.0

    fake_vad = MagicMock()
    fake_vad.is_speech.return_value = True

    pipe = VoicePipeline(
        fake_engine,
        Settings(mic_device=None, output_device=None, post_speech_echo_guard_ms=350),
        stt=MagicMock(),
        tts=MagicMock(),
        vad=fake_vad,
        mic=fake_mic,
        player=fake_player,
        wake_detector=MagicMock(),
        speaker_verifier=MagicMock(),
    )
    res = asyncio.run(pipe.capture_utterance(inactivity_timeout=0.02))
    assert res is None
    assert fake_vad.is_speech.call_count == 0


@pytest.mark.asyncio
async def test_18_pipeline_recover_microphone_bounded_never_loops() -> None:
    from jarvis.config import Settings
    from jarvis.voice.pipeline import VoicePipeline

    fake_engine = MagicMock()
    fake_engine.active_personality = SimpleNamespace(
        id="jarvis", assistant_name="J.A.R.V.I.S.", voice="bm_george", language="en",
        speaking_speed=1.0, macos_fallback_voice="Daniel", greeting="Hello.", wake_phrase="Hey Jarvis",
    )
    fake_engine.capabilities = SimpleNamespace(speech_output=None)

    fake_mic = MagicMock()
    start_calls = 0

    async def _fail_start():
        nonlocal start_calls
        start_calls += 1
        raise MicrophoneDisconnectedError("USB Mic unplugged")

    async def _stop():
        return None

    fake_mic.start = _fail_start
    fake_mic.stop = _stop

    pipe = VoicePipeline(
        fake_engine,
        Settings(),
        stt=MagicMock(),
        tts=MagicMock(),
        vad=MagicMock(),
        mic=fake_mic,
        player=MagicMock(),
        wake_detector=MagicMock(),
        speaker_verifier=MagicMock(),
    )
    with patch("jarvis.voice.pipeline.asyncio.sleep", return_value=None):
        with pytest.raises(MicrophoneDisconnectedError):
            await pipe._recover_microphone(MicrophoneDisconnectedError("USB Mic unplugged"))
    assert start_calls == 3

    with pytest.raises(MicrophonePermissionError):
        await pipe._recover_microphone(MicrophonePermissionError("Denied by Windows Settings"))


@pytest.mark.asyncio
async def test_19_pipeline_tts_failure_falls_back_to_text_and_releases_resources() -> None:
    from jarvis.config import Settings
    from jarvis.voice.pipeline import VoicePipeline

    fake_engine = MagicMock()
    fake_engine.active_personality = SimpleNamespace(
        id="jarvis", assistant_name="J.A.R.V.I.S.", voice="bm_george", language="en",
        speaking_speed=1.0, macos_fallback_voice="Daniel", greeting="Hello.", wake_phrase="Hey Jarvis",
    )
    fake_engine.capabilities = SimpleNamespace(speech_output=None)

    transcripts = []
    fake_mic = MagicMock()
    fake_mic.flush = MagicMock()

    async def _stop_mic():
        return None

    fake_mic.stop = _stop_mic

    fake_tts = MagicMock()
    fake_tts.synthesize.side_effect = RuntimeError("Audio device lost during TTS")

    fake_kws = MagicMock()
    pipe = VoicePipeline(
        fake_engine,
        Settings(),
        stt=MagicMock(),
        tts=fake_tts,
        vad=MagicMock(),
        mic=fake_mic,
        player=MagicMock(),
        wake_detector=fake_kws,
        speaker_verifier=MagicMock(),
        on_transcript=lambda r, t: transcripts.append((r, t)),
    )
    # _speak_short must not crash when TTS raises
    await pipe._speak_short("Test text fallback.")
    pipe.record_stage_latency("asr_ms", 18.4)
    assert pipe.get_stage_latencies_ms()["asr_ms"] == 18.4

    await pipe.shutdown_resources()
    fake_kws.close.assert_called_once()
    fake_tts.release_memory.assert_called_once()


def test_20_preferences_and_routes_mic_test_and_status_integration() -> None:
    mic_cfg = MicWakeWordSettings()
    voice_cfg = VoiceAudioSettings()
    assert mic_cfg.auto_fallback_device is False
    assert voice_cfg.auto_fallback_device is False

    # Verify Windows permission helper cleanly identifies Windows settings URI without throwing on macOS
    win_perm = check_audio_permission_status("windows")
    assert win_perm["backend"] == "wasapi"
    assert win_perm["settings_url"] == "ms-settings:privacy-microphone"

    # Verify MicrophoneStream releases global lock even if sounddevice InputStream raises on start
    async def _check_lock_cleanup() -> None:
        bad_sd = MagicMock()
        bad_sd.query_hostapis.return_value = [{"name": "Windows WASAPI"}]
        bad_sd.query_devices.return_value = [
            {"name": "Mic", "hostapi": 0, "max_input_channels": 1, "max_output_channels": 0, "default_samplerate": 16000},
        ]
        bad_sd.default = SimpleNamespace(device=(0, None))
        bad_sd.InputStream.side_effect = RuntimeError("device busy")

        stream = MicrophoneStream(device=None, owner_id="test_probe")
        with patch.dict(sys.modules, {"sounddevice": bad_sd}):
            with pytest.raises(AudioDeviceError):
                await stream.start()
        assert get_microphone_coordinator().current_owner is None

    asyncio.run(_check_lock_cleanup())
