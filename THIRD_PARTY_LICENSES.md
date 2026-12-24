# Third-Party Models & Dependency Licenses

This document tracks the open-source models and Python libraries used by J.A.R.V.I.S. / FRIDAY for future cross-platform desktop distribution (macOS, Windows, Linux).

## Local AI & Speech Models

| Component | Model / Asset | License | Notes |
| --- | --- | --- | --- |
| Core LLM | `qwen3:8b` (via Ollama) | Apache-2.0 | Downloaded locally via Ollama |
| Embeddings | `nomic-embed-text` (via Ollama) | Apache-2.0 | Downloaded locally via Ollama |
| Vision LLM | `qwen3-vl:4b` (via Ollama) | Apache-2.0 | Downloaded locally via Ollama |
| Speech-to-Text | `whisper.cpp` (`ggml-base.en.bin`) | MIT | OpenAI Whisper weights + MIT `whisper.cpp` |
| Text-to-Speech | `Kokoro-82M` (`kokoro-v1.0.onnx`) | Apache-2.0 | Local ONNX runtime |
| Voice Activity Detection | `Silero VAD` (`silero_vad.onnx`) | MIT | Local ONNX runtime |
| Wake-Word Detection | `Sherpa-ONNX` KWS Zipformer 3.3M | Apache-2.0 | Local ONNX runtime |
| Speaker Verification | `3D-Speaker` CAM++ (`3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx`) | Apache-2.0 | Local ONNX runtime |

## Core Python Dependencies

- `fastapi`, `uvicorn`, `starlette`, `pydantic`, `pydantic-settings`, `httpx`, `rich`, `numpy`, `psutil`, `send2trash`: MIT / BSD-3-Clause
- `sounddevice` (PortAudio), `pywhispercpp`, `kokoro-onnx`, `onnxruntime`, `sherpa-onnx`, `sentencepiece`: MIT / Apache-2.0
- `playwright` (Chromium browser automation): Apache-2.0
- `pyobjc-framework-Quartz`, `pyobjc-framework-Vision`, `pyobjc-framework-AVFoundation`, `pyobjc-framework-ScreenCaptureKit` (macOS-only adapters): MIT
- `pillow` (HPND), `opencv-python-headless` (Apache-2.0)
- `pypdf` (BSD-3-Clause), `python-docx` (MIT)

## Desktop UI & Markdown Rendering (Phase 9.6)

- `react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`, `katex`, `rehype-highlight`, `highlight.js`: MIT / BSD-3-Clause

## Desktop Graphics & 3D Assets (Phase 9.15)

- `three` (`0.187.0`), `@react-three/fiber` (`9.8.2`), `@react-three/drei` (`10.7.9`), `@react-three/postprocessing` (`3.2.2`), `postprocessing` (`6.39.6`), `simplex-noise` (`4.0.3`): MIT
- `desktop/public/hdri/studio_dark.hdr`: Original procedural studio softbox HDRI baked via Blender 5.3.1 (CC0 / Project-authored, 100% offline local asset)
- `desktop/public/models/JarvisCore_{high,medium,low}.glb`: Original 3D geometry generated with Blender 5.3.1 (`tools/blender/`)

## Distribution Privacy Guarantee

Private user data (`data/memory.db`, `data/conversations.db`, `data/attachments/`, `data/speaker_profile.json`, `data/browser_profile/`, `logs/audit.jsonl`, `.env`, `config/music_library.json`) is excluded from version control and must never be bundled into distributable installers. Every installation initializes an independent user data directory.
