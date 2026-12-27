# J.A.R.V.I.S. / FRIDAY — Local-First Personal AI Assistant

**Completed Phases: 1 (Core Intelligence), Dynamic Identity, 2 (Real-Time Voice), 3 (Multi-Personality & Wake Word), 3.5 (Speaker Verification), 4 (System Control & Tools), 5 (Permanent Memory), 6 (Autonomous Agent), 7 & 7.5 (Vision & Unified Voice/Text), 9.1–9.12 (Full Desktop Experience, Floating Assistant, Dashboards, Personalization, Standalone macOS App, Adaptive Thinking + Vaani-1 ASR, and Natural Multilingual Voice System), 10.1–10.4 + 10.6–10.10 (Browser Control, Web Research, Webpage Reading, Element Interaction, Downloads, Chrome Tabs, Automated Research, Security & Optimization), 11.1–11.8 (Task Planning, Multi-Agent Architecture, Delegation, Cross-App Workflows, Self-Correction & Recovery, Contextual Continuity, Live Task Verification, and Stabilization), and 12.1–12.10 (Cross-Platform Architecture, Windows App & System Controls, Cross-Platform Voice & Vision, Hardware Intelligence, Adaptive Model Selection, Permission Management, Cross-Platform Desktop & Linux Support, and Final Cross-Platform Optimization).** *(Phases 8, 9.5, V2-deferred Phase 10.5 + Chrome Extension, and Phase 13 packaging/installers remain excluded.)*

J.A.R.V.I.S. is a 100% local-first personal AI assistant architected for **macOS (Apple Silicon & Intel)**, **Windows (x64 & ARM64)**, and **Linux (x64 & ARM64)** using Python 3.12, FastAPI, Tauri 2 + React, and local AI runtimes (`Ollama`, `Vaani-1 ASR` / `whisper.cpp`, `Kokoro-82M`, `Silero VAD`, `Sherpa-ONNX`, plus `Qwen3-TTS 0.6B` & `Chatterbox Multilingual v3` on Apple Silicon MLX). There are **zero paid or external API dependencies**.

---

## Architecture Overview

```
                     ┌──────────────────────────────┐
                     │   Clients (Terminal CLI /    │
                     │   HTTP / SSE / Future Voice) │
                     └──────────────┬───────────────┘
                                    │
                     ┌──────────────▼───────────────┐
                     │     FastAPI Backend          │
                     │  /health /chat /chat/stream  │
                     │  /sessions/*  /config        │
                     └──────────────┬───────────────┘
                                    │
                     ┌──────────────▼───────────────┐
                     │        JarvisEngine          │
                     │  • System Prompt / Persona   │
                     │  • Session & Token Windowing │
                     │  • CapabilityRegistry (Ph2+) │
                     └──────┬───────────────┬───────┘
                            │               │
           ┌────────────────▼───┐       ┌───▼──────────────────────────┐
           │   OllamaClient     │       │   jarvis/interfaces/         │
           │  Local REST +      │       │   (Phase 2+ Contracts Only)  │
           │  NDJSON Streaming  │       │   • VoiceInput / SpeechOutput│
           └────────┬───────────┘       │   • AutomationTool / Vision  │
                    │                   │   • MemoryStore / TaskExec   │
           ┌────────▼───────────┐       └──────────────────────────────┘
           │  Ollama (Local)    │
           │  qwen3:8b (Q4_K_M) │
           └────────────────────┘
```

### 16 GB Unified Memory Tuning
- **Model**: `qwen3:8b` (~5.2 GB weights in Q4_K_M quantization).
- **Context Window (`JARVIS_OLLAMA_NUM_CTX=8192`)**: Balances multi-turn reasoning depth with a compact KV cache so macOS + model + KV cache fit comfortably within 16 GB unified memory without swap thrashing.
- **Sliding History Budget (`JARVIS_MAX_HISTORY_TOKENS=6000`)**: Preserves the system prompt and recent turns while leaving ~2,000 tokens for prompt framing and generation (`JARVIS_OLLAMA_NUM_PREDICT=1024`).
- **Keep-Alive (`JARVIS_OLLAMA_KEEP_ALIVE=10m`)**: Keeps the model warm during active conversations and releases memory after 10 minutes of inactivity.

---

## Project Structure

```
JARVIS/
├── .env.example              # Configurable environment variables
├── .gitignore
├── pytest.ini
├── requirements.txt
├── run_cli.py                # Terminal chat launcher
├── jarvis/
│   ├── config.py             # Pydantic settings & 16GB-optimized defaults
│   ├── logging_config.py     # Structured logging
│   ├── main.py               # FastAPI app & lifespan checks
│   ├── api/
│   │   ├── routes.py         # REST & SSE streaming endpoints
│   │   └── schemas.py        # Request/response models
│   ├── cli/
│   │   └── chat.py           # Rich terminal chat interface
│   ├── core/
│   │   ├── engine.py         # Core intelligence engine
│   │   ├── ollama_client.py  # Async local Ollama client (bypasses HTTP proxies)
│   │   └── session.py        # Session & token-aware context manager
│   ├── interfaces/           # Abstract protocols for Phase 2+ subsystems
│   │   ├── base.py
│   │   └── registry.py
│   └── personality/
│       └── __init__.py       # JARVIS persona & dynamic system prompt
└── tests/
    ├── test_config.py
    ├── test_session.py
    ├── test_api.py
    └── test_ollama_integration.py
```

---

## Quick Start

### 1. Prerequisites
- macOS with Apple Silicon (Python 3.12+)
- [Ollama](https://ollama.com/) installed and running (`ollama serve`)
- `qwen3:8b` pulled locally (`ollama pull qwen3:8b`)
- **macOS Permissions** (in **System Settings > Privacy & Security** for your Terminal/IDE):
  - **Microphone**: required for `--voice` and `--standby`
  - **Accessibility & Automation**: required for window management, shortcuts, and AppleScript app control
  - **Screen Recording**: required for `capture_screenshot`

### 2. Environment Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional for isolated Playwright Chromium if Google Chrome is not installed:
playwright install chromium
```

### 3. Run Text or Voice Mode
Text mode (streaming):
```bash
python run_cli.py
```

Real-time local voice mode (Silero VAD + Whisper.cpp Metal + Qwen3:8b + Kokoro-82M):
```bash
python run_cli.py --voice
```
*(You can also type `/voice` inside text mode to switch into voice mode in the same session.)*

Always-ready multi-personality standby mode (Sherpa-ONNX KWS listening for `"Hey Jarvis"` / `"Hey Friday"`):
```bash
python run_cli.py --standby
```

### 4. Multi-Personality & Local Overrides (`config/personalities.json` & `config/*.local.json`)
Personalities are stored in `config/personalities.json` with two defaults (**J.A.R.V.I.S.** with `bm_george` / cyan blue `#38BDF8`, and **FRIDAY** with `af_heart` / rose pink `#F472B6`). Both share the single `qwen3:8b` model, memory database, tools, and active conversation context. To keep personal names and preferences out of Git commits, create gitignored local override files (`config/identity.local.json` and `config/personalities.local.json`)—both `IdentityManager` and `PersonalityRegistry` automatically load and persist runtime updates to `*.local.json` when present.

### 5. macOS Background Operation (LaunchAgent)
Install and manage the optional user-level LaunchAgent (`~/Library/LaunchAgents/com.jarvis.assistant.plist`):
```bash
python run_cli.py service install    # Install & enable launch at login
python run_cli.py service start      # Start background standby + API server
python run_cli.py service status     # Check LaunchAgent & daemon status
python run_cli.py service mute       # Mute standby microphone
python run_cli.py service unmute     # Unmute standby microphone
python run_cli.py service restart    # Restart background service
python run_cli.py service stop       # Stop background service
python run_cli.py service uninstall  # Unload and remove LaunchAgent
```

### 6. Phase 4: Native macOS Control & Tool Registry
Both **J.A.R.V.I.S.** and **FRIDAY** share a schema-validated `ToolRegistry` wired into Ollama's native function calling (`qwen3:8b`):
- **macOS Automation** (`jarvis/tools/macos.py` & `jarvis/tools/timers.py`): `manage_application` (all `/Applications`, `/System/Applications`, Utilities, CoreServices, subfolders & Spotlight with alias/typo matching + `NSWorkspace` verification), `open_item`, `system_audio_display` (Apple Silicon `DisplayServices` brightness 0–100% + verified volume/mute), `system_connectivity` (Wi-Fi, isolated `IOBluetooth`, AirDrop `DiscoverableMode`, Dark Mode), `manage_timer_alarm` (persistent SQLite timers & alarms with macOS notifications & `Glass.aiff` chimes), `get_system_info`, `media_control`, `window_shortcut`, `power_action`, `capture_screenshot`
- **File Management** (`jarvis/tools/files.py`): `search_files`, `read_file_content`, `manage_file` (uses Trash via `send2trash`), `organize_downloads`
- **Browser Automation** (`jarvis/tools/browser.py`): `web_search`, `browser_action` (isolated Playwright profile in `data/browser_profile/`)
- **Developer Tools** (`jarvis/tools/developer.py`): `open_vscode`, `git_status`, `run_dev_command`, `manage_dev_server`
- **Security & Approvals** (`jarvis/tools/security.py`): `SAFE`, `CONFIRMATION_REQUIRED` (single-use argument-bound approvals), and `BLOCKED` risk levels, global emergency stop (`"Emergency stop"` / `POST /tools/emergency-stop`), path sandboxing, and redacted local audit logs (`logs/audit.jsonl`).

**Supported Voice Control Commands:**
- Wake phrases: `"Hey Jarvis"`, `"Okay Jarvis"`, `"Wake up Jarvis"`, `"Hey Friday"`, `"Okay Friday"`, `"Wake up Friday"`
- Standby & interruption: `"Go to sleep"`, `"Stop listening"`, `"Goodbye"`, `"Stop speaking"`, `"Cancel task"`, `"Emergency stop"`
- Approvals: `"Approve"` / `"Yes"` or `"Cancel"` / `"No"` when prompted for a `CONFIRMATION_REQUIRED` action.

**Troubleshooting:**
- *Audio `err='-50'`*: Ensure your input/output devices are connected before launching; `MicrophoneStream` and `InterruptibleAudioPlayer` automatically match each device's native sample rate.
- *AppleScript / Screenshot errors*: Grant Accessibility, Automation, and Screen Recording permissions to your terminal app in **System Settings > Privacy & Security**.

### 7. Phase 3.5: Speaker Verification & Voice Security
Enroll your personal voiceprint (shared across both **J.A.R.V.I.S.** and **FRIDAY**) so nearby conversations, TV audio, and unauthorized speakers are rejected before reaching Whisper, Qwen3:8b, or tools:
```bash
python run_cli.py voice enroll     # Guided 4-sample enrollment -> data/speaker_profile.json
python run_cli.py voice test       # Verify live microphone match & similarity score
python run_cli.py voice status     # Check enrollment & threshold status
python run_cli.py voice re-enroll  # Replace existing owner voiceprint
python run_cli.py voice delete     # Remove stored owner voiceprint
```
- **Owner-only mode** is enabled by default (`JARVIS_OWNER_ONLY_MODE=true`, `JARVIS_GUEST_MODE=false`).
- Adjust sensitivity via `JARVIS_SPEAKER_SIMILARITY_THRESHOLD` (default `0.52`) and `JARVIS_SPEAKER_UNCERTAIN_MARGIN` (`0.05`).
- Raw enrollment audio is **not** saved unless `--save-raw` is explicitly passed.

### 8. Phase 5: Permanent Memory & Personal Intelligence
Pull the local embedding model (not a conversational LLM):
```bash
ollama pull nomic-embed-text
```
- **Storage** (`jarvis/memory/store.py`): `data/memory.db` (SQLite WAL, `0o600` permissions) storing structured memories, L2-normalized vector embeddings, projects, verified tool tasks, and conversation summaries—shared across **J.A.R.V.I.S.** and **FRIDAY**.
- **Security & Trust** (`jarvis/memory/security.py`): Only trusted text and verified owner speech can create memories; secrets/passwords and permission-override poisoning attempts are rejected, and retrieved memories are framed as untrusted context data.
- **Supported Natural Commands**: *"Remember that..."*, *"What do you know about me?"*, *"What were we working on yesterday?"*, *"Update my preference..."*, *"Show my saved projects"*, *"Forget everything about..."*, *"Disable memory"*, *"Delete all memories"*.
- **API Endpoints**: `GET /memory`, `GET /memory/stats`, `GET /memory/search`, `POST /memory`, `PATCH /memory/{id}`, `DELETE /memory/{id}`, `POST /memory/export`, `POST /memory/backup`, `POST /memory/restore`, `POST /memory/enable`, `POST /memory/disable`, `GET /memory/projects`, `GET /memory/tasks`.

### 9. Cross-Platform Architecture Readiness
- **Platform Adapters & Hardware Detection** (`jarvis/platform/`): Isolates macOS-specific automation behind `PlatformAdapter`, provides `detect_hardware_profile()` (`GET /system/hardware`), and separates code, model assets, config, and private user data via `resolve_app_paths()` (supporting `JARVIS_DATA_DIR`, `JARVIS_MODELS_DIR`, `JARVIS_CONFIG_DIR`, `JARVIS_LOGS_DIR` for future Tauri packaging).
- **Redistribution & Privacy**: See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). Personal memories, voice embeddings, credentials, and logs are excluded from builds via `.gitignore`.

### 10. Phase 12 (12.1–12.10): Cross-Platform Architecture, Hardware Intelligence, Adaptive Models, Permissions & Desktop Compatibility
- **Platform Architecture (`jarvis/platform/`):**
  - Cached OS/architecture/session detection (`detection.py`) identifying `macos_apple_silicon`, `macos_intel`, `windows_x64`, `windows_arm64`, `linux_x64`, `linux_arm64`, plus Linux X11 vs Wayland session metadata (`desktop/capabilities` API).
  - Shared `PlatformAdapter` & `PlatformCapabilityRegistry` routing operations to native backends (`macos_adapter.py`, `windows_adapter.py` + `windows_apps.py` + `windows_system.py`, `linux_adapter.py` + `linux_control.py`) with isolated conditional dependencies in `requirements.txt`.
  - Cross-platform user directory layout (`paths.py`: macOS `Application Support`, Windows `%APPDATA%`/`%LOCALAPPDATA%`, Linux XDG directories).
- **Windows & Linux Application + System Controls:**
  - **Windows:** Win32 / Start Menu / MSIX (`AUMID`) app discovery with TTL cache, confidence-aware alias resolution (EN/HI/Hinglish), native process launch without shell injection, Core Audio (`IAudioEndpointVolume`) volume/mute, WMI internal laptop brightness, Wi-Fi/Bluetooth WinRT & `ms-settings:` URI fallbacks, GDI/`PrintWindow` screenshots, and HWND window lifecycle.
  - **Linux:** XDG `.desktop` discovery (standard, Flatpak, Snap), `gio`/`gtk-launch`/`xdg-open`, PipeWire (`wpctl`) / PulseAudio (`pactl`) / ALSA (`amixer`) audio, `brightnessctl`/sysfs backlight, `nmcli` Wi-Fi, `bluetoothctl`/`rfkill` Bluetooth, `grim` (Wayland) / `scrot` (X11) screenshots, and `wmctrl` X11 window listing with explicit Wayland compositor limitation reporting.
- **Cross-Platform Voice & Vision (`audio_backend.py`, `vision_backend.py`, `jarvis/voice/`, `jarvis/vision/`):**
  - CoreAudio / WASAPI / PipeWire-Pulse audio enumeration with stable IDs, Bluetooth headset HFP stall recovery, single active microphone owner coordination (`MicrophoneOwnerCoordinator`), `Vaani-1 ASR` (`pywhispercpp` Metal/CPU/CUDA/Vulkan inspection), portable `Kokoro-82M` + `WindowsSapiTTSProvider` + `LinuxEspeakTTSProvider` fallbacks, and MLX (`qwen3-tts` / `chatterbox`) restricted cleanly to Apple Silicon macOS.
  - AVFoundation / MediaFoundation / V4L2 camera enumeration without cold-startup activation, immediate hardware release after capture, cross-platform screen capture, and fallback OCR chain (`AppleVisionOCR`, `WindowsMediaOCRProvider` — note unpackaged Python on Windows may require packaged Identity or `RapidOCR`/`Tesseract` — `TesseractOCRProvider`, `RapidOCRProvider`).
- **Hardware Intelligence & Adaptive Model Selection (`jarvis/platform/hardware.py`, `jarvis/core/model_selection.py`):**
  - Detects OS/translation layer (`Rosetta 2`), CPU, memory, discrete vs integrated/unified GPU memory (without double-counting Apple unified memory or counting Windows shared memory as dedicated VRAM), storage, and runtime readiness (`Ollama`, `Metal`, `CUDA`, `DirectML`, `ROCm`, `Vulkan`).
  - Advisory & opt-in model selection across `fast`, `balanced`, and `maximum_intelligence` modes with concurrent RAM/VRAM budgeting and automatic rollback protection — preserving existing user model configs (`qwen3:8b`, `qwen3-vl:4b`, `nomic-embed-text`) without triggering downloads.
- **Centralized Permission Management (`jarvis/core/permissions.py`) & Desktop Compatibility (`desktop/`):**
  - Separates OS authorization from JARVIS user preferences and Level 3 `CONFIRMATION_REQUIRED` prompts (`SettingsModal` Privacy & Permissions + scoped `read_only`/`read_write` folders + `open_system_privacy_pane`).
  - Cross-platform Tauri tray icons (`.icon_templated` on macOS, `.icon` on Windows/Linux), native-style Min/Max/Close title bar controls on Windows/Linux (`TopBar.tsx`) preserving macOS overlay traffic lights, Wayland non-transparent compact fallback for `FloatingApp`, WebGL2-to-Canvas-2D orb fallback, and `Cmd` vs `Ctrl` shortcuts.
- **Known Limitations & Phase 13 Prerequisites:**
  - *Native validation:* All macOS features were natively verified on Apple Silicon; Windows & Linux behaviors are verified in source and mocked cross-platform tests and require native physical validation on target hardware before Phase 13 installer release.
  - *Phase 13 Installer Prerequisites:* Windows requires Microsoft Edge WebView2 Evergreen Runtime (and optional VC++ Redistributable / CUDA runtime for GPU wheels); Linux requires `webkit2gtk-4.1` and system audio/desktop tools (`wpctl`/`pactl`, `xdg-open`, `notify-send`, `grim`/`scrot`); local AI weights must be downloaded explicitly on user consent during onboarding rather than redistributed blindly (see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).

### 11. Phase 6: Autonomous Agent & Multi-Step Execution
- **Goal-Oriented DAG Orchestrator** (`jarvis/agent/`): Routes simple chat and single-tool commands on the fast path via `should_use_agent()`, while complex objectives use `AgentPlanner` and `AgentOrchestrator` (`Understand -> Plan -> Execute -> Observe -> Evaluate -> Replan -> Verify`).
- **Execution & Safety**: Executes independent safe steps concurrently and dependent or approval-gated steps sequentially (`{{step_id.output}}` passing), prevents duplicate non-idempotent executions, enforces bounded retries/budgets, and validates every tool call through `ToolRegistry` and `SecurityEngine`.
- **Autonomy Modes**: `ASSISTED` (approve full plan before execution), `INTELLIGENT` (default — auto-run safe steps, prompt for consequential actions), and `AUTONOMOUS` (execute within strict budgets and permission boundaries).
- **Persistence, Voice, API & CLI**: SQLite WAL checkpoints (`PENDING`, `PLANNING`, `RUNNING`, `WAITING_FOR_APPROVAL`, `PAUSED`, `COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`, `CANCELLED`) with safe restart recovery; shared JARVIS/FRIDAY task state; owner-verified voice commands (`"What are you doing?"`, `"Show task progress"`, `"Pause task"`, `"Resume task"`, `"Cancel task"`); FastAPI endpoints (`POST /agent/tasks`, `GET /agent/tasks`, `GET /agent/tasks/{task_id}`, `GET /agent/tasks/{task_id}/stream`, `POST /agent/tasks/{task_id}/approve|pause|resume|cancel`, `PATCH /agent/autonomy`); and CLI `/agent`, `/tasks`, `/autonomy`.

Or connect the text CLI to a running FastAPI server:
```bash
uvicorn jarvis.main:app --host 127.0.0.1 --port 8000
# In another terminal:
python run_cli.py --server http://127.0.0.1:8000
```

### 4. Dynamic Assistant Identity (`config/identity.json`)
The assistant's identity is centralized in `config/identity.json` (defaulting to `J.A.R.V.I.S.`) and can be customized at runtime without editing source code or renaming packages:

```json
{
  "assistant_name": "FRIDAY",
  "creator": "User",
  "address_user_as": "Boss",
  "personality": "Professional and witty",
  "voice": "British male",
  "language": "en",
  "speaking_speed": 1.0,
  "wake_word": "Hey FRIDAY"
}
```

Changes to `config/identity.json` are picked up automatically on the next turn, or via API (`GET /identity`, `PUT /identity`, `PATCH /identity`, `POST /identity/reload`) and CLI (`/identity`), while preserving all active sessions, memories, and capabilities.

### 5. API Endpoints
- `GET /health` — Server, current identity, Ollama connectivity, and model availability check
- `GET /config` — Active model and memory parameters
- `GET /identity` — Current assistant identity configuration
- `PUT /identity` / `PATCH /identity` — Update and persist assistant identity at runtime
- `POST /identity/reload` — Reload identity configuration from disk
- `POST /chat` — Non-streaming chat completion
- `POST /chat/stream` — Server-Sent Events (`text/event-stream`) streaming chat
- `POST /sessions` — Create a session
- `GET /sessions` — List active sessions
- `GET /sessions/{session_id}` — Inspect session history
- `POST /sessions/{session_id}/clear` — Clear session messages
- `DELETE /sessions/{session_id}` — Delete a session

### 5. Run Automated Tests
```bash
pip install -r requirements.txt
ollama pull qwen3:8b
ollama pull nomic-embed-text
ollama pull qwen3-vl:4b
pytest -v
```
Full regression suite verified across Phases 1–7.5 (including live `qwen3:8b`, `qwen3-vl:4b`, and voice/camera UX): **76 passed**.

To run only unit/API tests without hitting the live Ollama daemon:
```bash
pytest -v -m "not integration"
```

### 6. Phase 7 & 7.5: Computer Vision, Screen Awareness & Seamless Mode Switching
- **Visual Intelligence Engine (`jarvis/vision/engine.py`)**: Routes between native Apple Vision OCR (`VNRecognizeTextRequest`), lightweight CV metrics, and local `qwen3-vl:4b` via Ollama (`vision_keep_alive="2m"`, `unload_model()` lifecycle for 16 GB unified memory), framing all visual text/screenshots as untrusted data.
- **Screen Awareness (`jarvis/vision/screen.py`)**: Active-window, selected-window, full-display, and region capture with Retina/multi-display coordinate conversion (`MacOSPlatformAdapter`), bounded observation sessions, lightweight L1 frame-diff change detection, and automatic exclusion of password managers/private browsing windows.
- **Camera, Persistent Captures & Gesture Control (`jarvis/vision/camera.py`, `jarvis/vision/gesture.py`)**: Disabled by default (`camera_enabled=False`, `gesture_enabled=False`, `gesture_cursor_enabled=False`), immediate hardware release on stop, `camera_control` (`start`, `stop`, `status`, `capture` saving to `~/Desktop/JARVIS_photo_*.jpg`), no facial identity recognition, and Apple Vision hand-pose detection (`open_palm`, `closed_fist`, `index_finger`, `pinch`, `two_fingers`) with confidence thresholds, stabilization frames, and cooldowns.
- **Seamless Mode Switching & Bluetooth Recovery (`jarvis/cli/chat.py`, `jarvis/voice/pipeline.py`)**: Switch between text chat, wake-word standby (`"Hey Jarvis"` / `"Hey Friday"`), and hands-free mode via slash commands (`/voice`, `/standby`, `/hands-free`) or natural language (`"Switch to voice mode"`, `"Switch to hands-free mode"`, `"Switch to text chat"` / `"Exit voice mode"`), with automatic microphone recovery on Bluetooth HFP stalls.
- **Visual Agents, Memory, Voice & API**: `observe_screen`, `analyze_image_file`, `camera_control`, `camera_observe`, `visual_click_target` (stale-observation & app-change rejection + `CONFIRMATION_REQUIRED`), `remember_visual_observation` (explicit authorization required), owner-verified voice commands, CLI `/see`, `/vision`, `/camera`, `/gesture`, and `/vision/*` + `/vision/events` SSE endpoints.

### 7. Phase 9.1–9.12: Native Standalone Desktop App, Adaptive Intelligence & Expressive Multilingual Voice (`desktop/`)
- **Desktop Foundation, Living 3D Entity & Audio Reactivity (Phases 9.1–9.4, 9.15):** Tauri 2 + React + TypeScript + Rust desktop app managing the Python backend over an authenticated localhost WebSocket/HTTP bridge (`JARVIS_DESKTOP_TOKEN`), procedural WebGL 2 `AssistantSky` orb + starfield (`desktop/src/graphics/sky/orb.js`), ~1.38s 4-stage J.A.R.V.I.S. ↔ FRIDAY morphing, and 31–40 Hz Hann-windowed `rfft` audio-reactive shaders.
- **Multimodal Chat, Floating Assistant & Dashboards (Phases 9.6–9.8):** Dual Immersive ↔ Chat workspace with centered empty-chat greeting & composer, collapsible docked conversation sidebar, lazy Markdown/KaTeX/highlight code blocks, local attachments (images, PDF, DOCX, PPTX, CSV, code, screen & camera snapshots), speech-synced live text streaming during voice replies, transparent floating orb (`64px`–`160px`) with Quick Chat & tray, and **Memory Management**, **Computer Vision**, and **Live Agent Activity** dashboards.
- **Branding, Themes & Personalization (Phase 9.9):** Official `Jarvis-Friday-Dialogue` branding, 14-section searchable Preferences modal, **Midnight Black**, **Warm Ivory**, **Soft Grey**, **Winter Charcoal** (interactive falling snow & cursor-rolled snowballs), and **System Default** themes, custom orb colours & **Orb Aura** control.
- **Standalone Apple Silicon App, Adaptive Thinking & Expressive TTS (Phases 9.10–9.12):** Independently launchable `JARVIS.app` (`./desktop/scripts/build_macos_app.sh`) with relocatable Python 3.12 runtime, `~/Library/Application Support/JARVIS/` storage, **Vaani-1 ASR** (`whisper.cpp` Metal) for Indian English/Hindi/Hinglish, **Adaptive Thinking** (`jarvis/core/response_policy.py`), and an isolated `.venv-tts` MLX worker hosting **Qwen3-TTS 0.6B CustomVoice** + **Chatterbox Multilingual v3** alongside **Kokoro-82M ONNX** and macOS native speech fallback. *(Phases 8 and 9.5 remain intentionally deferred.)*
- **Launch & Build Standalone Desktop App:**
  ```bash
  cd desktop && npm install && npm run tauri dev
  # Or build standalone JARVIS.app with relocatable Python + isolated TTS runtime:
  ./desktop/scripts/build_macos_app.sh
  open desktop/src-tauri/target/release/bundle/macos/JARVIS.app
  # Dev-only Phase 9.15 Material Lab comparison (hidden in normal & prod builds):
  cd desktop && npm run dev -- --open "/?graphicsTest=1"
  ```
- **Regenerate Blender Source, HDRI, GLBs, and Reference Renders (Offline via Blender 5.3.1):**
  ```bash
  "/Applications/Blender.app/Contents/MacOS/Blender" --background --factory-startup --python-exit-code 1 --python tools/blender/generate_core.py
  "/Applications/Blender.app/Contents/MacOS/Blender" --background --factory-startup --python-exit-code 1 --python tools/blender/export_assets.py -- all
  ```
- **Rollback:** Switch back to `v0.9.12` (Phase 9) or `v0.7.5` (Phase 7.5) anytime via git tags.

### 8. Phase 10 (10.1–10.4, 10.6–10.10): Browser Intelligence, Web Research, Downloads, Chrome Tabs, Security & Optimization (`jarvis/tools/`)
- **Browser Control & Interaction (`jarvis/tools/browser.py`, `jarvis/tools/browser_interact.py`):** Lazy persistent isolated Playwright manager (no background startup until needed, opportunistic idle cleanup, EN/HI/Hinglish tab & navigation commands) plus accessibility-first element discovery, visual fallback, in-site search, and YouTube Personal Chrome controls (`jarvis/tools/youtube_chrome.py`).
- **Intelligent Web Search & Webpage Reading (`jarvis/tools/web_search.py`, `jarvis/tools/web_reader.py`):** Multi-provider zero-key search (`DuckDuckGo`, `Bing RSS`, `Google News RSS`, `Wikipedia API`, managed Playwright fallback) with Quick/Standard/Detailed modes, expandable Sources cards in chat, readability DOM extraction (`trafilatura`, `BeautifulSoup`), JS-shell browser fallback, section chunking, and per-conversation webpage memory.
- **Downloads & Document Intelligence (`jarvis/tools/downloads.py`):** On-demand discovery across `~/Downloads` and configured folders (ignoring `.crdownload`/`.part`/hidden/unstable files), safe size/type-verified direct downloads, Apple Vision OCR + VisionEngine for scanned PDFs/images, academic study helpers, and multi-document comparisons.
- **Personal Chrome Tab Intelligence & Automated Research (`jarvis/tools/chrome_tabs.py`, `jarvis/tools/research.py`):** Read-only macOS AppleScript Chrome tab metadata discovery (frontmost non-incognito window, never touching cookies/passwords/remote debugging), cross-tab comparison, authorized screen-reading option for login-gated tabs, and Quick/Standard/Detailed automated multi-source research with Markdown/TXT/Unicode PDF report export.
- **Security Policy & Optimizations (`jarvis/tools/browser_policy.py`):** Centralized SSRF, private-network, redirect, and sensitive-domain blocking, 4-category Browser & Privacy settings UI (`desktop/src/settings/SettingsModal.tsx`), emergency/voice task cancellation (`BrowserActivityRegistry`), privacy-safe local diagnostics, pooled keep-alive async HTTP sessions (`SharedHttpClientPool`), singleflight in-flight request deduplication, bounded parallel research reading, and standalone OS directory resolution.
- **Required macOS Permissions & Limitations:** Personal Chrome tab listing and media controls require macOS **System Settings > Privacy & Security > Automation** (JARVIS -> Google Chrome); authorized screen reading of login-walled tabs requires **Screen Recording**. Phase 10.5 (general form filling) and the companion Chrome Extension are intentionally deferred to Version 2; Phases 8 and 9.5 remain deferred.

### 9. Phase 11 (11.1–11.8): Advanced Reasoning, Multi-Agent Intelligence, Contextual Continuity & Live Verification (`jarvis/agent/`, `jarvis/core/context.py`, `desktop/src/`)
- **11.1 Structured Task Planning (`jarvis/agent/planner.py`):** Multilingual (EN/HI/Hinglish) request classifier separating simple conversation, direct actions, and DAG multi-step planning, ambiguity clarification detection, tool-catalog caching, single-step JSON repair, and `qwen3:8b` CoT leakage sanitization.
- **11.2–11.3 Multi-Agent Architecture & Intelligent Delegation (`jarvis/agent/agents.py`, `jarvis/agent/router.py`, `jarvis/agent/orchestrator.py`):** 7 least-privilege logical specialists (`coordinator`, `research`, `coding`, `analysis`, `document`, `system`, `verification`) sharing the single local Ollama model with `asyncio.Lock` LLM serialization, capability-based `HybridTaskRouter`, bounded read-only concurrency (`max_concurrent_readonly`), scoped handoffs, circular-delegation blocking, and authorized fallback routing.
- **11.4 Cross-Application Workflows (`jarvis/agent/workflows.py`):** App availability preflight (`Finder`, `Safari`, `Google Chrome`, `Visual Studio Code`, `Terminal`, `Preview`, `TextEdit`, `Apple Notes`, `Calculator`), direct structured transfer (`WorkflowContext`) without unnecessary clipboard writes, safe downloads organization preview+approval, filename conflict protection, and Terminal shell-injection blocking.
- **11.5 Self-Correction & Failure Recovery (`jarvis/agent/recovery.py`):** Structured failure classification, shared `RecoveryBudget` (bounded retries, alternative authorized tools, argument fixes, partial replanning preserving completed steps), non-idempotent duplicate-action prevention, and safe halts on unknown consequential outcomes.
- **11.6 Contextual Intelligence & Continuity (`jarvis/core/context.py`):** Strictly conversation-isolated `ConversationContextManager` resolving pronouns, ordinals (`"the second one"`, `"both"`), artifacts, user corrections, follow-up edits, repeat operations, EN/HI/Hinglish references, task continuation/status queries, and `num_ctx`-budgeted deterministic history compression.
- **11.7 Task Verification, Live Progress & Visual Feedback (`jarvis/agent/verification.py`, `desktop/src/components/TaskProgressCard.tsx`, `desktop/src/services/taskProgressReducer.ts`, `desktop/src/graphics/sky/orb.js`):** Deterministic post-step & task verification (file existence/format checks including PDF/DOCX/JSON/UTF-8, app-running state distinction, research sources, bounded single verification retry), monotonic `seq` + `event_id` WebSocket `task_progress` snapshots, conversation-isolated restore across Desktop & Floating modes, inline Cancel/Approve/Deny card (auto-hidden for simple greetings & direct commands, Dark & Warm Ivory / Soft Grey theme-compatible), EN/HI/Hinglish live cancellation (`Stop`, `Bas karo`, `Isko cancel karo`), and seamless activity states in the procedural WebGL2 Orb (`planning`, `researching`, `analyzing`, `generating`, `recovering`, `verifying`, `cancelling`).
- **11.8 Optimization & Stabilization:** Zero-overhead greeting fast path (`LOCAL_GREETING` matching `"Good morning"`, `"Hello Jarvis"`, `"Hi Friday"`, etc. before context/SQLite/routing work), SQLite persisted-active-task lookup memoization, bounded terminal task pruning (`<= 8` retained in RAM, `<= 24` bridge conversation buckets, `<= 256` tracked event sequences), and unused-import cleanup.
- **Supported Commands & Known Limitations:**
  - *Cancellation phrases:* `"Stop"`, `"Cancel this task"`, `"Stop the current operation"`, `"Bas karo"`, `"Isko cancel karo"`.
  - *Continuation phrases:* `"Continue"`, `"Resume previous task"`, `"What is remaining?"`, `"Aage badho"`, `"Kya baaki hai?"`.
  - *Known limitations:* In-memory workflow checkpoints are session-scoped and do not auto-resume across full app restarts (`WAITING_FOR_APPROVAL` and `PAUSED` remain persisted in SQLite for explicit confirmation); live macOS app-launch verification may return `unverified` if Accessibility/Automation permission is withheld; live Ollama reasoning speed depends on local `qwen3:8b` token generation throughput on 16 GB unified memory; Phase 12+ and deferred Phase 8/9.5/10.5 remain excluded.

---

## Future Phases (Architecture Ready)
`jarvis/interfaces/` defines runtime-checkable `Protocol` contracts and `CapabilityRegistry` for:
- **Voice Recognition (`VoiceInput`)**: Local STT via `mlx-whisper` or `whisper.cpp`
- **Speech Synthesis (`SpeechOutput`)**: Local TTS via Kokoro, Piper, or macOS `say`
- **macOS Automation (`AutomationTool`)**: AppleScript, Shortcuts, and Accessibility actions
- **Computer Vision (`VisionProvider`)**: Local screen/camera understanding via local VLMs
- **Persistent Memory (`MemoryStore`)**: Local SQLite + vector store for long-term recall
- **Autonomous Task Execution (`TaskExecutor`)**: Multi-step planning and safe local execution
