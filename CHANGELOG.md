# Changelog

All notable milestones in the J.A.R.V.I.S. / FRIDAY local-first personal AI assistant are documented in this file.

## [v0.9.6] — Phases 9.1–9.4 & 9.6: Desktop Assistant, Animated 3D Entity, Dual Personalities, Audio Reactivity & Advanced Multimodal Chat
- **Phase 9.1 — Native Desktop Application Foundation (`desktop/`, `jarvis/api/desktop_bridge.py`):** Tauri 2 + React + TypeScript + Rust desktop app managing `.venv` Python + `uvicorn` automatically via an authenticated localhost WebSocket/HTTP bridge (`JARVIS_DESKTOP_TOKEN`), single-instance PID locking, parent watchdog shutdown, and macOS `Info.plist` TCC privacy usage descriptions.
- **Phase 9.15 — Blender & Graphics Foundation (`tools/blender/`, `art/`, `desktop/public/`):** Automated Blender 5.3.1 asset pipeline generating `JarvisCore_Prototype.blend`, studio CC0 HDRI, multi-LOD `.glb` meshes, Cycles reference renders, and modular R3F/Three.js Material Lab (`?graphicsTest=1` dev-only).
- **Phase 9.2 — Living 3D Entity & Interactive Starlight (`desktop/src/graphics/sky/`):** Procedural WebGL 2 `AssistantSky` orb + starfield synchronized with real backend operational states and paused automatically when minimized or hidden.
- **Phase 9.3 — Dual Personality Refinement (`jarvis/personality/switching.py`, `desktop/src/graphics/sky/orb.js`):** Seamless ~1.38s 4-stage transition between J.A.R.V.I.S. and FRIDAY without WebGL teardown, TTS queue flush on switch, persisted startup personality, and shared memory/session context.
- **Phase 9.4 — Real-Time Audio-Reactive Shaders (`jarvis/voice/analyzer.py`, `jarvis/voice/audio.py`):** 31–40 Hz Hann-windowed `rfft` frequency-band analyzer (low/mid/high energy, adaptive noise gating, crest-factor click suppression, echo suppression, hardware latency alignment) driving inward listening ripples and outward speaking energy waves via spring-damped uniforms.
- **Phase 9.6 — Advanced Multimodal Chat & Verified System Controls (`jarvis/core/conversations.py`, `jarvis/core/attachments.py`, `jarvis/tools/timers.py`, `jarvis/tools/macos.py`, `jarvis/core/engine.py`):**
  - Dual Immersive ↔ Chat UI with ~500ms GPU compositor orb docking, collapsible conversation sidebar (search, pin, archive, rename, delete, Markdown/TXT export, `Cmd+K` / `Cmd+N`, temporary incognito chats), lazy Markdown/KaTeX/highlight code blocks with native save dialogs, edit/regenerate, Read Aloud TTS, and red/green Power toggle for Text Mode vs. wake-word Voice Standby.
  - Persistent SQLite conversation & attachment pipeline (images via Vision OCR/`qwen3-vl:4b`, PDF, DOCX, CSV, code files, screen/camera snapshots).
  - Universal macOS app discovery & `NSWorkspace` launch verification (`manage_application`), Apple Silicon `DisplayServices` brightness (`0–100%`), verified volume controls, native Wi-Fi / isolated `IOBluetooth` / AirDrop / Dark Mode (`system_connectivity`), and persistent SQLite timers & alarms (`manage_timer_alarm`).
  - Support for gitignored `config/identity.local.json` and `config/personalities.local.json` overrides so generic repository defaults remain clean.
- **Postponed Phases:** Phase 8 (Proactive Intelligence) and Phase 9.5 (Continuous Listening) remain postponed for future implementation.

## [v0.7.5] — Phase 7 & 7.5: Computer Vision, Screen Awareness & Unified Multimodal Interaction
- **Visual Intelligence Engine (`jarvis/vision/engine.py`):** Intelligent routing across native Apple Vision OCR (`VNRecognizeTextRequest`), lightweight CV metrics, and local `qwen3-vl:4b` via Ollama (`unload_model()` lifecycle for 16 GB unified memory), framing all visual text/screenshots as untrusted data.
- **Screen Awareness (`jarvis/vision/screen.py`, `jarvis/platform/adapters.py`):** Active-window, selected-window, full-display, and region capture with Retina/multi-display coordinate conversion, bounded observation sessions, L1 frame-diff change detection, and sensitive app/title exclusion (`1Password`, `Keychain Access`, `Passwords`, `Bitwarden`, private browsing).
- **Camera Intelligence & Persistent Captures (`jarvis/vision/camera.py`, `jarvis/tools/vision_tools.py`):** Disabled by default (`camera_enabled=False`), immediate hardware release on stop, no facial identity recognition, and `camera_control` (`start`, `stop`, `status`, `capture` saving to `~/Desktop/JARVIS_photo_*.jpg`).
- **Gesture Control (`jarvis/vision/gesture.py`):** Apple Vision hand-pose detection (`open_palm`, `closed_fist`, `index_finger`, `pinch`, `two_fingers`) with confidence thresholds, stabilization frames, cooldowns, and default-disabled cursor/gesture automation.
- **Unified Voice ↔ Text ↔ Hands-Free Mode Switching (`jarvis/cli/chat.py`, `jarvis/voice/pipeline.py`):** Seamless switching via slash commands (`/voice`, `/standby`, `/hands-free`, `/see`, `/vision`, `/camera`, `/gesture`) and natural language (`"Switch to voice mode"`, `"Switch to hands-free mode"`, `"Switch to text chat"`, `"Exit voice mode"`), plus automatic Bluetooth HFP microphone recovery.
- **Visual Agents, Memory & API:** `observe_screen`, `analyze_image_file`, `camera_control`, `camera_observe`, `visual_click_target` (stale-screenshot & foreground-app rejection + `CONFIRMATION_REQUIRED`), `remember_visual_observation`, and FastAPI `/vision/*` + `/vision/events` SSE endpoints.
- **Verification:** Full regression suite passed **76 passed in 188.24s (0:03:08)**.

## [v0.6.0] — Phase 6: Autonomous Agent Intelligence & Multi-Step Execution
- **Autonomous Agent Engine (`jarvis/agent/`):** Structured DAG planning (`Understand -> Plan -> Execute -> Observe -> Evaluate -> Replan -> Verify`), `should_use_agent()` fast-path router, concurrent safe steps, sequential dependent steps, dynamic replanning, bounded budgets, and SQLite WAL persistence (`AgentTaskStore`).
- **Autonomy & Controls:** `ASSISTED`, `INTELLIGENT` (default), and `AUTONOMOUS` modes, FastAPI `/agent/*` + SSE endpoints, CLI `/agent`, `/tasks`, `/autonomy`, and owner-verified voice task controls.
- **Voice Standby UX:** `standby_timeout_seconds = 120.0`, visible/audible standby cues, and `--hands-free` toggle.

## [v0.5.0] — Phases 1–5 Baseline
- **Phase 1:** Local Ollama `qwen3:8b` core engine, session management, FastAPI backend, and `rich` CLI.
- **Phase 2:** Real-time local voice (`whisper.cpp`, `Kokoro-82M`, `Silero VAD`, barge-in interruption).
- **Phase 3 & 3.5:** Multi-personality wake-word standby (`J.A.R.V.I.S.` & `FRIDAY` via Sherpa-ONNX) and `3D-Speaker` CAM++ owner verification.
- **Phase 4:** Sandboxed macOS tools, file management, Playwright browser, developer tools, and `CONFIRMATION_REQUIRED` security.
- **Phase 5:** Permanent local SQLite + `nomic-embed-text` memory engine shared across personalities.
