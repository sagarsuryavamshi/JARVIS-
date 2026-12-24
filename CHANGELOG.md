# Changelog

All notable milestones in the J.A.R.V.I.S. / FRIDAY local-first personal AI assistant are documented in this file.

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
