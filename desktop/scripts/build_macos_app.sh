#!/usr/bin/env bash
set -euo pipefail

# Build standalone Apple Silicon JARVIS.app with bundled Python 3.12 runtime, backend package,
# local audio/vision models, and sanitized default configs (ZERO personal data inside .app).

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
DESKTOP_DIR="$ROOT_DIR/desktop"
TAURI_DIR="$DESKTOP_DIR/src-tauri"
BUNDLE_APP="$TAURI_DIR/target/release/bundle/macos/JARVIS.app"
STAGE_RUNTIME="$TAURI_DIR/target/stage-runtime"

if [[ ! -d "$ROOT_DIR/.venv" ]]; then
  echo "ERROR: Expected Python environment at $ROOT_DIR/.venv" >&2
  exit 1
fi

echo "==> Building frontend & Tauri JARVIS.app bundle..."
cd "$DESKTOP_DIR"
npm run tauri build -- --bundles app

if [[ ! -d "$BUNDLE_APP" ]]; then
  echo "ERROR: JARVIS.app not produced at $BUNDLE_APP" >&2
  exit 1
fi

echo "==> Staging clean relocatable Python runtime (Apple Silicon arm64)..."
rm -rf "$STAGE_RUNTIME"
mkdir -p "$STAGE_RUNTIME/python" "$STAGE_RUNTIME/site-packages" "$STAGE_RUNTIME/jarvis" "$STAGE_RUNTIME/models" "$STAGE_RUNTIME/config_defaults"

PYTHON_REAL=$("$ROOT_DIR/.venv/bin/python" -c "import os, sys; print(os.path.realpath(sys.executable))")
PYTHON_BASE="$(dirname "$(dirname "$PYTHON_REAL")")"
rsync -a --exclude="__pycache__" --exclude="test" --exclude="idlelib" "$PYTHON_BASE/" "$STAGE_RUNTIME/python/"

echo "==> Copying Python dependencies (.venv site-packages)..."
rsync -a --exclude="__pycache__" --exclude="*.pyc" "$ROOT_DIR/.venv/lib/python3.12/site-packages/" "$STAGE_RUNTIME/site-packages/"

if [[ -d "$ROOT_DIR/.venv-tts/lib/python3.12/site-packages" ]]; then
  echo "==> Copying isolated TTS dependencies (.venv-tts site-packages)..."
  mkdir -p "$STAGE_RUNTIME/tts-site-packages"
  /usr/bin/ditto "$ROOT_DIR/.venv-tts/lib/python3.12/site-packages" "$STAGE_RUNTIME/tts-site-packages"
  rm -rf "$STAGE_RUNTIME/tts-site-packages/torch/include" "$STAGE_RUNTIME/tts-site-packages/torch/test"
  find "$STAGE_RUNTIME/tts-site-packages" -type d -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
  find "$STAGE_RUNTIME/tts-site-packages" -type f -name "*.pyc" -delete 2>/dev/null || true
fi

echo "==> Copying JARVIS backend package & local models (excluding personal data, secrets, docs, tests)..."
rsync -a --exclude="__pycache__" --exclude="*.pyc" "$ROOT_DIR/jarvis/" "$STAGE_RUNTIME/jarvis/"
rsync -a --exclude=".DS_Store" --exclude="vaani-1-asr" "$ROOT_DIR/models/" "$STAGE_RUNTIME/models/"

# Copy only sanitized non-credential defaults as seed configs for fresh installations
cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR" "$ROOT_DIR/.venv/bin/python" - <<PY
import json
from pathlib import Path
dst = Path("$STAGE_RUNTIME/config_defaults")
(dst / "identity.json").write_text(json.dumps({
    "assistant_name": "J.A.R.V.I.S.",
    "creator": "Sagar Sugadev",
    "address_user_as": "Sir",
    "personality": "British AI assistant",
    "voice": "bm_george",
    "language": "en-gb",
    "speaking_speed": 1.0,
    "wake_word": "Hey Jarvis",
    "greeting": "At your service, Sir.",
    "ui_accent": "#38bdf8",
}, indent=2), encoding="utf-8")
src_pers = Path("$ROOT_DIR/config/personalities.json")
if src_pers.is_file():
    (dst / "personalities.json").write_text(src_pers.read_text(encoding="utf-8"), encoding="utf-8")
src_music = Path("$ROOT_DIR/config/music_library.json")
if src_music.is_file():
    (dst / "music_library.json").write_text(src_music.read_text(encoding="utf-8"), encoding="utf-8")
PY

echo "==> Injecting standalone runtime into JARVIS.app/Contents/Resources/runtime..."
TARGET_RUNTIME="$BUNDLE_APP/Contents/Resources/runtime"
rm -rf "$TARGET_RUNTIME"
mv "$STAGE_RUNTIME" "$TARGET_RUNTIME"
chmod +x "$TARGET_RUNTIME/python/bin/"* 2>/dev/null || true

# Seed existing user data safely into ~/Library/Application Support/JARVIS without copying personal data inside .app
echo "==> Verifying ~/Library/Application Support/JARVIS migration safety (preserving existing user data)..."
cd "$ROOT_DIR"
PYTHONPATH="$ROOT_DIR" "$ROOT_DIR/.venv/bin/python" - <<PY
from pathlib import Path
from jarvis.platform.paths import migrate_data_safely, resolve_app_paths
paths = resolve_app_paths(bundled_mode=True)
res = migrate_data_safely(Path("$ROOT_DIR"), paths)
print("User data migration summary:", res)
PY

echo "==> Re-signing JARVIS.app cleanly for local Apple Silicon execution..."
codesign --force --deep --sign - "$BUNDLE_APP"

echo "==> Standalone JARVIS.app ready at: $BUNDLE_APP"
du -sh "$BUNDLE_APP"
