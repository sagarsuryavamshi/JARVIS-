"""Cross-platform separation of application code, model assets, config, and private user data."""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Mapping, Optional

from jarvis.platform.detection import OSFamily, PlatformInfo, detect_platform_info

logger = logging.getLogger("jarvis.paths")


@dataclass(frozen=True)
class UserDirectories:
    """Resolved OS-appropriate user and application directories."""

    os_family: OSFamily
    home_dir: Path
    documents_dir: Path
    downloads_dir: Path
    app_data_dir: Path
    config_dir: Path
    cache_dir: Path
    temp_dir: Path
    logs_dir: Path
    models_dir: Path


@dataclass(frozen=True)
class AppPaths:
    """Resolved directory layout keeping user data separate from distributable binaries."""

    config_dir: Path
    data_dir: Path
    models_dir: Path
    logs_dir: Path
    resources_dir: Path
    cache_dir: Path
    backups_dir: Path


def _env_path(environ: Mapping[str, str], key: str) -> Optional[Path]:
    raw = (environ.get(key) or "").strip()
    return Path(raw) if raw else None


def resolve_user_directories(
    *,
    app_name: str = "JARVIS",
    platform_info: Optional[PlatformInfo] = None,
    env: Optional[Mapping[str, str]] = None,
    home: Optional[Path] = None,
) -> UserDirectories:
    """Resolve user, config, data, cache, temp, logs, and model folders for macOS, Windows, or Linux.

    Preserves existing macOS locations (`~/Library/Application Support/JARVIS`, `~/Library/Logs/JARVIS`,
    `~/Library/Caches/JARVIS`) while supporting `APPDATA`/`LOCALAPPDATA` on Windows and XDG on Linux.
    Handles spaces and Unicode path components via `pathlib.Path`.
    """
    info = platform_info or detect_platform_info()
    environ = env if env is not None else os.environ
    os_fam = info.os_family

    # Use OS-appropriate PurePath normalization when simulating foreign paths on non-native OSes
    def _join(base: Path, *parts: str) -> Path:
        base_str = str(base)
        if os_fam == "windows" and ("\\" in base_str or (len(base_str) >= 2 and base_str[1] == ":")):
            return Path(str(PureWindowsPath(base_str).joinpath(*parts)))
        if os.name == "nt" and os_fam != "windows" and base_str.startswith("/"):
            return Path(str(PurePosixPath(base_str).joinpath(*parts)))
        return Path(base_str, *parts)

    if home is not None:
        home_dir = home
    elif os_fam == "windows":
        home_dir = _env_path(environ, "USERPROFILE") or Path.home()
    else:
        home_dir = _env_path(environ, "HOME") or Path.home()

    documents_dir = _env_path(environ, "XDG_DOCUMENTS_DIR") or _join(home_dir, "Documents")
    downloads_dir = _env_path(environ, "XDG_DOWNLOAD_DIR") or _join(home_dir, "Downloads")

    if os_fam == "macos":
        app_data_dir = _join(home_dir, "Library", "Application Support", app_name)
        config_dir = _join(app_data_dir, "config")
        logs_dir = _join(home_dir, "Library", "Logs", app_name)
        cache_dir = _join(home_dir, "Library", "Caches", app_name)
    elif os_fam == "windows":
        roaming = _env_path(environ, "APPDATA") or _join(home_dir, "AppData", "Roaming")
        local = _env_path(environ, "LOCALAPPDATA") or _join(home_dir, "AppData", "Local")
        app_data_dir = _join(roaming, app_name)
        config_dir = _join(app_data_dir, "config")
        cache_dir = _join(local, app_name, "Cache")
        logs_dir = _join(local, app_name, "Logs")
    else:
        slug = app_name.lower()
        xdg_data = _env_path(environ, "XDG_DATA_HOME") or _join(home_dir, ".local", "share")
        xdg_cfg = _env_path(environ, "XDG_CONFIG_HOME") or _join(home_dir, ".config")
        xdg_cache = _env_path(environ, "XDG_CACHE_HOME") or _join(home_dir, ".cache")
        xdg_state = _env_path(environ, "XDG_STATE_HOME") or _join(home_dir, ".local", "state")
        app_data_dir = _join(xdg_data, slug)
        config_dir = _join(xdg_cfg, slug)
        cache_dir = _join(xdg_cache, slug)
        logs_dir = _join(xdg_state, slug, "logs")

    temp_root = (
        _env_path(environ, "TEMP")
        or _env_path(environ, "TMPDIR")
        or Path(tempfile.gettempdir())
    )
    temp_dir = _join(temp_root, app_name if os_fam != "linux" else app_name.lower())

    resources_env = (environ.get("JARVIS_RESOURCES_DIR") or "").strip()
    resources_dir = Path(resources_env) if resources_env else None
    models_dir = (
        _env_path(environ, "JARVIS_MODELS_DIR")
        or (_join(resources_dir, "models") if resources_dir is not None else _join(app_data_dir, "models"))
    )

    return UserDirectories(
        os_family=os_fam,
        home_dir=home_dir,
        documents_dir=documents_dir,
        downloads_dir=downloads_dir,
        app_data_dir=app_data_dir,
        config_dir=config_dir,
        cache_dir=cache_dir,
        temp_dir=temp_dir,
        logs_dir=logs_dir,
        models_dir=models_dir,
    )


def _os_user_data_root(app_name: str = "JARVIS", platform_info: Optional[PlatformInfo] = None) -> Path:
    return resolve_user_directories(app_name=app_name, platform_info=platform_info).app_data_dir


def _os_logs_root(
    app_name: str = "JARVIS",
    fallback_base: Optional[Path] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> Path:
    info = platform_info or detect_platform_info()
    if info.os_family in ("macos", "windows"):
        return resolve_user_directories(app_name=app_name, platform_info=info).logs_dir
    return (fallback_base or _os_user_data_root(app_name, platform_info=info)) / "logs"


def _os_cache_root(
    app_name: str = "JARVIS",
    fallback_base: Optional[Path] = None,
    platform_info: Optional[PlatformInfo] = None,
) -> Path:
    info = platform_info or detect_platform_info()
    if info.os_family in ("macos", "windows"):
        return resolve_user_directories(app_name=app_name, platform_info=info).cache_dir
    return (fallback_base or _os_user_data_root(app_name, platform_info=info)) / "cache"


def is_standalone_runtime() -> bool:
    return bool(
        os.environ.get("JARVIS_USE_OS_DIRS", "").lower() in ("1", "true")
        or os.environ.get("JARVIS_RESOURCES_DIR", "").strip()
    )


def resolve_app_paths(
    bundled_mode: bool = False,
    *,
    platform_info: Optional[PlatformInfo] = None,
) -> AppPaths:
    """Resolve config, private data, model assets, caches, and logs directories.

    Environment overrides (`JARVIS_DATA_DIR`, `JARVIS_CONFIG_DIR`, `JARVIS_MODELS_DIR`,
    `JARVIS_LOGS_DIR`, `JARVIS_RESOURCES_DIR`) take precedence for Tauri standalone bundles.
    """
    info = platform_info or detect_platform_info()
    use_os_dirs = bundled_mode or is_standalone_runtime()
    resources_env = os.environ.get("JARVIS_RESOURCES_DIR", "").strip()
    resources_dir = Path(resources_env) if resources_env else Path.cwd()
    base_data = _os_user_data_root(platform_info=info) if use_os_dirs else Path.cwd()

    config_dir = Path(
        os.environ.get("JARVIS_CONFIG_DIR")
        or (
            resolve_user_directories(platform_info=info).config_dir
            if (use_os_dirs and info.os_family == "linux")
            else (base_data / "config")
        )
    )
    data_dir = Path(os.environ.get("JARVIS_DATA_DIR") or (base_data / "data"))
    default_models = (
        resources_dir / "models"
        if (resources_dir / "models").is_dir()
        else (base_data / "models")
    )
    models_dir = Path(os.environ.get("JARVIS_MODELS_DIR") or default_models)
    logs_dir = Path(
        os.environ.get("JARVIS_LOGS_DIR")
        or (_os_logs_root("JARVIS", base_data, platform_info=info) if use_os_dirs else (base_data / "logs"))
    )
    cache_dir = Path(
        os.environ.get("JARVIS_CACHE_DIR")
        or (_os_cache_root("JARVIS", base_data, platform_info=info) if use_os_dirs else (base_data / "data" / "cache"))
    )
    backups_dir = data_dir / "backups"

    return AppPaths(
        config_dir=config_dir,
        data_dir=data_dir,
        models_dir=models_dir,
        logs_dir=logs_dir,
        resources_dir=resources_dir,
        cache_dir=cache_dir,
        backups_dir=backups_dir,
    )


def ensure_standalone_layout(paths: AppPaths) -> None:
    """Create user-writable directories, seed missing default configs, and prune stale scratch files."""
    for d in (
        paths.config_dir,
        paths.data_dir,
        paths.data_dir / "attachments",
        paths.data_dir / "vision_tmp",
        paths.logs_dir,
        paths.cache_dir,
        paths.backups_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Seed default non-personal configs from bundle resources if missing
    seed_dir = paths.resources_dir / "config_defaults"
    if seed_dir.is_dir():
        for name in ("identity.json", "personalities.json"):
            src = seed_dir / name
            dst = paths.config_dir / name
            if src.is_file() and not dst.exists():
                shutil.copy2(src, dst)

    # Clean stale temporary screenshots (>24h) without touching attachments, conversations, or memories
    tmp_dir = paths.data_dir / "vision_tmp"
    cutoff = time.time() - 86400
    for item in tmp_dir.glob("*"):
        try:
            if item.is_file() and item.stat().st_mtime < cutoff:
                item.unlink(missing_ok=True)
        except OSError:
            pass


def _verify_sqlite_integrity(db_path: Path) -> bool:
    try:
        with sqlite3.connect(str(db_path)) as conn:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            return bool(row and row[0] == "ok")
    except Exception:
        return False


def migrate_data_safely(source_root: Path, paths: AppPaths) -> Dict[str, Any]:
    """Safely copy existing local data & config files into OS user data directories without deleting originals."""
    ensure_standalone_layout(paths)
    copied: list[str] = []
    skipped: list[str] = []
    errors: list[str] = []

    src_data = source_root / "data"
    src_cfg = source_root / "config"

    candidates = [
        (src_data / "memory.db", paths.data_dir / "memory.db", True),
        (src_data / "conversations.db", paths.data_dir / "conversations.db", True),
        (src_data / "agent_tasks.db", paths.data_dir / "agent_tasks.db", True),
        (src_data / "timers_alarms.db", paths.data_dir / "timers_alarms.db", True),
        (src_data / "desktop_settings.json", paths.data_dir / "desktop_settings.json", False),
        (src_data / "speaker_profile.json", paths.data_dir / "speaker_profile.json", False),
        (src_cfg / "identity.json", paths.config_dir / "identity.json", False),
        (src_cfg / "personalities.json", paths.config_dir / "personalities.json", False),
        (src_cfg / "music_library.json", paths.config_dir / "music_library.json", False),
    ]

    for src, dst, is_db in candidates:
        if not src.is_file():
            continue
        if dst.exists():
            skipped.append(str(dst.name))
            continue
        tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
        try:
            shutil.copy2(src, tmp_dst)
            if is_db and not _verify_sqlite_integrity(tmp_dst):
                tmp_dst.unlink(missing_ok=True)
                errors.append(f"Integrity check failed for {src.name}")
                continue
            os.replace(tmp_dst, dst)
            copied.append(str(dst.name))
        except Exception as exc:
            tmp_dst.unlink(missing_ok=True)
            errors.append(f"{src.name}: {exc}")

    # Copy saved attachments without duplicating existing files
    src_att = src_data / "attachments"
    dst_att = paths.data_dir / "attachments"
    if src_att.is_dir():
        dst_att.mkdir(parents=True, exist_ok=True)
        for f in src_att.iterdir():
            if f.is_file():
                target = dst_att / f.name
                if not target.exists():
                    try:
                        shutil.copy2(f, target)
                        copied.append(f"attachments/{f.name}")
                    except Exception as exc:
                        errors.append(f"attachments/{f.name}: {exc}")

    return {"copied": copied, "skipped": skipped, "errors": errors}
