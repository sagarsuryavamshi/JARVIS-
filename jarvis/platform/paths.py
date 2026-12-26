"""Cross-platform separation of application code, model assets, config, and private user data."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger("jarvis.paths")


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


def _os_user_data_root(app_name: str = "JARVIS") -> Path:
    system = platform.system()
    home = Path.home()
    if system == "Darwin":
        return home / "Library" / "Application Support" / app_name
    if system == "Windows":
        appdata = os.environ.get("APPDATA")
        return (Path(appdata) / app_name) if appdata else (home / "AppData" / "Roaming" / app_name)
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) / app_name.lower()) if xdg else (home / ".local" / "share" / app_name.lower())


def _os_logs_root(app_name: str = "JARVIS", fallback_base: Optional[Path] = None) -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Logs" / app_name
    return (fallback_base or _os_user_data_root(app_name)) / "logs"


def _os_cache_root(app_name: str = "JARVIS", fallback_base: Optional[Path] = None) -> Path:
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Caches" / app_name
    return (fallback_base or _os_user_data_root(app_name)) / "cache"


def is_standalone_runtime() -> bool:
    return bool(
        os.environ.get("JARVIS_USE_OS_DIRS", "").lower() in ("1", "true")
        or os.environ.get("JARVIS_RESOURCES_DIR", "").strip()
    )


def resolve_app_paths(bundled_mode: bool = False) -> AppPaths:
    """Resolve config, private data, model assets, caches, and logs directories.

    Environment overrides (`JARVIS_DATA_DIR`, `JARVIS_CONFIG_DIR`, `JARVIS_MODELS_DIR`,
    `JARVIS_LOGS_DIR`, `JARVIS_RESOURCES_DIR`) take precedence for Tauri standalone bundles.
    """
    use_os_dirs = bundled_mode or is_standalone_runtime()
    resources_env = os.environ.get("JARVIS_RESOURCES_DIR", "").strip()
    resources_dir = Path(resources_env) if resources_env else Path.cwd()
    base_data = _os_user_data_root() if use_os_dirs else Path.cwd()

    config_dir = Path(os.environ.get("JARVIS_CONFIG_DIR") or (base_data / "config"))
    data_dir = Path(os.environ.get("JARVIS_DATA_DIR") or (base_data / "data"))
    default_models = (
        resources_dir / "models"
        if (resources_dir / "models").is_dir()
        else (base_data / "models")
    )
    models_dir = Path(os.environ.get("JARVIS_MODELS_DIR") or default_models)
    logs_dir = Path(
        os.environ.get("JARVIS_LOGS_DIR")
        or (_os_logs_root("JARVIS", base_data) if use_os_dirs else (base_data / "logs"))
    )
    cache_dir = Path(
        os.environ.get("JARVIS_CACHE_DIR")
        or (_os_cache_root("JARVIS", base_data) if use_os_dirs else (base_data / "data" / "cache"))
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
