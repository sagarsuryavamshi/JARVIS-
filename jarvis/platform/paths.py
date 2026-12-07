"""Cross-platform separation of application code, model assets, config, and private user data."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppPaths:
    """Resolved directory layout keeping user data separate from distributable binaries."""

    config_dir: Path
    data_dir: Path
    models_dir: Path
    logs_dir: Path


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


def resolve_app_paths(bundled_mode: bool = False) -> AppPaths:
    """Resolve config, private data, model assets, and logs directories.

    Environment overrides (`JARVIS_DATA_DIR`, `JARVIS_CONFIG_DIR`, `JARVIS_MODELS_DIR`,
    `JARVIS_LOGS_DIR`) take precedence so future Tauri sidecars can inject exact paths.
    """
    use_os_dirs = bundled_mode or os.environ.get("JARVIS_USE_OS_DIRS", "").lower() in ("1", "true")
    base_data = _os_user_data_root() if use_os_dirs else Path.cwd()

    config_dir = Path(os.environ.get("JARVIS_CONFIG_DIR") or (base_data / "config"))
    data_dir = Path(os.environ.get("JARVIS_DATA_DIR") or (base_data / "data"))
    models_dir = Path(os.environ.get("JARVIS_MODELS_DIR") or (base_data / "models"))
    logs_dir = Path(os.environ.get("JARVIS_LOGS_DIR") or (base_data / "logs"))

    return AppPaths(
        config_dir=config_dir,
        data_dir=data_dir,
        models_dir=models_dir,
        logs_dir=logs_dir,
    )
