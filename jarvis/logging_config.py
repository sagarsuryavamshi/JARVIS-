"""Structured logging configuration for J.A.R.V.I.S."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from jarvis.platform.paths import resolve_app_paths


def configure_logging(level: str = "INFO") -> None:
    """Configure consistent, bounded rotating logs across API, engine, and CLI."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger("jarvis")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    try:
        logs_dir = resolve_app_paths().logs_dir
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / "jarvis.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    except Exception:
        pass

    root_logger.propagate = False

    # Keep noisy HTTP client logs at WARNING unless debugging
    logging.getLogger("httpx").setLevel(
        logging.DEBUG if numeric_level == logging.DEBUG else logging.WARNING
    )
    logging.getLogger("httpcore").setLevel(logging.WARNING)
