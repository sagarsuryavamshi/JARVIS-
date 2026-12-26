"""FastAPI application entrypoint for J.A.R.V.I.S."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
import os
from typing import AsyncIterator, Optional

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from jarvis import __version__
from jarvis.api.desktop_bridge import DesktopBridge
from jarvis.api.routes import router
from jarvis.config import Settings, get_settings
from jarvis.core.engine import JarvisEngine
from jarvis.logging_config import configure_logging

logger = logging.getLogger("jarvis.main")


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    engine = JarvisEngine(settings=resolved_settings)
    bridge = DesktopBridge(engine=engine)
    desktop_token = os.environ.get("JARVIS_DESKTOP_TOKEN", "").strip()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        import asyncio
        import signal

        logger.info("Initializing %s v%s...", engine.identity.assistant_name, __version__)
        await engine.startup_check()
        bridge.schedule_prewarm(delay_seconds=0.8)

        watchdog_task: Optional[asyncio.Task] = None
        parent_pid_raw = os.environ.get("JARVIS_PARENT_PID", "").strip()
        if parent_pid_raw.isdigit():
            target_ppid = int(parent_pid_raw)

            async def _watch_parent() -> None:
                while True:
                    await asyncio.sleep(1.5)
                    if os.getppid() != target_ppid:
                        logger.info("Desktop parent process %d exited; terminating managed backend.", target_ppid)
                        os.kill(os.getpid(), signal.SIGTERM)
                        return

            watchdog_task = asyncio.create_task(_watch_parent(), name="desktop-parent-watchdog")

        yield
        if watchdog_task is not None:
            watchdog_task.cancel()
        logger.info("Shutting down %s...", engine.identity.assistant_name)
        await bridge.shutdown()
        await engine.shutdown()

    app = FastAPI(
        title=engine.identity.assistant_name,
        description="Local-first personal AI assistant powered by Ollama.",
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "tauri://localhost",
            "http://tauri.localhost",
            "http://127.0.0.1:1420",
            "http://localhost:1420",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if desktop_token:
        @app.middleware("http")
        async def _verify_desktop_token(request: Request, call_next):
            if request.url.path == "/health" or request.method == "OPTIONS":
                return await call_next(request)
            hdr = request.headers.get("X-Jarvis-Token") or ""
            auth = request.headers.get("Authorization") or ""
            bearer = auth[7:].strip() if auth.startswith("Bearer ") else ""
            if hdr != desktop_token and bearer != desktop_token:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Missing or invalid desktop session token."},
                )
            return await call_next(request)

    app.state.engine = engine
    app.state.desktop_bridge = bridge
    app.include_router(router)
    return app


app = create_app()
