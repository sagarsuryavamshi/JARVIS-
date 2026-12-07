"""FastAPI application entrypoint for J.A.R.V.I.S."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Optional

from fastapi import FastAPI

from jarvis import __version__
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

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("Initializing %s v%s...", engine.identity.assistant_name, __version__)
        await engine.startup_check()
        yield
        logger.info("Shutting down %s...", engine.identity.assistant_name)
        await engine.shutdown()

    app = FastAPI(
        title=engine.identity.assistant_name,
        description="Local-first personal AI assistant powered by Ollama.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.engine = engine
    app.include_router(router)
    return app


app = create_app()
