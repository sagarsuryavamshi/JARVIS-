"""Background standby daemon running FastAPI control endpoints + Wake-Word VoicePipeline."""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

import uvicorn

from jarvis.config import get_settings
from jarvis.logging_config import configure_logging
from jarvis.main import create_app
from jarvis.voice.pipeline import VoicePipeline

logger = logging.getLogger("jarvis.daemon")


async def run_daemon() -> int:
    """Run the FastAPI server and standby wake-word voice pipeline concurrently."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app = create_app(settings)
    engine = app.state.engine
    pipeline = VoicePipeline(engine=engine, settings=settings)
    app.state.voice_pipeline = pipeline

    config = uvicorn.Config(
        app,
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
    server = uvicorn.Server(config)

    loop = asyncio.get_running_loop()

    def _handle_signal() -> None:
        logger.info("Shutdown signal received; stopping voice pipeline and server...")
        pipeline.request_stop()
        server.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _handle_signal)
        except NotImplementedError:
            pass

    server_task = asyncio.create_task(server.serve())
    voice_task = asyncio.create_task(pipeline.run_wake_word_loop())

    done, pending = await asyncio.wait(
        [server_task, voice_task],
        return_when=asyncio.FIRST_COMPLETED,
    )
    pipeline.request_stop()
    server.should_exit = True
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)

    for task in done:
        exc = task.exception()
        if exc is not None:
            logger.error("Daemon task exited with error: %s", exc)
            return 1
    return 0


def main() -> int:
    return asyncio.run(run_daemon())


if __name__ == "__main__":
    sys.exit(main())
