"""Interactive terminal-based chat interface for the local assistant."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any, Dict, Optional

import httpx
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from jarvis.config import Settings, get_settings
from jarvis.core.engine import JarvisEngine
from jarvis.core.identity import AssistantIdentity, IdentityManager
from jarvis.core.ollama_client import OllamaError
from jarvis.daemon.launchagent import (
    install_launch_agent,
    launchctl_restart,
    launchctl_start,
    launchctl_status,
    launchctl_stop,
    uninstall_launch_agent,
)
from jarvis.logging_config import configure_logging
from jarvis.voice.audio import AudioDeviceError, MicrophoneStream, check_audio_devices
from jarvis.voice.pipeline import VoicePipeline
from jarvis.voice.speaker import SpeakerVerifier
from jarvis.voice.states import VoiceState
from jarvis.voice.vad import SileroVAD

console = Console()


def _print_banner(
    identity: AssistantIdentity,
    settings: Settings,
    server_url: Optional[str],
) -> None:
    mode = f"FastAPI Server ({server_url})" if server_url else f"Local Engine ({settings.ollama_base_url})"
    subtitle = (
        f"Model: [cyan]{settings.ollama_model}[/cyan] | "
        f"Context: [cyan]{settings.ollama_num_ctx}[/cyan] | "
        f"Mode: [cyan]{mode}[/cyan]"
    )
    console.print(
        Panel(
            Text.from_markup(
                f"[bold white]{identity.assistant_name}[/bold white] — Core Intelligence Engine\n"
                f"{subtitle}\n"
                f"[dim]Wake Word: {identity.wake_word} | Type /help for commands, /exit to quit.[/dim]"
            ),
            border_style="bright_blue",
            expand=False,
        )
    )


def _print_help(assistant_name: str) -> None:
    console.print(
        Panel(
            "[bold]/help[/bold]                 Show available commands\n"
            "[bold]/status[/bold]               Check Ollama & session status\n"
            "[bold]/identity[/bold]             Show current assistant identity\n"
            "[bold]/identity k=v ...[/bold]     Update identity field(s) at runtime\n"
            "[bold]/identity reload[/bold]      Reload identity from config/identity.json\n"
            "[bold]/new[/bold]                  Start a new conversation session\n"
            "[bold]/agent <goal>[/bold]         Run an autonomous multi-step agent task\n"
            "[bold]/tasks[/bold]                List autonomous agent tasks\n"
            "[bold]/autonomy <mode>[/bold]      Set autonomy (assisted|intelligent|autonomous)\n"
            "[bold]/memory[/bold]               Inspect permanent memory stats\n"
            "[bold]/voice[/bold]                Switch to real-time voice mode (Ctrl+C to return)\n"
            "[bold]/clear[/bold]                Clear messages in current session\n"
            "[bold]/sessions[/bold]             List active sessions\n"
            "[bold]/switch <id>[/bold]          Switch to an existing session\n"
            f"[bold]/exit[/bold]                 Exit {assistant_name}",
            title="Commands",
            border_style="dim",
            expand=False,
        )
    )


def _print_identity(identity: AssistantIdentity) -> None:
    console.print(
        Panel(
            f"[bold]Name:[/bold]           {identity.assistant_name}\n"
            f"[bold]Creator:[/bold]        {identity.creator}\n"
            f"[bold]User Title:[/bold]     {identity.address_user_as}\n"
            f"[bold]Personality:[/bold]    {identity.personality}\n"
            f"[bold]Voice:[/bold]          {identity.voice}\n"
            f"[bold]Language:[/bold]       {identity.language}\n"
            f"[bold]Speaking Speed:[/bold] {identity.speaking_speed}\n"
            f"[bold]Wake Word:[/bold]      {identity.wake_word}",
            title="Assistant Identity",
            border_style="cyan",
            expand=False,
        )
    )


def _parse_identity_updates(raw_args: str) -> Dict[str, Any]:
    updates: Dict[str, Any] = {}
    for token in raw_args.split():
        if "=" not in token:
            raise ValueError(f"Expected key=value, got '{token}'.")
        key, val = token.split("=", 1)
        if key == "speaking_speed":
            updates[key] = float(val)
        else:
            updates[key] = val
    return updates


async def _run_local_chat(settings: Settings) -> int:
    engine = JarvisEngine(settings=settings)
    status = await engine.startup_check()

    if not status.reachable:
        console.print(f"[bold red]Ollama unreachable:[/bold red] {status.error}")
        console.print("[yellow]Start Ollama with `ollama serve` or open the Ollama app.[/yellow]")
        await engine.shutdown()
        return 1

    if not status.model_available:
        console.print(
            f"[bold red]Model '{status.configured_model}' not found.[/bold red] "
            f"Available: {', '.join(status.available_models) or 'none'}"
        )
        console.print(f"[yellow]Run `ollama pull {status.configured_model}` first.[/yellow]")
        await engine.shutdown()
        return 1

    session = await engine.sessions.create_session()
    console.print(
        f"[green]Systems online.[/green] Session [bold]{session.session_id}[/bold] initialized.\n"
    )

    try:
        while True:
            current_identity = engine.identity
            try:
                user_input = await asyncio.to_thread(
                    console.input, "[bold cyan]You[/bold cyan] > "
                )
            except (EOFError, KeyboardInterrupt):
                console.print(f"\n[dim]Shutting down, {current_identity.address_user_as}.[/dim]")
                break

            text = user_input.strip()
            if not text:
                continue

            if text.startswith("/"):
                parts = text.split(maxsplit=1)
                cmd = parts[0].lower()
                arg = parts[1].strip() if len(parts) > 1 else ""

                if cmd in ("/exit", "/quit"):
                    console.print(
                        f"[dim]At your service, {current_identity.address_user_as}. Signing off.[/dim]"
                    )
                    break
                if cmd == "/help":
                    _print_help(current_identity.assistant_name)
                    continue
                if cmd == "/identity":
                    if not arg:
                        _print_identity(current_identity)
                    elif arg.lower() == "reload":
                        reloaded = await engine.reload_identity()
                        console.print(
                            f"[green]Reloaded identity:[/green] [bold]{reloaded.assistant_name}[/bold]"
                        )
                    else:
                        try:
                            updates = _parse_identity_updates(arg)
                            updated = await engine.update_identity(updates)
                            console.print(
                                f"[green]Identity updated:[/green] [bold]{updated.assistant_name}[/bold]"
                            )
                        except Exception as exc:
                            console.print(f"[red]Invalid identity update:[/red] {exc}")
                    continue
                if cmd == "/new":
                    session = await engine.sessions.create_session()
                    console.print(f"[green]Started new session:[/green] [bold]{session.session_id}[/bold]")
                    continue
                if cmd == "/memory":
                    stats = await engine.memory.get_stats()
                    console.print(stats)
                    continue
                if cmd == "/tasks":
                    tasks = await engine.agent.list_tasks(limit=10)
                    for t in tasks:
                        console.print(f"[{t.task_id}] {t.state.value} ({int(t.progress*100)}%) — {t.objective}")
                    continue
                if cmd == "/autonomy":
                    from jarvis.agent import AutonomyMode

                    if not arg:
                        console.print(f"Current autonomy mode: [bold]{engine.agent.autonomy_mode.value}[/bold]")
                    else:
                        try:
                            m = engine.agent.set_autonomy_mode(AutonomyMode(arg.lower()))
                            console.print(f"[green]Autonomy mode set to:[/green] [bold]{m.value}[/bold]")
                        except ValueError:
                            console.print("[red]Valid modes: assisted, intelligent, autonomous[/red]")
                    continue
                if cmd == "/agent":
                    if not arg:
                        console.print("[red]Usage: /agent <objective>[/red]")
                        continue
                    task = await engine.agent.create_and_run_task(
                        arg,
                        session_id=session.session_id,
                        personality_id=engine.active_personality.id,
                    )
                    console.print(f"[bold]{task.state.value}[/bold]:\n{task.final_summary}")
                    continue
                if cmd == "/see":
                    prompt = arg or "What is on my screen?"
                    obs = await engine.vision.observe_screen(prompt=prompt)
                    console.print(
                        f"[bold cyan][{obs.route_used.upper()}][/bold cyan] "
                        f"({obs.app_name or 'Screen'} | conf={obs.confidence:.2f})\n{obs.summary}"
                    )
                    continue
                if cmd == "/vision":
                    sub = arg.lower().strip()
                    if sub == "unload":
                        ok = await engine.vision.unload_vision_model()
                        console.print(f"[green]Unloaded {engine.settings.vision_model}: {ok}[/green]")
                    elif sub == "screen start":
                        console.print(engine.vision.screen.start_session())
                    elif sub == "screen stop":
                        console.print(engine.vision.screen.stop_session())
                    else:
                        from jarvis.platform import get_platform_adapter

                        console.print({
                            "permissions": get_platform_adapter().check_vision_permissions(),
                            "screen": engine.vision.screen.session_status(),
                            "camera": engine.camera.status(),
                            "gesture": engine.gesture.status(),
                        })
                    continue
                if cmd == "/camera":
                    sub = arg.lower().strip()
                    if sub == "start":
                        try:
                            console.print(engine.camera.start())
                        except Exception as exc:
                            console.print(f"[red]{exc}[/red]")
                    elif sub == "stop":
                        console.print(engine.camera.stop())
                    elif sub == "list":
                        console.print(engine.camera.list_cameras())
                    else:
                        console.print("[red]Usage: /camera start|stop|list[/red]")
                    continue
                if cmd == "/gesture":
                    sub = arg.lower().strip()
                    if sub == "on":
                        console.print(engine.gesture.set_enabled(True))
                    elif sub == "off":
                        console.print(engine.gesture.set_enabled(False, cursor_enabled=False))
                    else:
                        console.print(engine.gesture.status())
                    continue
                if cmd == "/voice":
                    await _run_voice_session(engine, settings, session.session_id, standby=True, hands_free=False)
                    continue
                if cmd in ("/standby", "/hands-free", "/handsfree"):
                    hf = cmd in ("/hands-free", "/handsfree")
                    await _run_voice_session(engine, settings, session.session_id, standby=True, hands_free=hf)
                    continue
                if cmd == "/clear":
                    await engine.sessions.clear_session(session.session_id)
                    console.print(f"[yellow]Cleared history for session {session.session_id}.[/yellow]")
                    continue
                if cmd == "/sessions":
                    sessions = await engine.sessions.list_sessions()
                    for s in sessions:
                        marker = "*" if s.session_id == session.session_id else " "
                        console.print(
                            f" {marker} [bold]{s.session_id}[/bold] — "
                            f"{s.message_count} msgs (~{s.total_estimated_tokens} tokens)"
                        )
                    continue
                if cmd == "/switch":
                    if not arg:
                        console.print("[red]Usage: /switch <session_id>[/red]")
                        continue
                    found = await engine.sessions.get_session(arg)
                    if found is None:
                        console.print(f"[red]Session '{arg}' not found.[/red]")
                    else:
                        session = found
                        console.print(f"[green]Switched to session {session.session_id}.[/green]")
                    continue
                if cmd == "/status":
                    health = await engine.ollama.check_health()
                    current = await engine.sessions.get_session(session.session_id)
                    msgs = current.message_count if current else 0
                    toks = current.total_estimated_tokens if current else 0
                    console.print(
                        f"Assistant: [bold]{current_identity.assistant_name}[/bold] | "
                        f"Ollama: [green]{health.reachable}[/green] | "
                        f"Model: [cyan]{health.configured_model}[/cyan] | "
                        f"Session: [bold]{session.session_id}[/bold] ({msgs} msgs, ~{toks} tokens)"
                    )
                    continue

                console.print(f"[red]Unknown command '{cmd}'. Type /help for options.[/red]")
                continue

            # Natural-language switches from text chat into voice / hands-free mode
            low_text = " ".join(text.lower().replace("-", " ").split())
            if any(
                p in low_text
                for p in (
                    "switch to hands free",
                    "hands free mode",
                    "enable hands free",
                    "start hands free",
                )
            ):
                await _run_voice_session(engine, settings, session.session_id, standby=True, hands_free=True)
                continue
            if any(
                p in low_text
                for p in (
                    "switch to voice",
                    "voice control mode",
                    "enable voice mode",
                    "start voice mode",
                    "switch to standby",
                )
            ):
                await _run_voice_session(engine, settings, session.session_id, standby=True, hands_free=False)
                continue

            console.print(
                f"[bold bright_blue]{current_identity.assistant_name}[/bold bright_blue] > ",
                end="",
            )
            try:
                final_event = None
                async for event in engine.chat_stream(
                    user_message=text,
                    session_id=session.session_id,
                ):
                    if event.content:
                        console.print(event.content, end="", markup=False, highlight=False)
                        sys.stdout.flush()
                    if event.done:
                        final_event = event
                console.print()
                if final_event and final_event.eval_count and final_event.total_duration_ms:
                    secs = final_event.total_duration_ms / 1000.0
                    tps = final_event.eval_count / secs if secs > 0 else 0.0
                    console.print(
                        f"[dim]({final_event.eval_count} tokens in {secs:.2f}s • {tps:.1f} tok/s)[/dim]"
                    )
            except OllamaError as exc:
                console.print(f"\n[bold red]Error:[/bold red] {exc}")
    finally:
        await engine.shutdown()

    return 0


async def _run_server_chat(server_url: str) -> int:
    base_url = server_url.rstrip("/")
    session_id: Optional[str] = None

    async with httpx.AsyncClient(base_url=base_url, timeout=120.0, trust_env=False) as client:
        try:
            resp = await client.get("/health")
            resp.raise_for_status()
            health = resp.json()
        except httpx.HTTPError as exc:
            console.print(f"[bold red]Cannot reach assistant API at {base_url}:[/bold red] {exc}")
            return 1

        if not health.get("ollama_reachable") or not health.get("model_available"):
            console.print(f"[bold red]Server degraded:[/bold red] {health}")
            return 1

        identity = AssistantIdentity(**health["identity"])
        sess_resp = await client.post("/sessions")
        sess_resp.raise_for_status()
        session_id = sess_resp.json()["session_id"]
        console.print(f"[green]Connected to API.[/green] Session [bold]{session_id}[/bold]\n")

        while True:
            try:
                user_input = await asyncio.to_thread(
                    console.input, "[bold cyan]You[/bold cyan] > "
                )
            except (EOFError, KeyboardInterrupt):
                console.print(f"\n[dim]Disconnecting, {identity.address_user_as}.[/dim]")
                break

            text = user_input.strip()
            if not text:
                continue
            if text.lower() in ("/exit", "/quit"):
                break
            if text.lower() == "/help":
                _print_help(identity.assistant_name)
                continue
            if text.lower() == "/identity":
                id_resp = await client.get("/identity")
                id_resp.raise_for_status()
                identity = AssistantIdentity(**id_resp.json())
                _print_identity(identity)
                continue
            if text.lower() == "/new":
                sess_resp = await client.post("/sessions")
                sess_resp.raise_for_status()
                session_id = sess_resp.json()["session_id"]
                console.print(f"[green]Started new session:[/green] [bold]{session_id}[/bold]")
                continue
            if text.lower() == "/clear" and session_id:
                await client.post(f"/sessions/{session_id}/clear")
                console.print(f"[yellow]Cleared session {session_id}.[/yellow]")
                continue

            # Refresh identity from server so UI label stays in sync with runtime renames
            id_resp = await client.get("/identity")
            if id_resp.status_code == 200:
                identity = AssistantIdentity(**id_resp.json())

            console.print(
                f"[bold bright_blue]{identity.assistant_name}[/bold bright_blue] > ",
                end="",
            )
            async with client.stream(
                "POST",
                "/chat/stream",
                json={"message": text, "session_id": session_id},
            ) as stream_resp:
                stream_resp.raise_for_status()
                async for line in stream_resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    if data.get("error"):
                        console.print(f"\n[bold red]Error:[/bold red] {data['error']}")
                        break
                    if data.get("content"):
                        console.print(data["content"], end="", markup=False, highlight=False)
                        sys.stdout.flush()
                    if data.get("done"):
                        console.print()
                        break

    return 0


async def _run_voice_session(
    engine: JarvisEngine,
    settings: Settings,
    session_id: Optional[str] = None,
    *,
    standby: bool = True,
    hands_free: bool = False,
) -> int:
    """Run real-time local voice conversation using Whisper.cpp, Silero VAD, and Kokoro-82M."""
    audio_status = check_audio_devices(
        mic_device=settings.mic_device,
        output_device=settings.output_device,
    )
    if not audio_status.has_input:
        console.print(
            "[bold red]Microphone unavailable.[/bold red] "
            f"{audio_status.error or 'No input device detected.'}\n"
            "[yellow]Grant microphone access in System Settings > Privacy & Security > Microphone.[/yellow]"
        )
        return 1
    if not audio_status.has_output:
        console.print(
            "[bold red]Audio output unavailable.[/bold red] "
            f"{audio_status.error or 'No speaker/headphone device detected.'}"
        )
        return 1

    state_colors = {
        VoiceState.IDLE: "dim",
        VoiceState.STANDBY: "cyan",
        VoiceState.ACTIVATED: "bold green",
        VoiceState.LISTENING: "green",
        VoiceState.THINKING: "yellow",
        VoiceState.SPEAKING: "bright_blue",
        VoiceState.SWITCHING: "bold magenta",
        VoiceState.MUTED: "dim red",
        VoiceState.ERROR: "bold red",
    }

    def on_state(state: VoiceState, detail: str) -> None:
        style = state_colors.get(state, "white")
        label = detail or state.value.capitalize()
        console.print(f"[{style}][{state.value.upper()}][/{style}] {label}")

    def on_transcript(role: str, text: str) -> None:
        if role == "You":
            console.print(f"[bold cyan]You[/bold cyan] > {text}")
        else:
            console.print(f"[bold bright_blue]{role}[/bold bright_blue] > {text}")

    settings.hands_free_mode = hands_free
    pipeline = VoicePipeline(
        engine=engine,
        settings=settings,
        on_state_change=on_state,
        on_transcript=on_transcript,
    )
    if hands_free:
        console.print(
            f"[green]Hands-free voice mode active[/green] (Mic: [cyan]{audio_status.input_name}[/cyan] | "
            f"Speaker: [cyan]{audio_status.output_name}[/cyan]).\n"
            "[dim]No wake word needed; say 'Hey Jarvis' / 'Hey Friday' to switch, 'Require wake word' for standby, Ctrl+C to return to chat.[/dim]\n"
        )
    elif standby:
        console.print(
            f"[green]Voice standby mode active[/green] (Mic: [cyan]{audio_status.input_name}[/cyan] | "
            f"Speaker: [cyan]{audio_status.output_name}[/cyan]).\n"
            "[dim]Say 'Hey Jarvis' or 'Hey Friday' to talk, 'Hands-free mode' to stay listening, Ctrl+C to return to chat.[/dim]\n"
        )
    else:
        console.print(
            f"[green]Voice mode active[/green] (Mic: [cyan]{audio_status.input_name}[/cyan] | "
            f"Speaker: [cyan]{audio_status.output_name}[/cyan]).\n"
            "[dim]Speak naturally, press Shift (or Enter) to interrupt, or Ctrl+C to stop.[/dim]\n"
        )

    stop_enter_watch = asyncio.Event()

    async def _watch_enter_interrupt() -> None:
        import select

        while not stop_enter_watch.is_set():
            try:
                ready, _, _ = await asyncio.to_thread(select.select, [sys.stdin], [], [], 0.2)
            except Exception:
                break
            if stop_enter_watch.is_set():
                break
            if ready:
                sys.stdin.readline()
                if pipeline.state == VoiceState.SPEAKING:
                    pipeline.interrupt_speaking()

    enter_task = asyncio.create_task(_watch_enter_interrupt())
    try:
        if standby or hands_free:
            await pipeline.run_wake_word_loop(session_id=session_id)
        else:
            await pipeline.run_loop(session_id=session_id)
    except KeyboardInterrupt:
        pipeline.request_stop()
        console.print("\n[dim]Voice mode stopped.[/dim]")
    except AudioDeviceError as exc:
        console.print(f"[bold red]Audio error:[/bold red] {exc}")
        return 1
    except Exception as exc:
        console.print(f"[bold red]Voice pipeline error:[/bold red] {exc}")
        return 1
    finally:
        stop_enter_watch.set()
        enter_task.cancel()
        try:
            await enter_task
        except asyncio.CancelledError:
            pass
    return 0


async def _run_voice_mode(settings: Settings, standby: bool = False) -> int:
    engine = JarvisEngine(settings=settings)
    status = await engine.startup_check()
    if not status.reachable:
        console.print(f"[bold red]Ollama unreachable:[/bold red] {status.error}")
        await engine.shutdown()
        return 1
    if not status.model_available:
        console.print(f"[bold red]Model '{status.configured_model}' not found.[/bold red]")
        await engine.shutdown()
        return 1
    try:
        if not standby:
            return await _run_voice_session(engine, settings)

        audio_status = check_audio_devices(
            mic_device=settings.mic_device,
            output_device=settings.output_device,
        )
        if not audio_status.has_input or not audio_status.has_output:
            console.print(f"[bold red]Audio unavailable:[/bold red] {audio_status.error}")
            return 1

        state_colors = {
            VoiceState.IDLE: "dim",
            VoiceState.STANDBY: "cyan",
            VoiceState.ACTIVATED: "bold green",
            VoiceState.LISTENING: "green",
            VoiceState.THINKING: "yellow",
            VoiceState.SPEAKING: "bright_blue",
            VoiceState.SWITCHING: "bold magenta",
            VoiceState.MUTED: "dim red",
            VoiceState.ERROR: "bold red",
        }

        def on_state(state: VoiceState, detail: str) -> None:
            style = state_colors.get(state, "white")
            console.print(f"[{style}][{state.value.upper()}][/{style}] {detail}")

        def on_transcript(role: str, text: str) -> None:
            if role == "You":
                console.print(f"[bold cyan]You[/bold cyan] > {text}")
            else:
                console.print(f"[bold bright_blue]{role}[/bold bright_blue] > {text}")

        pipeline = VoicePipeline(
            engine=engine,
            settings=settings,
            on_state_change=on_state,
            on_transcript=on_transcript,
        )
        phrases = [
            phrase
            for p in engine.personalities.list_personalities(include_disabled=False)
            for phrase in p.all_wake_phrases()
        ]
        mode_tag = "Hands-free (no wake word)" if settings.hands_free_mode else f"Standby ({settings.standby_timeout_seconds:.0f}s timeout)"
        console.print(
            f"[green]{mode_tag}[/green] | Wake phrases: [bold]{', '.join(phrases)}[/bold]\n"
            "[dim]Say 'Hands-free mode' / 'Require wake word' to toggle, 'Go to sleep' for standby, Shift to interrupt, Ctrl+C to quit.[/dim]\n"
        )
        await pipeline.run_wake_word_loop()
        return 0
    except KeyboardInterrupt:
        console.print("\n[dim]Standby stopped.[/dim]")
        return 0
    finally:
        await engine.shutdown()


def _handle_service_command(action: str, settings: Settings) -> int:
    if action == "install":
        plist = install_launch_agent()
        console.print(f"[green]Installed LaunchAgent:[/green] {plist}")
        return 0
    if action == "uninstall":
        removed = uninstall_launch_agent()
        console.print("[yellow]Uninstalled LaunchAgent.[/yellow]" if removed else "[dim]Not installed.[/dim]")
        return 0
    if action == "start":
        console.print(launchctl_start())
        return 0
    if action == "stop":
        console.print(launchctl_stop())
        return 0
    if action == "restart":
        console.print(launchctl_restart())
        return 0
    if action == "status":
        st = launchctl_status()
        console.print(st)
        try:
            with httpx.Client(base_url=f"http://{settings.host}:{settings.port}", timeout=2.0, trust_env=False) as c:
                resp = c.get("/daemon/status")
                if resp.status_code == 200:
                    console.print(resp.json())
        except Exception:
            pass
        return 0
    if action in ("mute", "unmute"):
        try:
            with httpx.Client(base_url=f"http://{settings.host}:{settings.port}", timeout=3.0, trust_env=False) as c:
                resp = c.post(f"/daemon/{action}")
                console.print(resp.json())
                return 0 if resp.status_code == 200 else 1
        except Exception as exc:
            console.print(f"[red]Failed to {action} daemon:[/red] {exc}")
            return 1
    return 1


def _handle_voice_profile_command(action: str, settings: Settings, save_raw: bool = False) -> int:
    verifier = SpeakerVerifier(
        model_path=settings.speaker_model_path,
        profile_path=settings.speaker_profile_path,
        similarity_threshold=settings.speaker_similarity_threshold,
        uncertain_margin=settings.speaker_uncertain_margin,
        overlap_threshold=settings.speaker_overlap_threshold,
        num_threads=settings.speaker_num_threads,
        owner_only_mode=settings.owner_only_mode,
        guest_mode=settings.guest_mode,
    )

    if action == "status":
        console.print(
            {
                "enrolled": verifier.is_enrolled,
                "model_available": verifier.is_model_available,
                "profile_path": str(verifier.profile_path),
                "sample_count": len(verifier._sample_embeddings),
                "similarity_threshold": verifier.similarity_threshold,
                "owner_only_mode": verifier.owner_only_mode,
                "guest_mode": verifier.guest_mode,
            }
        )
        return 0

    if action == "delete":
        deleted = verifier.delete_profile()
        console.print("[yellow]Deleted owner voice profile.[/yellow]" if deleted else "[dim]No profile found.[/dim]")
        return 0

    if action in ("enroll", "re-enroll", "add-samples"):
        prompts = [
            "Hey Jarvis, check my system status.",
            "Hey Friday, what is the weather looking like today?",
            "Open my workspace and run the test suite.",
            "Wake up Jarvis, let us get started.",
            "Hey Friday, open Spotify and play some music.",
            "What is my current battery percentage and CPU usage?",
            "Open YouTube in Google Chrome for me.",
            "Search my Downloads folder for recent documents.",
            "Take a screenshot and save it to my Desktop.",
            "Go to sleep now, talk to you later.",
        ]
        if action == "re-enroll":
            verifier.delete_profile()

        async def _capture_samples() -> int:
            vad = SileroVAD(model_path=settings.silero_vad_model_path, threshold=settings.vad_threshold)
            mic = MicrophoneStream(
                sample_rate=settings.voice_sample_rate,
                chunk_samples=settings.voice_chunk_samples,
                device=settings.mic_device,
            )
            await mic.start()
            captured = []
            try:
                for idx, prompt in enumerate(prompts, start=1):
                    console.print(f"\n[bold cyan]Sample {idx}/{len(prompts)}:[/bold cyan] Speak: \"{prompt}\"")
                    console.print("[dim]Listening...[/dim]")
                    frames = []
                    in_speech = False
                    silence_count = 0
                    speech_count = 0
                    vad.reset_states()
                    mic.flush()
                    while len(frames) < 250:
                        frame = await mic.read_frame(timeout=0.5)
                        if frame is None:
                            continue
                        is_sp = vad.is_speech(frame, threshold=settings.vad_threshold)
                        if not in_speech:
                            if is_sp:
                                in_speech = True
                                frames.append(frame)
                                speech_count = 1
                        else:
                            frames.append(frame)
                            if is_sp:
                                speech_count += 1
                                silence_count = 0
                            else:
                                silence_count += 1
                            if silence_count >= 22 and speech_count >= 10:
                                break
                    if speech_count >= 10:
                        captured.append(np.concatenate(frames).astype(np.float32))
                        console.print("[green]Captured![/green]")
                    else:
                        console.print("[red]No speech detected for this sample; skipping.[/red]")
            finally:
                await mic.stop()

            if not captured:
                console.print("[bold red]Enrollment failed: no valid speech samples captured.[/bold red]")
                return 1
            count = verifier.enroll(
                captured,
                sample_rate=16000,
                save_raw_consent=save_raw,
                append=(action == "add-samples"),
            )
            console.print(f"\n[bold green]Owner voice profile enrolled ({count} samples) at {verifier.profile_path}.[/bold green]")
            return 0

        import numpy as np

        return asyncio.run(_capture_samples())

    if action == "test":
        if not verifier.is_enrolled:
            console.print("[red]No owner voice profile enrolled. Run `python run_cli.py voice enroll` first.[/red]")
            return 1

        async def _verify_once() -> int:
            vad = SileroVAD(model_path=settings.silero_vad_model_path, threshold=settings.vad_threshold)
            mic = MicrophoneStream(
                sample_rate=settings.voice_sample_rate,
                chunk_samples=settings.voice_chunk_samples,
                device=settings.mic_device,
            )
            await mic.start()
            console.print("[cyan]Speak a sentence to test speaker verification...[/cyan]")
            frames = []
            in_speech = False
            silence_count = 0
            try:
                while len(frames) < 200:
                    frame = await mic.read_frame(timeout=0.5)
                    if frame is None:
                        continue
                    is_sp = vad.is_speech(frame, threshold=settings.vad_threshold)
                    if not in_speech:
                        if is_sp:
                            in_speech = True
                            frames.append(frame)
                    else:
                        frames.append(frame)
                        if not is_sp:
                            silence_count += 1
                            if silence_count >= 22:
                                break
                        else:
                            silence_count = 0
            finally:
                await mic.stop()
            if not frames:
                console.print("[yellow]No speech detected.[/yellow]")
                return 1
            import numpy as np

            res = verifier.verify(np.concatenate(frames).astype(np.float32))
            color = "green" if res.authorized else "red"
            console.print(f"[{color}]Result: authorized={res.authorized}, score={res.score:.3f}, reason={res.reason}[/{color}]")
            return 0 if res.authorized else 1

        return asyncio.run(_verify_once())

    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Local AI Assistant Terminal Chat")
    subparsers = parser.add_subparsers(dest="command")
    svc = subparsers.add_parser("service", help="Manage macOS LaunchAgent background service")
    svc.add_argument(
        "action",
        choices=["install", "uninstall", "start", "stop", "restart", "status", "mute", "unmute"],
    )
    voice_cmd = subparsers.add_parser("voice", help="Manage owner voice profile and speaker verification")
    voice_cmd.add_argument(
        "action",
        choices=["enroll", "re-enroll", "add-samples", "status", "test", "delete"],
    )
    voice_cmd.add_argument(
        "--save-raw",
        action="store_true",
        help="Explicitly consent to saving raw enrollment audio clips locally.",
    )

    parser.add_argument(
        "--server",
        default=None,
        help="Optional FastAPI server URL (e.g., http://127.0.0.1:8000). Defaults to direct local engine.",
    )
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Start in real-time local voice conversation mode (Phase 2).",
    )
    parser.add_argument(
        "--standby",
        action="store_true",
        help="Start in always-ready multi-personality wake-word standby mode (Phase 3).",
    )
    parser.add_argument(
        "--hands-free",
        action="store_true",
        help="Start in continuous hands-free listening mode without wake-word gating after pauses.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override log level (DEBUG, INFO, WARNING, ERROR).",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.command == "service":
        return _handle_service_command(args.action, settings)
    if args.command == "voice":
        return _handle_voice_profile_command(args.action, settings, save_raw=getattr(args, "save_raw", False))

    configure_logging(args.log_level or "WARNING")
    initial_identity = IdentityManager(config_path=settings.identity_config_path).get_identity()
    _print_banner(initial_identity, settings, args.server)

    if args.hands_free:
        settings.hands_free_mode = True
    if args.standby or args.hands_free:
        return asyncio.run(_run_voice_mode(settings, standby=True))
    if args.voice:
        return asyncio.run(_run_voice_mode(settings, standby=False))
    if args.server:
        return asyncio.run(_run_server_chat(args.server))
    return asyncio.run(_run_local_chat(settings))


if __name__ == "__main__":
    raise SystemExit(main())
