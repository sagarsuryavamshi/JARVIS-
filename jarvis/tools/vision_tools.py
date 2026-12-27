"""Phase 7 visual tools for autonomous agents (Observe -> Understand -> Plan -> Act -> Verify)."""

from __future__ import annotations

import asyncio
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from jarvis.platform import get_platform_adapter
from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import RiskLevel, frame_untrusted_content, validate_path
from jarvis.vision.camera import CameraManager
from jarvis.vision.engine import VisionEngine
from jarvis.vision.models import CaptureMode, VisualSource


class ObserveScreenArgs(BaseModel):
    prompt: str = Field(default="What is on my screen?", max_length=400)
    mode: Literal["active_window", "selected_window", "full_display", "region"] = "active_window"
    window_id: Optional[int] = None
    display_index: int = Field(default=0, ge=0, le=8)


class AnalyzeImageArgs(BaseModel):
    path: str = Field(..., min_length=1, max_length=500)
    prompt: str = Field(default="Describe this image.", max_length=400)


class CameraObserveArgs(BaseModel):
    prompt: str = Field(default="Describe what is in front of the camera.", max_length=400)
    save_photo: bool = False
    save_path: Optional[str] = Field(default=None, max_length=500)


class CameraControlArgs(BaseModel):
    action: Literal["start", "stop", "status", "capture"]
    device_index: Optional[int] = Field(default=None, ge=0, le=10)
    save_path: Optional[str] = Field(default=None, max_length=500)


class VisualClickArgs(BaseModel):
    norm_x: float = Field(..., ge=0.0, le=1.0)
    norm_y: float = Field(..., ge=0.0, le=1.0)
    target_label: str = Field(..., min_length=1, max_length=160)
    expected_app_name: str = Field(..., min_length=1, max_length=120)
    observation_timestamp: str = Field(..., min_length=10, max_length=64)


class RememberVisualArgs(BaseModel):
    note: str = Field(default="", max_length=300)


def register_vision_tools(
    registry,
    *,
    vision: VisionEngine,
    camera: CameraManager,
) -> None:
    """Register Phase 7 screen, image, camera, and guarded visual click tools."""

    async def _handle_observe_screen(args: ObserveScreenArgs, ctx: ToolContext) -> ToolResult:
        obs = await vision.observe_screen(
            prompt=args.prompt,
            mode=CaptureMode(args.mode),
            window_id=args.window_id,
            display_index=args.display_index,
        )
        if obs.route_used == "unavailable":
            return ToolResult(success=False, output=obs.summary, error=obs.summary, verified=False)
        framed = frame_untrusted_content(obs.summary, source=f"screen:{obs.app_name or 'unknown'}")
        return ToolResult(
            success=True,
            output=framed,
            data=obs.model_dump(),
            verified=True,
        )

    async def _handle_analyze_image(args: AnalyzeImageArgs, ctx: ToolContext) -> ToolResult:
        resolved = validate_path(args.path, authorized_roots=ctx.authorized_roots, must_exist=True)
        obs = await vision.analyze_image(resolved, prompt=args.prompt, source=VisualSource.IMAGE_FILE)
        if obs.route_used == "unavailable":
            return ToolResult(success=False, output=obs.summary, error=obs.summary, verified=False)
        framed = frame_untrusted_content(obs.summary, source=f"image:{resolved.name}")
        return ToolResult(success=True, output=framed, data=obs.model_dump(), verified=True)

    def _resolve_photo_destination(save_path: Optional[str], authorized_roots: List[Path]) -> Path:
        raw_dest = (
            Path(save_path).expanduser()
            if save_path
            else (Path.home() / "Desktop" / f"JARVIS_photo_{int(time.time())}.jpg")
        )
        dest = validate_path(str(raw_dest), authorized_roots=authorized_roots, must_exist=False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest

    async def _handle_camera_observe(args: CameraObserveArgs, ctx: ToolContext) -> ToolResult:
        if not camera.is_active:
            return ToolResult(
                success=False,
                output="Camera is turned off. Explicitly enable the camera before observing.",
                error="Camera is turned off.",
                verified=False,
            )
        frame_path = await camera.capture_frame()
        saved_dest: Optional[Path] = None
        try:
            if args.save_photo or args.save_path:
                saved_dest = _resolve_photo_destination(args.save_path, ctx.authorized_roots)
                shutil.copy2(frame_path, saved_dest)
            obs = await vision.analyze_image(frame_path, prompt=args.prompt, source=VisualSource.CAMERA)
        finally:
            try:
                Path(frame_path).unlink(missing_ok=True)
            except OSError:
                pass
        data = obs.model_dump()
        summary = obs.summary
        if saved_dest is not None:
            data["saved_path"] = str(saved_dest)
            summary = f"Saved photo to {saved_dest}.\n{summary}"
        framed = frame_untrusted_content(summary, source="camera")
        return ToolResult(success=True, output=framed, data=data, verified=True)

    async def _handle_visual_click(args: VisualClickArgs, ctx: ToolContext) -> ToolResult:
        # Guard 1: Reject stale screenshots (> 15 seconds old)
        try:
            obs_dt = datetime.fromisoformat(args.observation_timestamp.replace("Z", "+00:00"))
            age_s = (datetime.now(timezone.utc) - obs_dt).total_seconds()
            if age_s > 15.0 or age_s < -5.0:
                return ToolResult(
                    success=False,
                    output=f"Rejected visual click: screenshot observation is stale ({age_s:.1f}s old).",
                    error="Stale screenshot observation.",
                    verified=False,
                )
        except Exception as exc:
            return ToolResult(success=False, output=f"Invalid observation timestamp: {exc}", error=str(exc), verified=False)

        # Guard 2: Verify native UI automation support & foreground app hasn't unexpectedly changed
        adapter = get_platform_adapter()
        if not adapter.supports_native_automation():
            return ToolResult(
                success=False,
                output=f"Visual mouse click automation is not implemented on {adapter.os_name} yet.",
                error="Native UI automation unsupported on current platform.",
                verified=False,
            )
        fg = adapter.get_foreground_window()
        fg_app = str((fg or {}).get("app_name", ""))
        if fg_app and args.expected_app_name.lower() not in fg_app.lower():
            return ToolResult(
                success=False,
                output=f"Rejected visual click: foreground app changed to '{fg_app}' (expected '{args.expected_app_name}').",
                error="Unexpected foreground window change.",
                verified=False,
            )

        last_obs = vision._last_observation
        if last_obs is None or not last_obs.capture_bounds:
            return ToolResult(
                success=False,
                output="Rejected visual click: no active screen capture bounds available.",
                error="Missing capture bounds.",
                verified=False,
            )

        sx, sy = adapter.image_to_screen_coords(args.norm_x, args.norm_y, last_obs.capture_bounds)

        def _click_quartz() -> None:
            import Quartz

            pt = (sx, sy)
            down = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseDown, pt, Quartz.kCGMouseButtonLeft)
            up = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventLeftMouseUp, pt, Quartz.kCGMouseButtonLeft)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
            time.sleep(0.03)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)

        await asyncio.to_thread(_click_quartz)
        return ToolResult(
            success=True,
            output=f"Clicked '{args.target_label}' at screen coordinates ({sx}, {sy}) in {args.expected_app_name}.",
            data={"screen_x": sx, "screen_y": sy, "target_label": args.target_label},
            verified=True,
        )

    async def _handle_remember_visual(args: RememberVisualArgs, ctx: ToolContext) -> ToolResult:
        if vision._last_observation is None:
            return ToolResult(
                success=False,
                output="No recent visual observation to save.",
                error="No recent observation.",
                verified=False,
            )
        entry = await vision.remember_observation(
            vision._last_observation,
            note=args.note,
            authorized=True,
            personality_id=ctx.personality_id,
        )
        return ToolResult(
            success=True,
            output=f"Saved visual observation ({entry.id if entry else 'none'}).",
            data={"memory_id": entry.id if entry else None},
            verified=True,
        )

    registry.register(
        ToolDefinition(
            name="observe_screen",
            description="Capture and analyze the active window, full display, or region using native Apple Vision OCR and Qwen3-VL:4b.",
            parameters_model=ObserveScreenArgs,
            handler=_handle_observe_screen,
            risk_level=RiskLevel.SAFE,
            category="vision",
        )
    )
    registry.register(
        ToolDefinition(
            name="analyze_image_file",
            description="Inspect a local image file inside authorized directories using OCR, CV, and Qwen3-VL:4b.",
            parameters_model=AnalyzeImageArgs,
            handler=_handle_analyze_image,
            risk_level=RiskLevel.SAFE,
            category="vision",
        )
    )
    async def _handle_camera_control(args: CameraControlArgs, ctx: ToolContext) -> ToolResult:
        if args.action == "start":
            st = camera.start(args.device_index)
            return ToolResult(success=True, output=f"Camera enabled (device {st['device_index']}).", data=st, verified=True)
        if args.action == "stop":
            st = camera.stop()
            return ToolResult(success=True, output="Camera turned off.", data=st, verified=True)
        if args.action == "capture":
            if not camera.is_active:
                return ToolResult(
                    success=False,
                    output="Camera is turned off. Enable the camera before capturing a photo.",
                    error="Camera is turned off.",
                    verified=False,
                )
            frame_path = await camera.capture_frame()
            try:
                dest = _resolve_photo_destination(args.save_path, ctx.authorized_roots)
                shutil.copy2(frame_path, dest)
            finally:
                try:
                    Path(frame_path).unlink(missing_ok=True)
                except OSError:
                    pass
            return ToolResult(
                success=True,
                output=f"Photo captured and saved to {dest}.",
                data={"saved_path": str(dest)},
                verified=True,
            )
        st = camera.status()
        return ToolResult(success=True, output=f"Camera status: active={st['active']}, device={st['device_index']}.", data=st, verified=True)

    registry.register(
        ToolDefinition(
            name="camera_control",
            description="Explicitly start, stop, check status, or capture and save a photo from the local camera.",
            parameters_model=CameraControlArgs,
            handler=_handle_camera_control,
            risk_level=RiskLevel.SAFE,
            category="vision",
        )
    )
    registry.register(
        ToolDefinition(
            name="camera_observe",
            description="Capture and analyze a single frame from the local camera (optionally saving the photo locally).",
            parameters_model=CameraObserveArgs,
            handler=_handle_camera_observe,
            risk_level=RiskLevel.SAFE,
            category="vision",
        )
    )
    registry.register(
        ToolDefinition(
            name="visual_click_target",
            description="Fallback coordinate click when native/accessibility/Playwright interfaces are unavailable. Requires fresh observation and confirmation.",
            parameters_model=VisualClickArgs,
            handler=_handle_visual_click,
            risk_level=RiskLevel.CONFIRMATION_REQUIRED,
            category="vision",
        )
    )
    registry.register(
        ToolDefinition(
            name="remember_visual_observation",
            description="Save the latest approved visual observation to long-term memory.",
            parameters_model=RememberVisualArgs,
            handler=_handle_remember_visual,
            risk_level=RiskLevel.SAFE,
            category="vision",
        )
    )
